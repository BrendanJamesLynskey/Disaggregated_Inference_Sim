"""Turning a finished simulation into numbers an architect can act on.

Three families of metric, mirroring what a hardware-architecture simulator
is expected to produce:

* **latency**     – TTFT, TPOT, inter-token latency, end-to-end; p50/p90/p99
* **utilisation** – busy fraction of every instance and of the KV link
* **hot-spots**   – where the average request spends its time, and which
                    resource is closest to saturation
* **power**       – average and peak power, energy per token, and where the
                    joules go (static, compute, memory, interconnect)
"""

from __future__ import annotations

import math
from statistics import fmean

from .sim import SimResult

STAGES = ["prefill_queue", "prefill", "kv_wait", "kv_transfer", "decode_queue", "decode"]

# Which resource "owns" each stage -- the one to upgrade if that stage dominates.
STAGE_OWNER = {"prefill_queue": "prefill", "prefill": "prefill", "kv_wait": "kv-link",
               "kv_transfer": "kv-link", "decode_queue": "decode", "decode": "decode"}


def percentile(xs: list[float], p: float) -> float:
    """Linear-interpolated percentile (same convention as numpy's default)."""
    return _percentile_sorted(sorted(xs), p)


def _percentile_sorted(s: list[float], p: float) -> float:
    if not s:
        return math.nan
    k = (len(s) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _dist(xs: list[float]) -> dict:
    # Sort once for all three percentiles (profiling showed the repeated sorts dominating
    # summarise). The mean stays fmean of the data, so every value is unchanged.
    s = sorted(xs)
    return {"mean": fmean(xs) if xs else math.nan, "p50": _percentile_sorted(s, 50),
            "p90": _percentile_sorted(s, 90), "p99": _percentile_sorted(s, 99),
            "max": s[-1] if s else math.nan}


def summarise(res: SimResult) -> dict:
    cfg = res.cfg
    done = sorted((r for r in res.requests if r.finish is not None), key=lambda r: r.arrival)
    steady = done[int(len(done) * cfg.warmup_frac):]

    ttft = [r.ttft for r in steady]
    tpot = [r.tpot for r in steady if r.tpot is not None]
    itl = [x for r in steady for x in r.itls]
    e2e = [r.e2e for r in steady]
    met = [r for r in steady
           if r.ttft <= cfg.ttft_slo and (r.tpot is None or r.tpot <= cfg.tpot_slo)]

    window = (steady[-1].arrival - steady[0].arrival) if len(steady) > 1 else math.nan
    out_tokens = sum(r.output_len for r in done)

    util = {i.name: i.busy / res.horizon for i in res.instances}
    link_util = res.link.busy / (cfg.link.channels * res.horizon)
    util["kv-link"] = link_util

    stage_means = {s: fmean(r.stages()[s] for r in steady) for s in STAGES} if steady else {}
    mean_e2e = fmean(e2e) if e2e else math.nan

    # Little's law: L = λ W, using the exact time-average population.
    lam = len(done) / res.horizon
    w = fmean(r.e2e for r in done) if done else math.nan
    little_L = res.in_system_area / res.horizon

    # The hot-spot is the stage where the average request waits longest, excluding
    # the irreducible decode time itself, mapped to the resource that owns it.
    # (Busy fraction alone is a poor guide: a continuous-batching decode instance is
    # "busy" whenever any sequence is running, even at batch size 1.)
    waits = {s: v for s, v in stage_means.items() if s != "decode"}
    hottest_stage = max(waits, key=waits.get) if waits else None
    owner = STAGE_OWNER.get(hottest_stage, "")
    if cfg.mode == "colocated" and owner != "kv-link":
        owner = "colocated"
    pool = {k: v for k, v in util.items() if k.startswith(owner)}
    hottest_resource = max(pool, key=pool.get) if pool else max(util, key=util.get)

    energy = energy_report(res, out_tokens, len(met))

    out = {"mode": cfg.mode}
    if cfg.heterogeneous:
        out["pools"] = pools(cfg)
    fits = {role: cfg.pool(role)[0] for role in ("prefill", "decode") if cfg.pool(role)[0].fit is not None}
    if fits:                                  # brief INV-07: a fitted device model is on; say so in every report
        out["device_model"] = {role: f"{d.name}: {d.fit.label}" for role, d in fits.items()}
    out.update({
        "requests": {"completed": len(done), "rejected": len(res.rejected),
                     "measured": len(steady)},
        "latency_s": {"ttft": _dist(ttft), "tpot": _dist(tpot), "itl": _dist(itl),
                      "e2e": _dist(e2e)},
        "throughput": {
            "output_tok_per_s": out_tokens / res.horizon,
            "req_per_s": lam,
            "goodput_req_per_s": len(met) / window if window and window > 0 else math.nan,
            "slo_attainment": len(met) / len(steady) if steady else math.nan,
        },
        "utilisation": util,
        "kv_link": {"bytes_GB": res.link.bytes / 1e9, "transfers": res.link.transfers,
                    "mean_wait_ms": 1e3 * res.link.wait / max(1, res.link.transfers),
                    "achieved_GBps": res.link.bytes / res.horizon / 1e9},
        "efficiency": {i.name: {
            "mfu": i.flops / (res.horizon * i.cost.device.peak_flops * i.cost.n_devices),
            "mbu": i.bytes / (res.horizon * (i.cost.device.mem_bw + i.cost.device.sram_bw) * i.cost.n_devices),
            "mean_batch": i.batch_sum / i.steps if i.steps else 0.0,
            "steps": i.steps} for i in res.instances},
        "compute_bound_fraction": {i.name: (i.compute_bound_time / i.busy if i.busy else 0.0)
                                   for i in res.instances},
        "stage_breakdown_s": stage_means,
        "stage_share": {s: v / mean_e2e for s, v in stage_means.items()} if stage_means else {},
        "hotspots": {"stage": hottest_stage, "resource": hottest_resource,
                     "resource_util": util[hottest_resource],
                     "busy_over_90pct": [k for k, v in util.items() if v > 0.9]},
        "littles_law": {"L_measured": little_L, "lambda_W": lam * w},
        "energy": energy,
        "sim_time_s": res.horizon,
    })
    if cfg.scheduled:
        out["scheduler"] = scheduler_report(res)
    if any(cfg.parallel_for(r) is not None for r in ("prefill", "decode", "colocated")):
        out["parallel"] = parallel_report(res)
    if cfg.quantised:
        out["formats"] = {"weights": cfg.weight_format, "kv": cfg.kv_format, "compute": cfg.compute_format,
                          "weight_bytes": cfg.model.weight_bytes, "kv_bytes": cfg.model.kv_bytes}
    c = cfg.kv_compression
    if c is not None:
        out["kv_link"]["compression"] = {"preset": c.name, "ratio": c.ratio,
                                         "handoff_GB": res.link.handoff_bytes / 1e9}
    return out


def scheduler_report(res: SimResult) -> dict:
    """The brief-20A1 levers: what the schedulers did (only when ``SimConfig.scheduled``). In disaggregated mode
    (brief 20A2) the running-batch and KV figures are the decode pool's, the prefix cache the prefill pool's."""
    cfg, insts = res.cfg, res.instances
    dec = [i for i in insts if i.role != "prefill"]
    busy = run = tok = alloc = 0.0          # plain loops, not sum(): Python 3.12's sum() of floats is compensated
    for i in dec:
        busy, run, tok, alloc = busy + i.busy, run + i.run_area, tok + i.tok_area, alloc + i.alloc_area
    out = {"batch_policy": cfg.batch_policy, "token_budget": insts[0].budget, "kv_policy": cfg.kv_policy,
           "kv_capacity_units": dec[0].kv_cap, "kv_unit_tokens": dec[0].blk,
           "mean_running": run / busy if busy else 0.0,
           "kv_token_frac": tok / alloc if alloc else math.nan,
           "computed_prefill_tokens": sum(i.computed_tokens for i in insts)}
    if cfg.mode == "disagg":
        out["prefill_kv_capacity_units"] = insts[0].kv_cap
    if cfg.kv_policy == "paged":
        out["preemption"] = cfg.preemption
        out["preemptions"] = sum(i.preemptions for i in insts)
        out["recompute_tokens"] = sum(i.recompute_tokens for i in insts)
        if cfg.preemption == "swap":
            so = si = ss = sj = 0.0
            for i in insts:
                so, si, ss, sj = so + i.swap_out_bytes, si + i.swap_in_bytes, ss + i.swap_time, sj + i.swap_j
            out["swap"] = {"out_GB": so / 1e9, "in_GB": si / 1e9, "seconds": ss, "J": sj}
    if cfg.prefix_caching:
        cached = [i for i in insts if i.cache is not None]
        prompt = sum(i.prompt_tokens for i in cached)
        hit = sum(i.hit_tokens for i in cached)
        out["prefix_cache"] = {"hit_rate": hit / prompt if prompt else 0.0, "hit_tokens": hit,
                               "prompt_tokens": prompt,
                               "evicted_tokens": sum(i.cache.evicted_tokens for i in cached),
                               "cached_tokens_end": sum(i.cache.cached_tokens for i in cached)}
    if cfg.tool_wait_kv != "discard":
        counts = {k: sum(i.tw_counts[k] for i in insts) for k in ("keep", "swap", "discard")}
        busy_units = sum(i.park_area for i in insts)
        out["tool_wait_kv"] = {"policy": cfg.tool_wait_kv, "waits": counts,
                               "resumed_tokens": sum(i.resumed_tokens for i in insts),
                               "kept_contexts_dropped": sum(i.park_drops for i in insts),
                               "kept_contexts_demoted_to_host": sum(i.park_demotions for i in insts),
                               "dropped_tokens": sum(i.park_drop_tokens for i in insts),
                               "mean_parked_kv_frac": busy_units / sum(i.busy * i.kv_cap for i in insts)
                               if busy else 0.0}
    sp = cfg.speculative
    if sp is not None:
        from .speculative import expected_tokens, lookup_expected_tokens
        rows = sum(i.spec_rows for i in insts)
        toks = sum(i.spec_tokens for i in insts)
        dt = 0.0
        for i in insts:
            dt = dt + i.draft_time
        out["speculative"] = {"draft": sp.draft, "gamma": sp.gamma, "alpha": sp.alpha, "verify_rows": rows,
                              "tokens_per_verify": toks / rows if rows else math.nan,
                              "closed_form": expected_tokens(sp.alpha, sp.gamma),
                              "draft_time_frac": dt / busy if busy else 0.0}
        if sp.drafter == "lookup":          # INV-22: a prompt-lookup drafter (the keys above stay; alpha is not used)
            out["speculative"].update(drafter="lookup", ngram_share=sp.ngram_share,
                                      closed_form=lookup_expected_tokens(sp.ngram_share, sp.gamma, sp.curve), curve=sp.curve)
    return out


def parallel_report(res: SimResult) -> dict:
    """Brief 20A2: each pool's parallel layout and the share of its busy time on the scale-up link."""
    cfg, out = res.cfg, {}
    for i in res.instances:
        p = cfg.parallel_for(i.role)
        if p is None:
            continue
        r = out.setdefault(i.role, {"tp": p.tp, "pp": p.pp, "ep": p.ep, "microbatches": p.microbatches or p.pp,
                                    "expert_imbalance": p.expert_imbalance, "link": i.cost.scale_up_link.name,
                                    "busy_s": 0.0, "comm_s": 0.0, "comm_J": 0.0})
        r["busy_s"], r["comm_s"], r["comm_J"] = r["busy_s"] + i.busy, r["comm_s"] + i.comm_time, r["comm_J"] + i.comm_j
    for r in out.values():
        r["comm_frac"] = r["comm_s"] / r["busy_s"] if r["busy_s"] else 0.0
    for i in res.instances:            # brief INV-10: per-stage utilisation, only when pipeline overlap is on
        p = cfg.parallel_for(i.role)
        if p is not None and p.overlap:
            r = out[i.role]
            r["pp_microbatches"] = p.pp_microbatches
            r["stage_busy_s"] = r.get("stage_busy_s", 0.0) + i.stage_busy
            r["stage_busy_frac"] = r["stage_busy_s"] / (r["busy_s"] * p.pp) if r["busy_s"] else 0.0
    return out


def sched_report(res: SimResult) -> dict:
    """Brief INV-12: scheduling-placement totals over every instance (all zero with ``sched`` off)."""
    ins = res.instances
    steps = sum(i.steps for i in ins)
    exposed = sum(i.sched_exposed for i in ins)
    busy = sum(i.busy for i in ins)
    return {"mode": res.cfg.sched, "decisions": sum(i.sched_decisions for i in ins), "events": sum(i.sched_events for i in ins),
            "exposed_s": exposed, "exposed_frac_of_busy": exposed / busy if busy else 0.0,
            "host_link_bytes": sum(i.sched_bytes for i in ins), "mean_exposed_per_step_s": exposed / steps if steps else 0.0}


def pools(cfg) -> dict:
    """Which device, and how many per instance, each pool runs on."""
    out = {}
    for role in ("prefill", "decode"):
        dev, n = cfg.pool(role)
        out[role] = f"{n}x {dev.name}"
    return out


def static_energy_j(res: SimResult, inst) -> float:
    """Static energy of one instance over the run: ``idle_w`` x horizon, less ``cfg.idle_gate_saving`` of the time the
    instance was not executing a step (brief INV-06; the saving is 0.0 by default, which is the original expression)."""
    s = res.cfg.idle_gate_saving
    if not s:
        return inst.cost.idle_w * res.horizon
    if inst.stage_busy:        # brief INV-10: gate each pipeline stage on its own idle time (stage bubbles included)
        pp = res.cfg.parallel_for(inst.role).pp
        return inst.cost.idle_w * (res.horizon - s * max(0.0, res.horizon - inst.stage_busy / pp))
    return inst.cost.idle_w * (res.horizon - s * max(0.0, res.horizon - inst.busy))


def energy_report(res: SimResult, out_tokens: int, slo_met: int) -> dict:
    """Energy = static power x wall time + dynamic energy of the work done + link energy.

    Static power is charged for the *whole* run, busy or not: an idle accelerator
    still burns it, which is why utilisation matters for energy as much as for cost.
    """
    H = res.horizon
    per = {}
    static = compute = memory = 0.0
    for i in res.instances:
        cm = i.cost
        s_j = static_energy_j(res, i)
        c_j, m_j = i.compute_j, i.memory_j
        static, compute, memory = static + s_j, compute + c_j, memory + m_j
        avg = (s_j + c_j + m_j) / H
        per[i.name] = {"avg_w": avg, "peak_step_w": i.peak_power,
                       "power_bound_frac": i.power_bound_time / i.busy if i.busy else 0.0}
    link = res.link.energy
    total = static + compute + memory + link
    swap = res.cfg.scheduled and res.cfg.kv_policy == "paged" and res.cfg.preemption == "swap"
    par = any(res.cfg.parallel_for(r) is not None for r in ("prefill", "decode", "colocated"))
    if swap:
        swap_j = 0.0
        for i in res.instances:
            swap_j += i.swap_j
        total = total + swap_j
    if par:                                  # brief 20A2: scale-up link energy (tensor/pipeline/expert parallel)
        comm_j = 0.0
        for i in res.instances:
            comm_j += i.comm_j
        total = total + comm_j
    breakdown = {"static": static / total, "compute": compute / total,
                 "memory": memory / total, "link": link / total}
    if swap:
        breakdown["swap"] = swap_j / total
    if par:
        breakdown["scale_up"] = comm_j / total
    return {
        "total_J": total,
        "avg_power_W": total / H,
        "J_per_output_token": total / out_tokens if out_tokens else math.nan,
        "output_tokens_per_J": out_tokens / total if total else math.nan,
        "J_per_slo_met_request": total / slo_met if slo_met else math.inf,
        "breakdown": breakdown,
        "per_instance": per,
    }


def format_report(m: dict) -> str:
    ms = lambda x: f"{1e3 * x:8.1f}"
    lines = [f"── {m['mode']} ── {m['requests']['completed']} done, "
             f"{m['requests']['rejected']} rejected, sim {m['sim_time_s']:.1f}s"]
    if "pools" in m:
        lines.append(f"pools        prefill {m['pools']['prefill']}   decode {m['pools']['decode']}")
    if "device_model" in m:
        lines.append("device model " + "; ".join(f"{r} {v}" for r, v in m["device_model"].items()))
    lines.append("latency (ms)       mean      p50      p90      p99")
    for k in ("ttft", "tpot", "itl", "e2e"):
        d = m["latency_s"][k]
        lines.append(f"  {k:<10} {ms(d['mean'])} {ms(d['p50'])} {ms(d['p90'])} {ms(d['p99'])}")
    t = m["throughput"]
    lines.append(f"throughput   {t['output_tok_per_s']:9.0f} tok/s   {t['req_per_s']:.2f} req/s   "
                 f"goodput {t['goodput_req_per_s']:.2f} req/s   SLO met {100 * t['slo_attainment']:.1f}%")
    lines.append("utilisation  " + "  ".join(f"{k} {100 * v:.0f}%" for k, v in m["utilisation"].items()))
    lines.append("efficiency   " + "  ".join(
        f"{k} MFU {100 * v['mfu']:.0f}% MBU {100 * v['mbu']:.0f}% batch {v['mean_batch']:.1f}"
        for k, v in m["efficiency"].items()))
    lines.append("where time goes  " + "  ".join(
        f"{k} {100 * v:.0f}%" for k, v in m["stage_share"].items() if v >= 0.005))
    e = m["energy"]
    lines.append(f"power        avg {e['avg_power_W']:,.0f} W   {e['J_per_output_token']:.2f} J/token   "
                 f"{e['output_tokens_per_J']:.2f} tok/J   energy: " + "  ".join(
                     f"{k} {100 * v:.0f}%" for k, v in e["breakdown"].items()))
    if "compression" in m["kv_link"]:
        t = m["kv_link"]["compression"]
        lines.append(f"kv hand-off  {t['preset']} at the prefill GPU (ratio {t['ratio']:.2f}): "
                     f"{t['handoff_GB']:.1f} GB -> {m['kv_link']['bytes_GB']:.1f} GB on the link")
    if "scheduler" in m:
        s = m["scheduler"]
        line = (f"scheduler    {s['batch_policy']} (budget {s['token_budget']:,} tokens), KV {s['kv_policy']}"
                + (f" ({s['kv_unit_tokens']}-token blocks, {s['preemption']})" if s["kv_policy"] == "paged" else "")
                + f": {s['mean_running']:.1f} running, {100 * s['kv_token_frac']:.0f}% of allocated KV holds tokens")
        if "preemptions" in s:
            line += f", {s['preemptions']} preemptions"
        if "swap" in s:
            line += f" ({s['swap']['out_GB']:.1f} GB swapped out, {s['swap']['seconds']:.2f} s)"
        lines.append(line)
        if "speculative" in s:
            c = s["speculative"]
            who = (f"prompt lookup, share {c['ngram_share']}" if c.get("drafter") == "lookup"
                   else f"{c['draft']} draft, alpha {c['alpha']}")
            lines.append(f"speculative  {who}, gamma {c['gamma']}: "
                         f"{c['tokens_per_verify']:.2f} tokens per verify (closed form {c['closed_form']:.2f}), "
                         f"draft {100 * c['draft_time_frac']:.0f}% of busy time")
        if "tool_wait_kv" in s:
            c = s["tool_wait_kv"]
            lines.append(f"tool waits   KV {c['policy']}: " + ", ".join(f"{v} {k}" for k, v in c["waits"].items() if v)
                         + f"; {c['resumed_tokens']:,} context tokens resumed from parked KV, "
                         f"{c['kept_contexts_dropped']} kept contexts dropped, {c['kept_contexts_demoted_to_host']} moved to host for room")
        if "prefix_cache" in s:
            c = s["prefix_cache"]
            lines.append(f"prefix cache hit rate {100 * c['hit_rate']:.1f}% of {c['prompt_tokens']:,} prompt tokens, "
                         f"{c['evicted_tokens']:,} tokens evicted")
    if "parallel" in m:
        lines.append("parallel     " + "  ".join(
            f"{k} tp {v['tp']} pp {v['pp']} ep {v['ep']} on {v['link']}: {100 * v['comm_frac']:.0f}% of busy time "
            f"on the link" for k, v in m["parallel"].items()))
    if "formats" in m:
        f = m["formats"]
        lines.append(f"formats      weights {f['weights']}, KV {f['kv']}, compute {f['compute']} "
                     f"(accuracy not simulated)")
    capped = {k: v["power_bound_frac"] for k, v in e["per_instance"].items() if v["power_bound_frac"] > 0}
    if capped:
        lines.append("power-capped " + "  ".join(f"{k} {100 * v:.0f}% of busy time" for k, v in capped.items()))
    h = m["hotspots"]
    lines.append(f"hot-spot     stage={h['stage']} -> {h['resource']} "
                 f"(busy {100 * h['resource_util']:.0f}%)"
                 + (f"   busy>90%: {', '.join(h['busy_over_90pct'])}" if h["busy_over_90pct"] else ""))
    return "\n".join(lines)
