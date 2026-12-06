"""What changes when the usage mix changes (brief INV-24): the decisive cells of INV-06/INV-13, and INV-20's speed-first against capacity-first
comparison, on the independently timed presets (TraceLab; `agent-timed-public-interactive` and `-unattended`), the author's sub-agent class
(`agent-measured-subagent`, the heavy-tail bracket) and three weighted mixes of them.

    python examples/usage_mix.py --plan                       # what would run, no simulation
    python examples/usage_mix.py --phase s6 --wait            # decisive cells (INV-13's S6 grid, 2 models x 3 systems) -> usage_mix_cache.jsonl
    python examples/usage_mix.py --phase brackets --wait      # bracketing capacity probes of both designs -> usage_mix_brackets.jsonl
    python examples/usage_mix.py --report                     # usage_mix.json from the caches, no simulation

Run it only while the machine has room (load under 6, more than 12 GB available; ``--wait`` polls) and under
``systemd-run --user --scope -p MemoryMax=6G nice -n 15``; at most 2 workers.

Method. Rung R4 (the system-level simulator; nothing measured on hardware).
* Decisive cells: INV-13's own jobs (``three_workloads``/``screening``: Llama-3-8B and 70B on three systems at 0.1 sessions a second; 24 sessions for the
  interactive preset, 16 for the others, as INV-13 did; the trace files are ordered so that every prefix is a stratified sample of per-task tool time) with ``preset`` set to a timed preset. The author's interactive preset is not re-run: it is read from ``screening.json``.
* Capacity-first against speed-first: INV-20's two designs (``speed_vs_capacity.DESIGNS``) scored with INV-19's bracketing probe
  (``capacity_bisect.bisect_capacity``, ``score(extrapolate=False)``); the job identity is INV-20's, so the cached brackets of the author's interactive
  preset answer. The light-load run (task latency, tool share) offers 0.24 model calls a second (100 sessions at 0.05 a second for a 5-call turn, 100 sessions at 0.004 for a 58-call session). v* is INV-17's formula on those numbers.
* First-token target. The preset SLOs are INV-13's (2 s to the first token of every call, 30 ms a token, 90% of calls). A TraceLab interactive turn is
  about 5 calls and its first call carries 12,000 new tokens on a 14,800-token shared prompt, so one call in four to five is a cold start whose first token
  takes 2.7 s on the capacity-first design with the chip idle, and no count of sessions meets the 90% target. The `-first10` variants test the same simulation
  with 10 s allowed to the first token of the first call of a session (ASSUMPTION; later calls keep 2 s and 30 ms). Both readings are reported.
* Mixes: a weighted session mix is one trace file of 200 parent tasks cycled by the simulator, the two presets' parents interleaved evenly in
  the stated ratio (a sub-agent child follows its parent). A simulated session is one trace task: a human turn for the interactive preset, a whole
  session for the unattended presets (as the generator defines them).
* Extra fields on every run of this script (``extra24``): KV capacity of the cluster, KV in use and KV parked on the device at the steady window,
  static energy with idle gating off and on (INV-06's 50% assumption), dynamic energy. Timing is not changed by any of them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import agentic  # noqa: E402
import capacity_bisect as cb  # noqa: E402
import corrected_map as cm  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import probe_audit as pa  # noqa: E402
import screening as sc  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import clean, job_id, load_cache  # noqa: E402
from disagg_sim.workload import AGENT_WORKLOADS  # noqa: E402

CACHE = HERE / "usage_mix_cache.jsonl"
BRACKETS = HERE / "usage_mix_brackets.jsonl"
OUT = HERE / "usage_mix.json"
KV = HERE / "usage_mix_kv.jsonl"
KV_RUN = HERE / "usage_mix_kv_run.jsonl"
PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv24.log")
INT, UNA, SUB = "agent-timed-public-interactive", "agent-timed-public-unattended", "agent-measured-subagent"
AUTHOR = "agent-measured"                       # the author's interactive preset
TIMED = [INT, UNA]
# decisive cells (INV-13's S6 levers named in the brief), 2 models x 3 systems at the reference rate
LEVERS = ["base", "prefix", "keep", "swap", "adaptive", "spec", "kv-fp8", "idle-gate", "all", "prefix+keep", "prefix+swap", "prefix+adaptive",
          "prefix+adaptive+chunked+kv-fp8", "prefix+adaptive+idle-gate", "all+idle-gate"]
LEVERS_SUB = ["base", "prefix", "keep", "swap", "adaptive", "spec", "kv-fp8", "idle-gate", "all"]
SEEDS_70B = [1, 2]
# TraceLab sessions per class (inv23_timed_public_traces.json, classes): interactive and unattended (fewer than 3 typed messages), and model calls
TRACELAB = {"sessions": {"interactive": 1273, "unattended": 4030}, "calls": {"interactive": 232699, "unattended": 72004}}
MIX_LEN = 200
F10, FIRST_TTFT = "-first10", 10.0    # a variant of a preset whose attainment test allows 10 s to the first token of a session's first call (ASSUMPTION): see the method note
LIGHT_N, LIGHT_RATE, LIGHT_CALLS_PER_S = 100, 0.05, 0.24

# mix key -> (label, share of sessions that are interactive, unattended preset)
MIXES = {}
for _suffix, _una, _tag in (("", UNA, "timed unattended"), ("-sub", SUB, "sub-agent as the unattended part")):
    MIXES["mix-today" + _suffix] = (f"today: TraceLab's own session ratio, 24% interactive ({_tag})",
                                    TRACELAB["sessions"]["interactive"] / sum(TRACELAB["sessions"].values()), _una)
    MIXES["mix-unatt80" + _suffix] = (f"mostly unattended: 80% unattended ({_tag})", 0.20, _una)
    MIXES["mix-int80" + _suffix] = (f"mostly interactive: 80% interactive ({_tag})", 0.80, _una)
# TraceLab's own ratio of model calls instead of sessions: a session's calls come from the preset traces (computed when the mix is built)
MIXES["mix-calls"] = ("today by model calls: 76% of calls interactive (timed unattended)", None, UNA)


def say(step: str, what: str, k: int | None = None, n: int | None = None) -> None:
    line = f"{time.strftime('%F %T')} {step}: {what}" + (f" [{k} of {n}]" if k is not None else "")
    with open(PROGRESS, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


# ───────────────────────────────────────────────────────── mixes ──
def parents_of(tasks: list[dict]) -> list[list[dict]]:
    """Each parent task with its sub-agent children."""
    kids: dict = {}
    for t in tasks:
        if t.get("parent") is not None:
            kids.setdefault(t["parent"], []).append(t)
    return [[t] + kids.get(t["task"], []) for t in tasks if t.get("parent") is None]


def calls_per_session(key: str) -> float:
    """Model calls per simulated session of a preset (a parent and its children)."""
    ps = parents_of(AGENT_WORKLOADS[key].tasks())
    return sum(len(x["steps"]) for g in ps for x in g) / len(ps)


def interactive_share(mix: str) -> float:
    label, f, una = MIXES[mix]
    if f is not None:
        return f
    ci, cu = TRACELAB["calls"]["interactive"], TRACELAB["calls"]["unattended"]
    wi, wu = ci / (ci + cu) / calls_per_session(INT), cu / (ci + cu) / calls_per_session(una)
    return wi / (wi + wu)


def build_mix(mix: str) -> list[dict]:
    _, _, una = MIXES[mix]
    f = interactive_share(mix)
    pools = {"i": parents_of(AGENT_WORKLOADS[INT].tasks()), "u": parents_of(AGENT_WORKLOADS[una].tasks())}
    used = {"i": 0, "u": 0}
    out, tid, acc = [], 0, 0.0
    for _ in range(MIX_LEN):
        acc += f
        which = "i" if acc >= 1.0 - 1e-12 else "u"
        if which == "i":
            acc -= 1.0
        grp = pools[which][used[which] % len(pools[which])]
        used[which] += 1
        base = tid
        remap = {t["task"]: base + k for k, t in enumerate(grp)}
        for t in grp:
            d = dict(t)
            d["task"] = remap[t["task"]]
            d["parent"] = remap.get(t["parent"]) if t.get("parent") is not None else None
            out.append(d)
        tid += len(grp)
    return out


def register_mixes() -> None:
    """Register the mixes, and the ``-first10`` variants of the interactive preset and of every mix. A variant has the same trace and the same SLOs as
    its base; only the attainment test differs (``measure_ext``), so the simulation is the same."""
    from dataclasses import replace
    from speed_vs_capacity import PointPreset
    for key, (label, _, _) in MIXES.items():
        if key not in AGENT_WORKLOADS:
            AGENT_WORKLOADS[key] = PointPreset(key, label, "", ttft_slo=2.0, tpot_slo=0.03, task_list=tuple(build_mix(key)))
        if key + F10 not in AGENT_WORKLOADS:
            AGENT_WORKLOADS[key + F10] = replace(AGENT_WORKLOADS[key], key=key + F10, label=label + f"; first call allowed {FIRST_TTFT:g} s to the first token")
    if INT + F10 not in AGENT_WORKLOADS:
        AGENT_WORKLOADS[INT + F10] = replace(AGENT_WORKLOADS[INT], key=INT + F10, label=AGENT_WORKLOADS[INT].label + f"; first call allowed {FIRST_TTFT:g} s to the first token")
    for key in list(AGENT_WORKLOADS):
        if key.endswith(F10) or key in MIXES:
            agentic.N_SESSIONS.setdefault(key, 40)
            agentic.PARETO_N.setdefault(key, 40)


# ───────────────────────────────────────────────────────── simulation with extras ──
def demand_run(res) -> dict:
    """KV the sessions hold, over the whole run instead of the steady window (INV-30). A capacity-point run is a burst of sessions that all start together,
    so its steady window (``mh.steady_window``) covers only the first minutes of sessions that live for tens of minutes: the contexts in it are the early
    ones (about a third of a session's average). Here the time share of sessions waiting for a tool, and the context a waiting or running session holds,
    are weighted over every session's whole life (first arrival to last finish), which does not depend on how the load was offered."""
    bpt = res.cfg.model.kv_bytes_per_token
    by_rid = {q.rid: q for q in res.requests}
    life: dict = {}
    a_tok = w_tok = act_s = wait_s = 0.0
    for q in res.requests:
        if q.finish is None:
            continue
        lo_, hi_ = life.get(q.task, (q.arrival, q.finish))
        life[q.task] = (min(lo_, q.arrival), max(hi_, q.finish))
        a_tok += (q.prompt_len + q.output_len / 2) * (q.finish - q.arrival)
        act_s += q.finish - q.arrival
        pq = by_rid.get(q.after) if q.after is not None else None
        if pq is not None and pq.finish is not None and q.arrival > pq.finish:
            w_tok += (pq.prompt_len + pq.output_len) * (q.arrival - pq.finish)
            wait_s += q.arrival - pq.finish
    sess_s = sum(h - l for l, h in life.values())
    gb_wait = w_tok / wait_s * bpt / 1e9 if wait_s else None
    gb_act = a_tok / act_s * bpt / 1e9 if act_s else None
    share_w = wait_s / sess_s if sess_s else None
    share_a = act_s / sess_s if sess_s else None
    return {"gb_per_waiting_session": gb_wait, "gb_per_active_request": gb_act, "waiting_share_of_session_time": share_w,
            "active_requests_per_session": share_a,
            "waiting_gb_per_100_sessions": 100 * share_w * gb_wait if gb_wait is not None and share_w is not None else None,
            "active_gb_per_100_sessions": 100 * share_a * gb_act if gb_act is not None and share_a is not None else None,
            "waiting_context_tokens": w_tok / wait_s if wait_s else None, "sessions": len(life)}


def extras(res, rec: dict) -> dict:
    insts = res.instances
    bpt = res.cfg.model.kv_bytes_per_token
    blk_bytes = [i.kv_cap * i.blk * bpt for i in insts]
    total_gb = sum(blk_bytes) / 1e9
    lo, hi = mh.steady_window(list(mh._spans(res)))
    if hi - lo < 20.0:
        lo, hi = 0.0, res.horizon
    rows = [r for r in res.samples if lo <= r["t"] <= hi]
    if rows:
        in_use = sum(sum(r[f"{i.name}.kv"] * b for i, b in zip(insts, blk_bytes)) for r in rows) / len(rows) / 1e9
    else:
        in_use = None
    parked = sum((i.park_area / i.busy if i.busy else 0.0) * i.blk * bpt for i in insts) / 1e9
    H = res.horizon
    s0 = s5 = 0.0
    for i in insts:
        busy = (i.stage_busy / res.cfg.parallel_for(i.role).pp) if i.stage_busy else i.busy
        s0 += i.cost.idle_w * H
        s5 += i.cost.idle_w * (H - 0.5 * max(0.0, H - busy))
    dyn = sum(i.compute_j + i.memory_j for i in insts) + res.link.energy
    # KV the sessions hold, whatever the policy: tokens of a step's context while it runs (the prompt plus half the output) and of the context
    # a session leaves behind while it waits for a tool (prompt plus output of its last step), time-weighted over the steady window
    by_rid = {q.rid: q for q in res.requests}
    a_tok = w_tok = act_s = wait_s = 0.0
    for q in res.requests:
        if q.finish is None:
            continue
        a0, a1 = max(q.arrival, lo), min(q.finish, hi)
        if a1 > a0:
            a_tok += (q.prompt_len + q.output_len / 2) * (a1 - a0)
            act_s += a1 - a0
        pq = by_rid.get(q.after) if q.after is not None else None
        if pq is not None and pq.finish is not None:
            w0, w1 = max(pq.finish, lo), min(q.arrival, hi)
            if w1 > w0:
                w_tok += (pq.prompt_len + pq.output_len) * (w1 - w0)
                wait_s += w1 - w0
    span = hi - lo
    demand = {"active_gb": a_tok * bpt / 1e9 / span, "waiting_gb": w_tok * bpt / 1e9 / span, "active_requests": act_s / span, "sessions_waiting": wait_s / span,
              "window": [lo, hi]}
    return {"kv_demand": demand, "kv_demand_run": demand_run(res), "kv_total_gb": total_gb, "kv_in_use_gb_window": in_use, "kv_parked_gb_busy_mean": parked, "kv_bytes_per_token": bpt,
            "static_j_gate0": s0, "static_j_gate50": s5, "dynamic_j": dyn, "horizon_s": H,
            "idle_frac": 1.0 - sum(i.busy for i in insts) / len(insts) / H}


def measure_ext(job: dict) -> tuple[str, dict]:
    register_mixes()
    cap = {}
    orig = mh.simulate

    def sim(cfg, reqs):
        res = orig(cfg, reqs)
        cap["res"] = res
        return res

    mh.simulate = sim
    try:
        r = sv.measure(job)
    finally:
        mh.simulate = orig
    if "error" not in r and "res" in cap:
        r["extra24"] = extras(cap["res"], r)
        if job["preset"].endswith(F10):
            res = cap["res"]
            done = sorted((q for q in res.requests if q.finish is not None), key=lambda q: q.arrival)
            steady = done[int(len(done) * res.cfg.warmup_frac):]
            met = [q for q in steady if q.ttft <= (FIRST_TTFT if q.after is None else res.cfg.ttft_slo) and (q.tpot is None or q.tpot <= res.cfg.tpot_slo)]
            r["slo_attainment_uniform"] = r["slo_attainment"]
            r["slo_attainment"] = len(met) / len(steady) if steady else float("nan")
    return job_id(job), r


# ───────────────────────────────────────────────────────── cells and jobs ──
def cell_of(preset: str, size: str = "70b") -> tuple:
    return (f"{size.upper()} `{preset}` preset", size, None, None, preset)


def light_load(preset: str) -> tuple[float, int]:
    """(rate, sessions) of the light-load run: 0.24 model calls a second offered, so a few sessions are in flight whatever the session length
    (0.05 sessions a second for a 5-call interactive turn, 0.004 for a 58-call unattended session; at a fixed 0.05 the capacity-first design queues for hours)."""
    register_mixes()
    rate = min(LIGHT_RATE, LIGHT_CALLS_PER_S / calls_per_session(preset))
    return round(rate, 5), LIGHT_N


def light_job(cell: tuple, design: str, seed: int) -> dict:
    j = pa.job_for(cell, design, {"preset": cell[4]}, "light", seed)
    rate, n = light_load(cell[4])
    return dict(j, rate=rate, n=n)


def make_cache() -> dict:
    cache = cm.make_cache()
    cache.update(load_cache(CACHE))
    return cache


def bracket_tasks() -> list[tuple]:
    """(preset, size, seed, design) in the order they are run: the timed presets first, then the sub-agent, then the mixes."""
    out = []
    for p in TIMED:
        for seed in SEEDS_70B:
            out += [(p, "70b", seed, d) for d in cm.DESIGNS]
    out += [(p, "8b", 1, d) for p in TIMED for d in cm.DESIGNS]
    out += [(SUB, "70b", 1, d) for d in cm.DESIGNS]
    out += [(INT + F10, "70b", seed, d) for seed in SEEDS_70B for d in cm.DESIGNS] + [(INT + F10, "8b", 1, d) for d in cm.DESIGNS]
    out += [(AUTHOR, "70b", seed, d) for seed in SEEDS_70B for d in cm.DESIGNS]   # the same light run as the others (the bracket is INV-20's, cached)
    for mix in ("mix-today", "mix-unatt80", "mix-int80", "mix-calls", "mix-today-sub", "mix-unatt80-sub", "mix-int80-sub"):
        out += [(mix, "70b", 1, d) for d in cm.DESIGNS]
    for mix in ("mix-calls", "mix-int80", "mix-int80-sub"):            # the mixes whose cold first calls are a large share of the calls: the first-call reading too
        out += [(mix + F10, "70b", 1, d) for d in cm.DESIGNS]
    return out


def key_of(preset, size, seed, design) -> str:
    return f"{preset}|{size}|{seed}|{design}"


def run_bracket(arg: tuple) -> dict:
    preset, size, seed, design, wait = arg
    cell = cell_of(preset, size)
    cache = make_cache()
    run = cm.Runner(cache, wait, sim=measure_ext, path=CACHE)
    t0 = time.time()
    light = run(light_job(cell, design, seed))
    base = pa.base_of(cell, design, {"preset": preset}, seed)
    res = cb.bisect_capacity(run, base)
    rec = {"key": key_of(preset, size, seed, design), "preset": preset, "size": size, "seed": seed, "design": design,
           "light_latency_p50_s": light.get("latency_p50"), "light_latency_p95_s": light.get("latency_p95"),
           "light_tool_share": light.get("tool_wait_frac"), "light_time_split_s": light.get("time_split_s"),
           "light_tok_s_user_p50": light.get("tok_s_user_p50"), "simulated": run.n_sim, "seconds": round(time.time() - t0, 1), **cm.summarise(res)}
    r = res["record"]
    if r is not None:
        rec["window"] = r.get("window")
        rec["tool_share_at_probe"] = r.get("tool_wait_frac")
        rec["busy_frac"] = r.get("busy_frac")
        rec["extra24"] = r.get("extra24")
        rec["static_j_ok"], rec["dyn_j_ok"], rec["n_ok"] = r.get("static_j_ok"), r.get("dyn_j_ok"), r.get("n_ok")
        rec["tool_wait_kv"] = (r.get("scheduler") or {}).get("tool_wait_kv")
        rec["prefix_hit_rate"] = ((r.get("scheduler") or {}).get("prefix_cache") or {}).get("hit_rate")
    cm._append(BRACKETS, rec)
    return rec


def load_brackets() -> dict:
    return cm.load_brackets(BRACKETS)


# ───────────────────────────────────────────────────────── decisive cells ──
def s6_jobs(preset: str) -> list[dict]:
    levers = LEVERS_SUB if preset == SUB else LEVERS
    return [sc.jobs_for(m, s, preset, lv, {}, "ref", None) for m in agentic.MODELS for s in agentic.SYSTEMS for lv in levers]


def s6_run(arg):
    kind, job = arg
    return agentic.measure(job)


def run_s6(presets: list[str], workers: int, wait: bool) -> None:
    import three_workloads as tw
    cache = load_cache(CACHE)
    tasks = [("s6", j) for p in presets for j in s6_jobs(p)]
    todo = [t for t in tasks if tw.tid(*t) not in cache]
    say("s6", f"{len(tasks)} decisive-cell runs, {len(tasks) - len(todo)} cached, {len(todo)} to run", 0, len(todo))
    recent, t0, done = [], time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as ex, CACHE.open("a") as f:
        pending = list(todo)
        while pending:
            if wait:
                agentic.wait_for_room(6 * 3600, lambda m: None, recent)
            batch, pending = pending[:workers * 2], pending[workers * 2:]
            for t, r in zip(batch, ex.map(tw.run, batch)):
                cache[tw.tid(*t)] = r
                f.write(json.dumps({"id": tw.tid(*t), "result": clean(r)}) + "\n")
                f.flush()
                recent.append((time.time(), r.get("seconds", 0.0)))
                done += 1
            say("s6", f"batch ok, {(time.time() - t0) / 60:.0f} min", done, len(todo))


def run_brackets(workers: int, wait: bool, only: list[str] | None = None) -> None:
    todo_all = [t for t in bracket_tasks() if not only or t[0] in only]
    done = load_brackets()
    todo = [t for t in todo_all if key_of(*t) not in done]
    say("brackets", f"{len(todo_all)} brackets, {len(todo_all) - len(todo)} done, {len(todo)} to run", 0, len(todo))
    t0, n = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_bracket, t + (wait,)): t for t in todo}
        for f in list(futs):
            pass
        pending = set(futs)
        while pending:
            fin = [f for f in pending if f.done()]
            for f in fin:
                pending.discard(f)
                t = futs[f]
                try:
                    r = f.result()
                except Exception as e:  # noqa: BLE001
                    say("brackets", f"ERROR {t}: {e!r}")
                    continue
                n += 1
                say("brackets", f"{r['preset']} {r['size']} seed {r['seed']} {r['design']}: {r['status']} lo {r['lo']} hi {r['hi']}, "
                    f"${r.get('usd_per_task') or 0:.4f} a task, {r['simulated']} runs, {r['seconds']:.0f} s", n, len(todo))
            time.sleep(5)
    say("brackets", f"batch finished in {(time.time() - t0) / 60:.0f} min", n, len(todo))


STEADY = HERE / "usage_mix_steady.jsonl"
STEADY_N = 200


def run_steady_task(arg: tuple) -> dict:
    """A check on a capacity-first bracket whose probe fell back to a whole-run window (a short burst of sessions: the sessions in progress averaged
    over the whole run, including the tail of the slowest session, understates the load held at the target). Sessions arrive as a Poisson process
    at a constant rate (200 sessions, ``stage`` 5 jobs of the same configuration); the rate is doubled from 0.005 a second while 90% of calls meet
    the target, then bisected four times; the capacity is the sessions in progress of the largest passing rate and the cost is ``score(extrapolate=False)``."""
    preset, size, seed, wait = arg
    cell = cell_of(preset, size)
    base = pa.base_of(cell, "capacity", {"preset": preset}, seed)
    runs = []

    def at(rate):
        if wait:
            agentic.wait_for_room(6 * 3600, lambda m: None, [])
        _, r = measure_ext(dict(base, rate=round(rate, 6), n=STEADY_N, stage=5))
        runs.append({"rate": round(rate, 6), "slo": r.get("slo_attainment"), "in_progress": r.get("concurrent_sessions"), "window": r.get("window")})
        return r

    t0 = time.time()
    rate, lo, hi, best = 0.005, None, None, None
    while rate <= 2.0:
        r = at(rate)
        if cb.meets(r):
            lo, best, rate = rate, r, rate * 2
        else:
            hi = rate
            break
    if lo is not None and hi is not None:
        for _ in range(4):
            mid = math.sqrt(lo * hi)
            r = at(mid)
            if cb.meets(r):
                lo, best = mid, r
            else:
                hi = mid
    out = {"key": key_of(preset, size, seed, "capacity"), "n": STEADY_N, "runs": runs, "rate_pass": lo, "rate_fail": hi, "seconds": round(time.time() - t0, 1)}
    if best is not None:
        sc_ = mh.score(best, extrapolate=False)
        out.update(sessions_in_progress=best.get("concurrent_sessions"), usd_per_task=sc_.get("usd_total") if sc_["meets_slo"] else None,
                   window=best.get("window"), busy_frac=best.get("busy_frac"), kv_peak_frac=best.get("kv_peak_frac"), extra24=best.get("extra24"))
    cm._append(STEADY, out)
    return out


def run_steady(workers: int, wait: bool) -> None:
    done = {}
    if STEADY.exists():
        for line in STEADY.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["key"]] = r
    todo = [r for r in load_brackets().values() if r["design"] == "capacity" and r["status"] == "bracketed" and r.get("window") == "whole run"
            and r["preset"] != AUTHOR and "ttft6" not in r["key"] and r["key"] not in done]
    say("steady", f"{len(todo)} capacity-first brackets with a whole-run window to re-check at steady arrival rates", 0, len(todo))
    n = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(run_steady_task, [(t["preset"], t["size"], t["seed"], wait) for t in todo]):
            n += 1
            say("steady", f"{r['key']}: rate {r['rate_pass']} passes, {r.get('sessions_in_progress') or 0:.1f} in progress, ${r.get('usd_per_task') or 0:.4f} a task, {len(r['runs'])} runs", n, len(todo))


def run_kv_task(arg: tuple) -> dict:
    """Re-simulate the capacity-point run of one finished bracket to record the KV the sessions hold (``extra24.kv_demand``); timing is unchanged."""
    rec, wait = arg
    if wait:
        agentic.wait_for_room(6 * 3600, lambda m: None, [])
    cell = cell_of(rec["preset"], rec["size"])
    base = pa.base_of(cell, rec["design"], {"preset": rec["preset"]}, rec["seed"])
    job = cb.probe_job(base, rec["lo"])
    _, r = measure_ext(job)
    out = {"key": rec["key"], "extra24": r.get("extra24"), "same_run": abs((r.get("concurrent_sessions") or 0) - (rec.get("sessions_in_progress") or 0)) < 1e-6}
    cm._append(KV, out)
    return out


def run_kv_run_task(arg: tuple) -> dict:
    """Re-simulate the capacity-point run of one mix bracket and record the whole-run KV demand (``kv_demand_run``); timing is unchanged (INV-30)."""
    rec, wait = arg
    if wait:
        agentic.wait_for_room(6 * 3600, lambda m: None, [])
    cell = cell_of(rec["preset"], rec["size"])
    base = pa.base_of(cell, rec["design"], {"preset": rec["preset"]}, rec["seed"])
    job = cb.probe_job(base, rec["lo"])
    _, r = measure_ext(job)
    ex = r.get("extra24") or {}
    out = {"key": rec["key"], "kv_demand_run": ex.get("kv_demand_run"), "kv_bytes_per_token": ex.get("kv_bytes_per_token"),
           "same_run": abs((r.get("concurrent_sessions") or 0) - (rec.get("sessions_in_progress") or 0)) < 1e-6}
    cm._append(KV_RUN, out)
    return out


def run_kv_run(workers: int, wait: bool, only: list[str]) -> None:
    done = set()
    if KV_RUN.exists():
        done = {json.loads(l)["key"] for l in KV_RUN.read_text().splitlines() if l.strip()}
    todo = [r for r in load_brackets().values() if r["status"] == "bracketed" and r["preset"] in MIXES and r["key"] not in done and (not only or r["preset"] in only)]
    todo.sort(key=lambda r: (r["design"] != "capacity", r["key"]))
    say("kvrun", f"{len(todo)} capacity-point runs to re-simulate for the whole-run KV demand", 0, len(todo))
    n = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(run_kv_run_task, [(t, wait) for t in todo]):
            n += 1
            say("kvrun", f"{r['key']} same run: {r['same_run']}", n, len(todo))


def run_kv(workers: int, wait: bool) -> None:
    done = {}
    if KV.exists():
        for line in KV.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["key"]] = r
    todo = [r for r in load_brackets().values() if r["status"] == "bracketed" and r["preset"] != AUTHOR and r["key"] not in done and "kv_demand" not in (r.get("extra24") or {})]
    say("kv", f"{len(todo)} capacity-point runs to re-simulate for the KV the sessions hold", 0, len(todo))
    n = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(run_kv_task, [(t, wait) for t in todo]):
            n += 1
            say("kv", f"{r['key']} same run: {r['same_run']}", n, len(todo))


# ───────────────────────────────────────────────────────── report ──
EPS = 0.005


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def gm(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def s6_runs(cache: dict) -> dict:
    import three_workloads as tw
    return tw.s6_runs(cache)


def s6_report(cache: dict) -> dict:
    import three_workloads as tw
    runs = s6_runs(cache)
    out = {}
    cells = lambda w: [(m, s, w) for m in agentic.MODELS for s in agentic.SYSTEMS]  # noqa: E731
    for w in [AUTHOR] + TIMED + [SUB]:
        per = {}
        for lever in LEVERS:
            row = {}
            for name in ("latency_p50", "energy_per_task", "cost_per_success"):
                gs = {"|".join(c[:2]): sc.cell_gains(runs, *c, "ref", lever, name) for c in cells(w)}
                v = [g for g in gs.values() if g is not None]
                row[name] = {"median": med(v), "geomean": tw.gmg(v), "min": min(v) if v else None, "max": max(v) if v else None, "cells": len(v), "per_cell": gs}
            per[lever] = row
        marg = {}
        for new, onto, stack in (("keep", "prefix", "prefix+keep"), ("swap", "prefix", "prefix+swap"), ("adaptive", "prefix", "prefix+adaptive"),
                                 ("idle-gate", "prefix+adaptive", "prefix+adaptive+idle-gate"), ("idle-gate", "all", "all+idle-gate")):
            row = {}
            for name in ("latency_p50", "energy_per_task", "cost_per_success"):
                xs = []
                for c in cells(w):
                    a, b = sc.cell_gains(runs, *c, "ref", stack, name), sc.cell_gains(runs, *c, "ref", onto, name)
                    if a is not None and b is not None and b != 1:
                        xs.append(1 - (1 - a) / (1 - b))
                row[name] = {"median": med(xs), "geomean": tw.gmg(xs), "min": min(xs) if xs else None, "max": max(xs) if xs else None, "cells": len(xs)}
            marg[f"{new} | {onto}"] = row
        shares, sat = {}, {}
        for lv in ("all", "prefix+adaptive+chunked+kv-fp8"):
            xs = {"|".join(c[:2]): (runs.get((*c, "ref", lv)) or {}).get("tool_wait_frac") for c in cells(w)}
            shares[lv] = {"median": med(list(xs.values())), "per_cell": xs}
        for lv in ("all",):
            sat[lv] = {"|".join(c[:2]): (runs.get((*c, "ref", lv)) or {}).get("slo_attainment") for c in cells(w)}
        gate, gate_gm = {}, {}
        for s in agentic.SYSTEMS:
            gs = [sc.cell_gains(runs, m, s, w, "ref", "idle-gate", "energy_per_task") for m in agentic.MODELS]
            gate[s] = med(gs)
            gate_gm[s] = tw.gmg(gs)
        out[w] = {"levers": per, "marginals": marg, "tool_share": shares, "slo_attainment_all": sat, "idle_gate_energy_by_system": gate,
                  "idle_gate_energy_by_system_geomean": gate_gm}
    return out


def mix_info() -> dict:
    register_mixes()
    out = {}
    for key, (label, _, una) in MIXES.items():
        f = interactive_share(key)
        ci, cu = calls_per_session(INT), calls_per_session(una)
        out[key] = {"label": label, "unattended_preset": una, "interactive_session_share": f,
                    "interactive_call_share": f * ci / (f * ci + (1 - f) * cu), "calls_per_session": {"interactive": ci, "unattended": cu},
                    "parent_tasks": MIX_LEN, "tasks": len(AGENT_WORKLOADS[key].tasks())}
    return out


def load_steady() -> list:
    out = {}
    if STEADY.exists():
        for line in STEADY.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return list(out.values())


def merge_kv(done: dict) -> dict:
    """Bracket records with the KV-demand fields of the ``kv`` phase added to ``extra24`` where the bracket's own run did not record them."""
    if KV.exists():
        for line in KV.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["key"] in done and r.get("extra24"):
                    done[r["key"]] = dict(done[r["key"]], extra24=dict(done[r["key"]].get("extra24") or {}, **r["extra24"]))
    if KV_RUN.exists():                                    # the whole-run KV demand (INV-30), where it was re-simulated
        for line in KV_RUN.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["key"] in done and r.get("kv_demand_run"):
                    done[r["key"]] = dict(done[r["key"]], extra24=dict(done[r["key"]].get("extra24") or {}, kv_demand_run=r["kv_demand_run"]))
    return done


def build() -> dict:
    cache = load_cache(CACHE)
    done = {k: v for k, v in load_brackets().items() if "ttft6" not in k}        # an abandoned variant (a uniform 6 s target) is not reported
    out = {"meta": {"rung": "R4 (system-level simulation; nothing measured on hardware)", "probe": "bracketing probe (capacity_bisect)",
                    "designs": sv.DESIGNS, "stack": mh.STACK, "seeds_70b": SEEDS_70B, "light": {"n": LIGHT_N, "rate": LIGHT_RATE, "calls_per_s": LIGHT_CALLS_PER_S},
                    "tracelab": TRACELAB, "mix_len": MIX_LEN, "runs_in_cache": len(cache), "n_brackets": len(done),
                    "n_not_bracketed": sum(1 for r in done.values() if r["status"] != "bracketed")},
           "s6": s6_report(cache), "mixes": mix_info(), "brackets": list(merge_kv(done).values()), "steady_checks": load_steady()}
    # INV-20's brackets for the author's interactive preset (summaries; same job identity)
    inv20 = cm.load_brackets()
    out["inv20_author_interactive"] = [r for k, r in inv20.items() if r.get("preset") == AUTHOR]
    OUT.write_text(json.dumps(clean(out), indent=1, sort_keys=True) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="", choices=["", "s6", "brackets", "kv", "steady", "kvrun"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--only", default="", help="comma list of presets (brackets) or presets (s6)")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    only = [x for x in a.only.split(",") if x]
    if a.plan:
        print(len(bracket_tasks()), "brackets;", sum(len(s6_jobs(p)) for p in TIMED + [SUB]), "decisive-cell runs")
        return
    if a.report:
        build()
        return
    if a.phase == "s6":
        run_s6(only or TIMED + [SUB], min(a.workers, 2), a.wait)
    elif a.phase == "brackets":
        run_brackets(min(a.workers, 2), a.wait, only)
    elif a.phase == "kv":
        run_kv(min(a.workers, 2), a.wait)
    elif a.phase == "steady":
        run_steady(min(a.workers, 2), a.wait)
    elif a.phase == "kvrun":
        run_kv_run(min(a.workers, 2), a.wait, only)


if __name__ == "__main__":
    main()
