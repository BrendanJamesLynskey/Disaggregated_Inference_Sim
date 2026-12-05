"""Where a commodity GPU system runs out on agent workloads, and where it does not (brief INV-25, RQ-17).

    python examples/reference_bottlenecks.py --plan                # the cells and what is cached
    python examples/reference_bottlenecks.py --wait               # the brackets -> reference_bottlenecks_cache.jsonl, _brackets.jsonl
    python examples/reference_bottlenecks.py --wait --only 70b    # one model
    python examples/reference_bottlenecks.py --report             # examples/reference_bottlenecks.json from the caches, no simulation

Run it only while the machine has room (load under 6, more than 12 GB available; ``--wait`` polls) and under
``systemd-run --user --scope -p MemoryMax=6G nice -n 15``; at most 2 workers.

Method. Rung R4 (the system-level simulator; nothing measured on hardware). Reference systems: A, 8 H100 SXM in one node (NVLink 4 inside the
node, PCIe Gen5 x16 per GPU to the host), and B, 8 B200 (NVLink 5, PCIe Gen5 x16). Software: INV-06's best stack
(``memory_hierarchy.STACK``: prefix caching, chunked prefill with a 2,048-token budget, FP8 KV, adaptive tool-wait KV policy) with the KV that
the adaptive policy parks going to host DRAM over each GPU's own PCIe link (``kv = park-host``: 64 GB/s per GPU, the KV sharded over the
instance's GPUs). The simulator runs two colocated instances of one model; the node holds ``8 / chips-per-instance`` instances, so the
node's session capacity is the two-instance capacity times ``8 / (2 x chips-per-instance)`` (derived, linear, instances do not interact).
Chips per instance are the rule of ``memory_hierarchy.build_cfg`` (the smallest TP whose weight shard is at most 65% of 90% of the HBM):
Llama-3-70B TP 4 on H100 and TP 2 on B200, Llama-3-8B TP 1 on both (Mixtral-8x7B TP 2 on H100, TP 1 on B200).
The capacity of a cell is INV-19's bracketing probe (``capacity_bisect.bisect_capacity``): the largest burst of sessions in which 90% of
model calls meet the preset's TTFT and TPOT targets, a measured run on each side. At the run of that largest count (``lo``) every step is
logged (an opt-in wrapper on ``ScheduledInstance.sched_step``; the simulation itself is unchanged and bit-identical) and the steps inside the
steady window are summed into the shares of device time, the energy split, and utilisations of HBM bandwidth, compute, the scale-up link
and the host link. A mixed (chunked) step's time is shared between prefill and decode in the ratio of the times the two parts would take
alone (a derived attribution, not a measurement). Task wall time is the critical path of finished tasks: queueing (arrival to first
admission), prefill (admission to first token), decode (first token to last), host link (the KV swap time that stalled a step the request
was in; subtracted from the phase it fell in) and tool wait.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import capacity_bisect as cb  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import probe_audit as pa  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import _spans, clean, job_id, load_cache, steady_window  # noqa: E402
from disagg_sim import sim as simmod  # noqa: E402
from disagg_sim.agent_metrics import critical_path, summarise_tasks, task_table  # noqa: E402
from disagg_sim.workload import AGENT_WORKLOADS  # noqa: E402

CACHE = HERE / "reference_bottlenecks_cache.jsonl"
BRACKETS = HERE / "reference_bottlenecks_brackets.jsonl"
OUT = HERE / "reference_bottlenecks.json"
PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv25.log")
READ_ONLY = ["speed_vs_capacity_cache.jsonl", "model_churn_cache.jsonl", "probe_audit_cache.jsonl"]   # calibration runs only
MODELS = {"70b": "llama3-70b", "8b": "llama3-8b", "mixtral": "mixtral-8x7b"}
SYSTEMS = ("h100", "b200")
NODE_GPUS = 8
PCIE5_GBPS = 64.0
# workload key -> ("preset", name) or ("shape", t, share): the INV-15 shape at t, its tool wait calibrated per size to the share
WORKLOADS = {
    "interactive": ("preset", "agent-measured"),
    "subagent": ("preset", "agent-measured-subagent"),
    "timed-interactive": ("preset", "agent-timed-public-interactive"),
    "timed-unattended": ("preset", "agent-timed-public-unattended"),
    "public": ("preset", "agent-public"),
    "reasoning": ("shape", 1.0, 0.10),
}
SEED = 1


def say(msg: str) -> None:
    with open(PROGRESS, "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


def _append(path: Path, obj: dict) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(obj) + "\n").encode())
    finally:
        os.close(fd)


# ───────────────────────────────────────────────── one instrumented run ──
STEPS: list = []


def install_log() -> None:
    """Wrap ``ScheduledInstance.sched_step`` to log each step (opt-in: only this script installs it; the wrapper changes nothing it times)."""
    cls = simmod.ScheduledInstance
    if getattr(cls, "_inv25", False):
        return
    orig = cls.sched_step

    def wrapped(self, cost, label, batch, rows=None):
        swap = self.swap_t
        dev = self.cost
        t_pre, t_dec = 0.0, cost.time
        if label.startswith("prefill"):
            t_pre, t_dec = cost.time, 0.0
        elif label.startswith("step") and rows:
            dec = [r for r, _ in rows if r.done_prompt >= r.target]
            part = [(r, w) for r, w in rows if r.done_prompt < r.target]
            if part:
                ctx = sum(r.prompt_len + r.tokens_out for r in dec)
                try:
                    a = dev.step_mixed(0, 0, [(r.done_prompt, c, False) for r, c in part]).time
                    b = dev.decode_sum(ctx, len(dec)).time if dec else 0.0
                    f = a / (a + b) if a + b > 0 else 1.0
                except Exception:       # noqa: BLE001  (a cost model that cannot split: attribute by tokens)
                    pre_tok = sum(c for _, c in part)
                    f = pre_tok / (pre_tok + len(dec))
                t_pre, t_dec = cost.time * f, cost.time * (1 - f)
        sw_b = (self.swap_in_bytes + self.swap_out_bytes) - getattr(self, "_inv25_sw", 0.0)
        self._inv25_sw = self.swap_in_bytes + self.swap_out_bytes
        if rows:
            for r, _ in rows:
                r._sw_pre = getattr(r, "_sw_pre", 0.0)
                r._sw_dec = getattr(r, "_sw_dec", 0.0)
                if r.done_prompt >= r.target and r.tokens_out > 0:
                    r._sw_dec += swap
                else:
                    r._sw_pre += swap
        rec = dict(inst=self.idx, t0=self.env.now, T=cost.time + swap, pre=t_pre, dec=t_dec, swap=swap, swap_b=sw_b,
                   flops=cost.flops, bytes=cost.bytes, comm=getattr(cost, "comm_time", 0.0), cb=cost.bound == "compute",
                   j=cost.energy, batch=batch)
        yield from orig(self, cost, label, batch, rows)
        STEPS.append(rec)

    cls.sched_step = wrapped
    cls._inv25 = True


def pct(xs, p):
    s = sorted(xs)
    return s[min(len(s) - 1, int(p / 100 * len(s)))] if s else None


HOST_SCHED = dict(sched="host", sched_rtt_s=10e-6, sched_host_base_s=200e-6, sched_host_per_seq_s=1e-6, sched_host_per_session_s=0.2e-6,
                  sched_host_event_s=20e-6)     # INV-12's host-scheduler case: 10 us round trip, 200 us base (ASSUMPTIONS there)


def build_cfg(job: dict):
    cfg, info = _build_cfg(job)
    if job.get("host_sched"):
        cfg = replace(cfg, **HOST_SCHED)
    cf = job.get("cf")                        # counterfactual: one resource of the device doubled (absent from every other job)
    if cf:
        d = cfg.device
        d = {"kvcap": replace(d, mem_capacity=2 * d.mem_capacity), "bw": replace(d, mem_bw=2 * d.mem_bw),
             "flops": replace(d, peak_flops=2 * d.peak_flops)}[cf]
        cfg = replace(cfg, device=d)
    return cfg, info


_build_cfg = mh.build_cfg
mh.build_cfg = build_cfg


def measure(job: dict) -> dict:
    t0 = time.perf_counter()
    install_log()
    STEPS.clear()
    key = sv.register(job)
    cap = {}
    orig = mh.simulate
    mh.simulate = lambda cfg, reqs: cap.setdefault("res", orig(cfg, reqs))
    try:
        r = mh.measure(dict(job, preset=key))
    finally:
        mh.simulate = orig
    r = dict(r, job=job)
    if "error" in r or "res" not in cap:
        return r
    res = cap["res"]
    cfg, dev = res.cfg, res.cfg.device
    lo, hi = steady_window(list(_spans(res)))
    if hi - lo < 20.0:
        lo, hi = 0.0, res.horizon
    win = hi - lo
    n_inst = len(res.instances)
    n_dev = res.instances[0].cost.n_devices
    inst_s = win * n_inst
    # steps inside the window, by their end time
    st = [s for s in STEPS if lo <= s["t0"] + s["T"] <= hi]
    S = lambda k: sum(s[k] for s in st)  # noqa: E731
    busy = S("T")
    pcie_bw = mh.HOST_LINK.bandwidth * n_dev                    # the KV is sharded over the instance's GPUs, one link each
    bytes_hbm, flops = S("bytes"), S("flops")
    # per-device figures: a step's bytes and flops are the instance's (n_dev devices together)
    mbu = bytes_hbm / (inst_s * dev.mem_bw * n_dev)
    mfu = flops / (inst_s * dev.peak_flops * n_dev)
    mbu_busy = bytes_hbm / (busy * dev.mem_bw * n_dev) if busy else 0.0
    dyn_j = S("j")
    pre_f = S("pre") / (S("pre") + S("dec")) if S("pre") + S("dec") else 0.0
    link_j = S("swap_b") * 8 * mh.HOST_LINK.pj_per_bit * 1e-12
    static_busy = dev.idle_w * n_dev * busy
    static_idle = dev.idle_w * n_dev * max(0.0, inst_s - busy)
    tot_j = dyn_j + link_j + static_busy + static_idle
    # tasks: the critical path of every finished task
    by_rid = {q.rid: q for q in res.requests}
    groups: dict = {}
    for q in res.requests:
        if q.task is not None:
            groups.setdefault(q.task, []).append(q)
    acc = dict(queue=0.0, prefill=0.0, decode=0.0, host=0.0, tool=0.0)
    n_t = 0
    ctxs, kv_tok = [], res.cfg.model.kv_bytes_per_token
    for tid, reqs in groups.items():
        if any(q.finish is None for q in reqs):
            continue
        last = max((q for q in reqs if q.agent == 0), key=lambda q: q.step)
        for q, wait in critical_path(last, by_rid):
            ft = q.first_token if q.first_token is not None else q.finish
            sp, sd = getattr(q, "_sw_pre", 0.0), getattr(q, "_sw_dec", 0.0)
            acc["queue"] += q.prefill_start - q.arrival
            acc["prefill"] += max(0.0, ft - q.prefill_start - sp)
            acc["decode"] += max(0.0, q.finish - ft - sd)
            acc["host"] += sp + sd
            acc["tool"] += wait
        ctxs.append(max(q.prompt_len + q.output_len for q in reqs))
        n_t += 1
    task = {k: v / n_t for k, v in acc.items()} if n_t else {}
    rows = task_table(res, seed=job.get("seed", SEED))
    ok = [x for x in rows if not x["failed"]]
    sess = r["concurrent_sessions"]
    ttft_miss = sum(1 for q in res.requests if q.finish is not None and q.ttft is not None and q.ttft > cfg.ttft_slo)
    tpot_miss = sum(1 for q in res.requests if q.finish is not None and q.tpot is not None and q.tpot > cfg.tpot_slo)
    calls = sum(1 for q in res.requests if q.finish is not None)
    in_tok = sum(q.prompt_len for q in res.requests if q.finish is not None and lo <= q.finish <= hi)
    out_tok = sum(q.output_len for q in res.requests if q.finish is not None and lo <= q.finish <= hi)
    kv_cap_tok = sum(i.cost.kv_capacity_tokens for i in res.instances)
    kvmax = max((v for row in res.samples for k, v in row.items() if k.endswith(".kv")), default=0.0)
    sch = r.get("scheduler", {})
    r.update(
        inv25=dict(
            window_s=win, window_kind=r["window"], instances=n_inst, gpus=n_inst * n_dev, steps=len(st),
            time_share=dict(prefill=S("pre") / inst_s, decode=S("dec") / inst_s, host_link=S("swap") / inst_s, idle=max(0.0, 1 - busy / inst_s)),
            prefill_share_of_busy_compute_work=pre_f,
            hbm_bw_util=mbu, hbm_bw_util_when_busy=mbu_busy, compute_util=mfu, compute_bound_share_of_busy=(sum(s["T"] for s in st if s["cb"]) / busy if busy else 0.0),
            scale_up_share_of_busy=S("comm") / busy if busy else 0.0,
            host_link=dict(bytes_per_s_per_gpu=S("swap_b") / win / n_dev / n_inst, util=S("swap_b") / (win * n_inst * pcie_bw),
                           time_share=S("swap") / inst_s),
            energy_j=dict(dynamic=dyn_j, host_link=link_j, static_busy=static_busy, static_idle=static_idle, total=tot_j,
                          dyn_prefill=dyn_j * pre_f, dyn_decode=dyn_j * (1 - pre_f)),
            avg_board_w=tot_j / (inst_s * n_dev) if inst_s else 0.0, tdp_w=dev.tdp_w, idle_w=dev.idle_w,
            task_s=dict(task, latency=sum(task.values()) if task else None, n=n_t),
            tool_share=task["tool"] / sum(task.values()) if task else None,
            task_energy_j=dict(mean=sum(x["energy_j"] for x in ok) / len(ok) if ok else None,
                               dynamic=sum(x["dynamic_j"] for x in ok) / len(ok) if ok else None,
                               static=sum(x["static_j"] for x in ok) / len(ok) if ok else None),
            context_tokens=dict(task_max_median=pct(ctxs, 50), task_max_p95=pct(ctxs, 95)),
            kv=dict(bytes_per_token=kv_tok, capacity_tokens_per_instance=kv_cap_tok / n_inst, peak_frac=kvmax,
                    gb_per_session_at_median_ctx=(pct(ctxs, 50) or 0) * kv_tok / 1e9),
            miss=dict(calls=calls, ttft=ttft_miss / calls if calls else None, tpot=tpot_miss / calls if calls else None),
            preemptions=sch.get("preemptions"), recompute_tokens=sch.get("recompute_tokens"),
            tokens_per_s=dict(prompt=in_tok / win, output=out_tok / win),
            sched_exposed_share=sum(i.sched_exposed for i in res.instances) / (res.horizon * n_inst), sched_decisions=sum(i.sched_decisions for i in res.instances),
            steps_per_s_per_instance=len(st) / win / n_inst, mean_step_s=busy / len(st) if st else None,
            decode_batch_mean=(sum(s["batch"] * s["T"] for s in st) / busy) if busy else None))
    r["seconds"] = time.perf_counter() - t0
    return r


def worker(job: dict) -> tuple[str, dict]:
    return job_id(job), measure(job)


# ───────────────────────────────────────────────── cells ──
def make_cache() -> dict:
    cache: dict = {}
    for f in READ_ONLY:
        cache.update(load_cache(HERE / f))
    cache.update(load_cache(CACHE))
    return cache


class Runner:
    def __init__(self, cache: dict, wait: bool):
        self.cache, self.wait, self.recent, self.n_sim = cache, wait, [], 0

    def __call__(self, job: dict) -> dict:
        jid = job_id(job)
        if jid in self.cache:
            return self.cache[jid]
        if self.wait:
            from agentic import wait_for_room
            wait_for_room(6 * 3600, lambda m: say(f"wait: {m}"), self.recent)
        _, r = worker(job)
        self.cache[jid] = r
        _append(CACHE, {"id": jid, "result": clean(r)})
        self.recent.append((time.time(), r.get("seconds", 0.0)))
        self.n_sim += 1
        return r


def source(cache: dict, size: str, wl: str) -> dict | None:
    w = WORKLOADS[wl]
    if w[0] == "preset":
        return {"preset": w[1]}
    wait = pa.wait_for(cache, size, w[1], w[2], SEED)
    return None if wait is None else pa.pt(w[1], wait, w[2], SEED)


def base_job(cache: dict, size: str, system: str, wl: str, kv: str = "park-host") -> dict | None:
    src = source(cache, size, wl)
    if src is None:
        return None
    return dict(model=MODELS[size], stack=mh.STACK, placement=system, sram_gib=0.0, kv=kv, **src, **({} if "preset" in src else {"preset": "agent"}))


def cell_key(size: str, system: str, wl: str, kv: str = "park-host") -> str:
    return f"{size}|{system}|{wl}|{kv}"


def run_cell(arg: tuple) -> dict:
    size, system, wl, kv, wait = arg
    cache = make_cache()
    run = Runner(cache, wait)
    base = base_job(cache, size, system, wl, kv)
    if base is None:                                           # a reasoning-shape tool wait needs its light-load calibration run
        run(pa.cal_job(size, 1.0, SEED))
        base = base_job(run.cache, size, system, wl, kv)
    t0 = time.time()
    res = cb.bisect_capacity(run, base, n_max=640)
    rec = {"key": cell_key(size, system, wl, kv), "size": size, "system": system, "workload": wl, "kv": kv, "status": res["status"],
           "lo": res["lo"], "hi": res["hi"], "runs": res["runs"], "simulated": run.n_sim, "seconds": round(time.time() - t0, 1),
           "record": res["record"], "record_hi": run.cache.get(job_id(cb.probe_job(base, res["hi"]))) if res["hi"] else None,
           "wait_ms": (base.get("point") or {}).get("wait_ms")}
    _append(BRACKETS, clean(rec))
    return rec


def load_brackets() -> dict:
    out = {}
    if BRACKETS.exists():
        for line in BRACKETS.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


def run_extra(arg: tuple) -> tuple:
    """One extra run at a bracketed cell's capacity: ``light`` (12 sessions at 0.1 per second), ``sched`` (a host scheduler, INV-12's 200 us
    case, at the capacity count) or ``keep`` (KV pinned over tool waits instead of parked, at the capacity count)."""
    key, kind, wait = arg
    cache = make_cache()
    run = Runner(cache, wait)
    done = load_brackets()[key]
    size, system, wl = done["size"], done["system"], done["workload"]
    base = base_job(cache, size, system, wl, done["kv"])
    if done["lo"] is None:
        return key, kind, None
    if kind == "light":
        job = dict(base, rate=sv.LIGHT_RATE, n=sv.LIGHT_N, stage=1)
    elif kind in ("c2", "c8"):                  # INV-04b's concurrencies (2 and 8 sessions started together), for the idle-power cross-check
        job = dict(base, rate=mh.PROBE_RATE, n=int(kind[1:]), stage=1)
    elif kind == "sched":
        job = dict(cb.probe_job(base, done["lo"]), host_sched=True)
    elif kind.startswith("cf-"):
        if done["hi"] is None:
            return key, kind, None
        job = dict(cb.probe_job(base, done["hi"]), cf=kind[3:])
    else:
        job = cb.probe_job(dict(base, kv="native"), done["lo"])
    return key, kind, run(job)


SLIM = ("slo_attainment", "concurrent_sessions", "busy_frac", "kv_peak_frac", "devices", "chips_per_instance", "tp", "pp", "n_ok", "n_tasks",
        "success_rate", "latency_mean", "latency_p50", "latency_p95", "tool_wait_frac", "tok_s_user_p50", "tok_s_device", "avg_power_w", "window",
        "sessions", "scheduler", "inv25", "job", "error", "idle_w_total", "horizon_s", "j_per_success", "dev_s_all")


def slim(rec: dict | None) -> dict | None:
    return None if rec is None else {k: rec[k] for k in SLIM if k in rec}


def report() -> None:
    """examples/reference_bottlenecks.json from the caches (no simulation): every bracket, the run on each side, the extra runs."""
    cache = make_cache()
    cells = []
    for key, b in sorted(load_brackets().items()):
        base = base_job(cache, b["size"], b["system"], b["workload"], b["kv"])
        extras = {}
        if b["lo"] is not None and base is not None:
            for kind, job in (("light", dict(base, rate=sv.LIGHT_RATE, n=sv.LIGHT_N, stage=1)),
                              ("c2", dict(base, rate=mh.PROBE_RATE, n=2, stage=1)), ("c8", dict(base, rate=mh.PROBE_RATE, n=8, stage=1)),
                              ("sched", dict(cb.probe_job(base, b["lo"]), host_sched=True)),
                              ("keep", cb.probe_job(dict(base, kv="native"), b["lo"]))):
                extras[kind] = slim(cache.get(job_id(job)))
            if b["hi"] is not None:
                for cf in ("kvcap", "bw", "flops"):
                    extras["cf-" + cf] = slim(cache.get(job_id(dict(cb.probe_job(base, b["hi"]), cf=cf))))
        cells.append({k: b[k] for k in ("key", "size", "system", "workload", "kv", "status", "lo", "hi", "runs", "simulated", "wait_ms")}
                     | {"record_lo": slim(b["record"]), "record_hi": slim(b["record_hi"]), "extras": extras})
    meta = {"rung": "R4 (system-level simulation; nothing measured on hardware)", "seed": SEED, "stack": mh.STACK, "kv": "park-host (adaptive tool-wait policy, KV to host DRAM over PCIe Gen5 x16 per GPU)",
            "probe": "bracketing probe (capacity_bisect), n_max 640", "slo_target": mh.SLO_TARGET, "node_gpus": NODE_GPUS,
            "workloads": {k: list(v) for k, v in WORKLOADS.items()},
            "host_scheduler_case": HOST_SCHED, "runs_simulated": sum(1 for _ in open(CACHE)) if CACHE.exists() else 0}
    OUT.write_text(json.dumps({"meta": meta, "cells": cells}, indent=1, default=str))
    print(f"{len(cells)} cells -> {OUT}")


def todo_cells(only, wls, systems, kvs):
    return [(s, sy, w, kv) for s in only for w in wls for sy in systems for kv in kvs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--only", default="70b,8b")
    ap.add_argument("--workloads", default="interactive,public,reasoning")
    ap.add_argument("--systems", default="h100,b200")
    ap.add_argument("--kv", default="park-host")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--extras", default="", help="comma list of light,sched,keep (at the capacity count) and cf-kvcap,cf-bw,cf-flops (at the first count that misses)")
    a = ap.parse_args()
    if a.report:
        report()
        return
    cells = todo_cells(a.only.split(","), a.workloads.split(","), a.systems.split(","), a.kv.split(","))
    done = load_brackets()
    todo = [c for c in cells if cell_key(*c) not in done]
    say(f"plan: {len(cells)} cells, {len(cells) - len(todo)} done, {len(todo)} to run [0 of {len(todo)}]")
    if a.plan:
        for c in todo:
            print(c)
        return
    n = 0
    if a.extras:
        ex_todo = [(k, kind, a.wait) for k, b in done.items() if b["lo"] is not None and k.split("|")[0] in a.only.split(",") and (b["hi"] is not None or not kind.startswith("cf-"))
                   for kind in a.extras.split(",")]
        say(f"extras: {len(ex_todo)} runs ({a.extras}) [0 of {len(ex_todo)}]")
        with ProcessPoolExecutor(max_workers=min(a.workers, 2)) as ex:
            for key, kind, r in ex.map(run_extra, ex_todo):
                n += 1
                say(f"extra {key} {kind}: slo {r and r.get('slo_attainment')} [{n} of {len(ex_todo)}]")
        return
    with ProcessPoolExecutor(max_workers=min(a.workers, 2)) as ex:
        futs = {ex.submit(run_cell, (*c, a.wait)): c for c in todo}
        for f, c in futs.items():
            try:
                r = f.result()
            except Exception as e:      # noqa: BLE001
                say(f"ERROR {c}: {e!r}")
                continue
            n += 1
            say(f"cell {r['key']}: {r['status']} lo {r['lo']} hi {r['hi']}, {r['simulated']} runs, {r['seconds']:.0f} s [{n} of {len(todo)}]")


if __name__ == "__main__":
    main()
