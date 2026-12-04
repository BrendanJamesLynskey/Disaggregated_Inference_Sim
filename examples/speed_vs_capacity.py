"""Speed-first against capacity-first (brief INV-15): a crossover map over two workload axes, with the two designs at their best
configurations from INV-08 and INV-10, and H100 and B200 as the reference.

    python examples/speed_vs_capacity.py --quick           # a handful of runs, to test the script (not recorded)
    python examples/speed_vs_capacity.py                   # the runs -> examples/speed_vs_capacity_cache.jsonl
    python examples/speed_vs_capacity.py --report          # examples/speed_vs_capacity.json from the cache, no simulation

Run it only while the machine has room (load under 6 and more than 12 GB available; ``--wait`` polls, bounded) and under
``systemd-run --user --scope -p MemoryMax=8G nice``.

Method. Rung R4 (the system-level simulator; nothing measured on hardware). Two axes:

* x, the input-to-output token ratio of a task (whole prompts over outputs, as ``input_to_output`` of the trace metadata), from
  a coding-agent shape to a reasoning-heavy one (``disagg_sim.reasoning``: an ASSUMPTION, shape parameters interpolated in log
  space between two anchors). Six shapes, ``T_GRID``.
* y, the tool share of task time on the capacity-first design at light load, six values, ``S_GRID``. For each shape one calibration
  run on that design at a 1 s median tool wait gives its model time per step; the median wait that gives each share follows
  (share = wait / (wait + model time)). The same wait is then used for every design, so the share each design realises differs
  and is recorded (``tool_share``).

Designs (Llama-3-70B; 8B on the same grid as a check): ``capacity`` = INV-08's four-HBM3e-stack chip; ``speed`` = INV-08's SRAM
(1 GiB) plus HBM-for-KV placement with INV-10's pipeline overlap at M = pp (``pp_mb``; the two readings of INV-10: the instance
reading as primary, the stage-fill reading, an upper estimate, in ``cost_stage``); H100 and B200 as the reference. INV-06's best
software stack (``memory_hierarchy.STACK``) on all. Per point and design: a light-load run (0.1 sessions/s, 12 sessions: task latency
p50 and the time split) and a capacity probe (40 sessions at 3 per second, then 16, 8 and 4 when the 30 ms per token target is missed),
scored exactly as INV-08 (``memory_hierarchy.score``). One seed (1). The three measured presets are run the same way and
placed on the map at their own ratio and tool share.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import memory_hierarchy as mh  # noqa: E402
import pipeline_overlap as po  # noqa: E402
from agentic import clean, job_id, load_cache, wait_for_room  # noqa: E402
from disagg_sim import reasoning as rs  # noqa: E402
from disagg_sim.agent_metrics import critical_path  # noqa: E402
from disagg_sim.workload import AGENT_WORKLOADS, AgentPreset  # noqa: E402

CACHE = HERE / "speed_vs_capacity_cache.jsonl"
OUT = HERE / "speed_vs_capacity.json"
LOG = HERE / "speed_vs_capacity.log"
T_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
S_GRID = [0.02, 0.10, 0.30, 0.50, 0.70, 0.90]
T_GRID_8B = T_GRID
S_GRID_8B = S_GRID
PRESETS = ["agent", "agent-measured", "agent-public"]
LIGHT_RATE, LIGHT_N = 0.1, 12
PROBE_N = 40
TPOT_TARGETS = [0.015, 0.03, 0.06]              # s per token: the preset's own is 0.03; the others are the sensitivity
CAL_WAIT_MS = 1000.0
DESIGNS = {
    "70b": {"capacity": dict(placement="hbm-4", sram_gib=0.0, kv="native"),
            "speed": dict(placement="sram+hbm-kv", sram_gib=1.0, kv="native", pp_mb=40),
            "h100": dict(placement="h100", sram_gib=0.0, kv="native"),
            "b200": dict(placement="b200", sram_gib=0.0, kv="native")},
    "8b": {"capacity": dict(placement="hbm-4", sram_gib=0.0, kv="native"),
           "speed": dict(placement="sram+hbm-kv", sram_gib=1.0, kv="native", pp_mb=4),
           "h100": dict(placement="h100", sram_gib=0.0, kv="native"),
           "b200": dict(placement="b200", sram_gib=0.0, kv="native")},
}
MODEL_KEY = {"70b": "llama3-70b", "8b": "llama3-8b"}


@dataclass(frozen=True)
class PointPreset(AgentPreset):
    """An AgentPreset whose tasks are given (a generated grid point) instead of read from a file."""
    task_list: tuple = ()

    def tasks(self) -> list[dict]:
        return list(self.task_list)


def point_tasks(pt: dict) -> list[dict]:
    return rs.reasoning_tasks(pt["t"], 48, pt.get("seed", 1), pt["wait_ms"])    # INV-16: `seed` absent from every INV-15 job


def register(job: dict) -> str:
    """Make the job's workload known to ``memory_hierarchy`` under a preset key; a preset name is used as it is."""
    pt = job.get("point")
    if pt is None:
        return job["preset"]
    key = f"pt-{pt['t']}-{pt['wait_ms']:.3f}" + (f"-s{pt['seed']}" if pt.get("seed", 1) != 1 else "")
    if key not in AGENT_WORKLOADS:
        AGENT_WORKLOADS[key] = PointPreset(key, key, "", ttft_slo=2.0, tpot_slo=0.03, task_list=tuple(point_tasks(pt)))
    mh.N_SESSIONS.setdefault(key, LIGHT_N)          # memory_hierarchy.measure evaluates this default eagerly
    return key


def measure(job: dict) -> dict:
    t0 = time.perf_counter()
    key = register(job)
    cap = {}
    orig = mh.simulate
    mh.simulate = lambda cfg, reqs: cap.setdefault("res", orig(cfg, reqs))
    try:
        r = mh.measure(dict(job, preset=key))
    finally:
        mh.simulate = orig
    r = dict(r, job=job)                               # the job as given (the preset key stays internal)
    if "error" in r or "res" not in cap:
        return r
    res = cap["res"]
    done = sorted((q for q in res.requests if q.finish is not None), key=lambda q: q.arrival)
    steady = done[int(len(done) * res.cfg.warmup_frac):]
    r["slo_by_tpot"] = {f"{x:g}": sum(1 for q in steady if q.ttft <= res.cfg.ttft_slo and (q.tpot is None or q.tpot <= x)) / len(steady)
                        for x in TPOT_TARGETS}
    by_rid = {q.rid: q for q in res.requests}
    groups: dict = {}
    for q in res.requests:
        if q.task is not None:
            groups.setdefault(q.task, []).append(q)
    acc, n = dict(prefill=0.0, decode=0.0, queue=0.0, tool=0.0), 0
    for tid, reqs in groups.items():
        if any(q.finish is None for q in reqs):
            continue
        last = max((q for q in reqs if q.agent == 0), key=lambda q: q.step)
        for q, wait in critical_path(last, by_rid):
            acc["queue"] += q.prefill_start - q.arrival
            acc["prefill"] += q.handoff_start - q.prefill_start
            acc["decode"] += q.finish - q.handoff_start
            acc["tool"] += wait
        n += 1
    if n:
        r["time_split_s"] = {k: v / n for k, v in acc.items()}
    r["seconds"] = time.perf_counter() - t0
    return r


def worker(job: dict) -> tuple[str, dict]:
    return job_id(job), measure(job)


def run_jobs(jobs: list[dict], cache: dict, path: Path, workers: int, wait: bool, log) -> None:
    todo = [j for j in jobs if job_id(j) not in cache]
    log(f"{len(jobs)} jobs, {len(jobs) - len(todo)} cached, {len(todo)} to run")
    recent, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex, path.open("a") as f:
        pending = list(todo)
        while pending:
            if wait:
                wait_for_room(3600, log, recent)
            batch, pending = pending[:workers * 2], pending[workers * 2:]
            for jid, r in ex.map(worker, batch):
                cache[jid] = r
                f.write(json.dumps({"id": jid, "result": clean(r)}) + "\n")
                f.flush()
                recent.append((time.time(), r.get("seconds", 0.0)))
            log(f"{len(cache)} done ({time.time() - t0:.0f} s)")


# ───────────────────────────────────────────────────────── jobs ──
def job_for(size: str, design: str, src: dict, kind: str) -> dict:
    """src: {"point": {...}} or {"preset": name}; kind: light | probe | low<n>."""
    base = dict(model=MODEL_KEY[size], stack=mh.STACK, **DESIGNS[size][design], **src)
    base.setdefault("preset", "agent")                    # SLOs and the adaptive policy's wait estimate: `agent`'s
    if kind == "light":
        return dict(base, rate=LIGHT_RATE, n=LIGHT_N, stage=1)
    if kind == "probe":
        return dict(base, rate=mh.PROBE_RATE, n=PROBE_N, stage=4)
    return dict(base, rate=mh.PROBE_RATE, n=int(kind[3:]), stage=5)


def cal_job(size: str, t: float) -> dict:
    return job_for(size, "capacity", {"point": {"t": t, "wait_ms": CAL_WAIT_MS}}, "light")


def wait_for_share(cache: dict, size: str, t: float, share: float) -> float | None:
    r = cache.get(job_id(cal_job(size, t)))
    if r is None or "error" in r or not r.get("tool_wait_frac"):
        return None
    f0 = r["tool_wait_frac"]
    tau = CAL_WAIT_MS * (1 - f0) / f0                    # model time per step, in the wait's own unit
    return round(tau * share / (1 - share), 3)


def grid_sources(cache: dict, size: str, quick: bool) -> list[dict]:
    ts, ss = (T_GRID_8B, S_GRID_8B) if size == "8b" else (T_GRID, S_GRID)
    if quick:
        ts, ss = ts[:1], ss[:1]
    out = []
    for t in ts:
        for s in ss:
            w = wait_for_share(cache, size, t, s)
            if w is not None:
                out.append({"point": {"t": t, "wait_ms": w, "share": s}})
    return out


def point_jobs(size: str, src: dict, kinds=("light", "probe")) -> list[dict]:
    return [job_for(size, d, src, k) for d in DESIGNS[size] for k in kinds]


def low_jobs(cache: dict, size: str, src: dict) -> list[dict]:
    out = []
    for d in DESIGNS[size]:
        p = cache.get(job_id(job_for(size, d, src, "probe")))
        if p is not None and "error" not in p and (p["slo_attainment"] is None or p["slo_attainment"] < mh.SLO_TARGET):
            out += [job_for(size, d, src, f"low{n}") for n in mh.LOW_PROBES]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default="70b,8b", help="comma list of 70b, 8b")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    path = HERE / ("speed_vs_capacity_quick_cache.jsonl" if a.quick else CACHE.name)
    logf = open(HERE / ("speed_vs_capacity_quick.log" if a.quick else LOG.name), "a")

    def log(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    cache = load_cache(path)
    if a.report:
        import speed_vs_capacity_report as rep
        rep.build(cache)
        return
    for size in a.only.split(","):
        ts = T_GRID_8B if size == "8b" else T_GRID
        if a.quick:
            ts = ts[:1]
        run_jobs([cal_job(size, t) for t in ts], cache, path, a.workers, a.wait, log)
        srcs = grid_sources(cache, size, a.quick) + [{"preset": p} for p in ([] if a.quick else PRESETS)]
        run_jobs([j for s in srcs for j in point_jobs(size, s)], cache, path, a.workers, a.wait, log)
        run_jobs([j for s in srcs for j in low_jobs(cache, size, s)], cache, path, a.workers, a.wait, log)


if __name__ == "__main__":
    main()
