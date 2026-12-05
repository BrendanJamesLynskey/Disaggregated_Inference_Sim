"""Who schedules (brief INV-12): the cost of a host decision on every engine step against an on-chip scheduler, for a
token-in, token-out system running agent workloads.

    python examples/sched_placement.py --quick            # a few points, to test the script (not recorded)
    python examples/sched_placement.py --out DIR          # the sweep -> DIR/sched_placement.json (cache: sched_placement_cache.jsonl)

Run it only while the machine has room (load under 6 and more than 12 GB free) and under
``systemd-run --user --scope -p MemoryMax=8G nice``.

Method. Rung R4 (the system-level simulator; nothing measured on a chip or a GPU). Every point is INV-08's run
(``memory_hierarchy.build_cfg``: two colocated instances; INV-06's best software stack: prefix caching, adaptive tool-wait KV,
chunked prefill, FP8 KV) with ``SimConfig.sched`` set: ``off`` (the earlier behaviour), ``onchip`` (200 device cycles at 1 GHz
per decision: ASSUMPTION, range 50 to 2,000), ``host`` and ``overlapped`` (host decision time = host-link round trip + host
scheduler base + 1 us per sequence in the batch + 0.2 us per session held: ASSUMPTIONS, the form is linear and simple). Round trips
2, 10 and 50 us; host scheduler base 20 us, 200 us and 2 ms. A prefix-cache hit check at each admission and the KV-policy choice at
each tool wait add one further round trip plus 1/10 of the host base to the next step's decision (``sched_host_event_s``).
Chips (INV-08): H100 (1 or 4 per instance), the four-HBM-stack chip (no SRAM) and the 1 GiB-SRAM chip (SRAM only, KV kept in SRAM
over tool waits), for Llama-3-8B and 70B, the ``agent`` and ``agent-measured`` workloads, at 0.1 and 1.0 sessions/s. One seed (SEED).
Cost per successful task is held device-seconds (steps plus the time a step waited for its decision) at the chip's price per hour,
over successful tasks; the simulator's own busy-cost does not charge the wait.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agentic  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
from agentic import SEED, clean, job_id, load_cache  # noqa: E402
from disagg_sim.agent_metrics import summarise_tasks, task_table  # noqa: E402
from disagg_sim.metrics import sched_report  # noqa: E402
from disagg_sim.sim import simulate  # noqa: E402
from disagg_sim.workload import AGENT_WORKLOADS  # noqa: E402

CHIPS = {"h100": dict(placement="h100", sram_gib=0.0, kv="native"),
         "hbm-4": dict(placement="hbm-4", sram_gib=0.0, kv="native"),
         "sram-1gib": dict(placement="sram-only", sram_gib=1.0, kv="native")}
MODELS = ["llama3-8b", "llama3-70b"]
PRESETS = ["agent", "agent-measured"]
RATES = [0.1, 1.0]
RTTS = [2e-6, 10e-6, 50e-6]
BASES = [20e-6, 200e-6, 2e-3]
PER_SEQ, PER_SESSION, EVENT_FRAC = 1e-6, 0.2e-6, 0.1
ONCHIP_CYCLES, CLOCK = 200, 1.0e9
N_SESS = {"agent": 16, "agent-measured": 24, "agent-public": 16, "agent-timed-public-interactive": 24,
          "agent-timed-public-unattended": 16, "agent-measured-subagent": 16}
STEP_BREAKEVEN_FRAC = 0.05


def sched_variants(quick: bool) -> list[dict]:
    out = [dict(sched="none"), dict(sched="onchip")]
    for mode in ("host", "overlapped"):
        for rtt in ([10e-6] if quick else RTTS):
            for base in ([200e-6] if quick else BASES):
                out.append(dict(sched=mode, rtt=rtt, base=base))
    return out


def build_jobs(quick: bool) -> list[dict]:
    jobs = []
    for chip in (["hbm-4"] if quick else CHIPS):
        for m in (["llama3-8b"] if quick else MODELS):
            for p in (["agent-measured"] if quick else PRESETS):
                for rate in ([0.1] if quick else RATES):
                    for v in sched_variants(quick):
                        jobs.append(dict(chip=chip, model=m, preset=p, rate=rate, n=6 if quick else N_SESS[p], **v))
    return jobs


def sched_cfg(cfg, v: dict):
    if v["sched"] == "none":
        return cfg
    if v["sched"] == "onchip":
        return replace(cfg, sched="onchip", sched_onchip_cycles=ONCHIP_CYCLES, sched_clock_hz=CLOCK)
    return replace(cfg, sched=v["sched"], sched_rtt_s=v["rtt"], sched_host_base_s=v["base"], sched_host_per_seq_s=PER_SEQ,
                   sched_host_per_session_s=PER_SESSION, sched_host_event_s=EVENT_FRAC * v["base"])


def measure(job: dict) -> dict:
    t0 = time.perf_counter()
    key = {k: job[k] for k in ("chip", "model", "preset", "rate", "sched", "rtt", "base") if k in job}
    mj = dict(model=job["model"], preset=job["preset"], rate=job["rate"], stack=mh.STACK, **CHIPS[job["chip"]])
    try:
        cfg, info = mh.build_cfg(mj)
    except ValueError as e:
        return {**key, "job": job, "error": str(e)}
    cfg = sched_cfg(cfg, job)
    w = AGENT_WORKLOADS[job["preset"]]
    reqs = w.generate(job["rate"], job["n"], seed=SEED)
    try:
        res = simulate(cfg, reqs)
    except ValueError as e:
        return {**key, "job": job, **info, "error": str(e)}
    sr = sched_report(res)
    price = mh.usd_per_hour(CHIPS[job["chip"]]["placement"], CHIPS[job["chip"]]["sram_gib"])
    tasks = summarise_tasks(res, usd_per_device_hour=price, seed=SEED)
    rows = task_table(res, seed=SEED)
    ok = [x for x in rows if not x["failed"]]
    held_dev_s = sum((i.busy + i.sched_exposed) * i.cost.n_devices for i in res.instances)
    steps = sum(i.steps for i in res.instances)
    busy = sum(i.busy for i in res.instances)
    tp = sorted(1.0 / r.tpot for r in reqs if r.finish is not None and r.tpot)
    return {**key, "job": job, **info, "n_ok": len(ok), "success_rate": tasks["success_rate"], "horizon_s": res.horizon,
            "latency_p50": tasks["latency_s"]["p50"], "latency_p95": tasks["latency_s"]["p95"],
            "j_per_success": tasks["j_per_successful_task"], "tok_s_user_p50": tp[len(tp) // 2] if tp else None,
            "usd_held": held_dev_s * price / 3600 / len(ok) if ok else math.nan,
            "usd_busy": tasks["usd_per_successful_task"], "steps": steps, "mean_step_s": busy / steps if steps else math.nan,
            "mean_batch": sum(i.batch_sum for i in res.instances) / steps if steps else math.nan,
            "sched": {**sr}, "price_per_hour": price, "seconds": time.perf_counter() - t0}


def decode_steps() -> dict:
    """Pure-decode step time (microseconds) from the cost model at batch 1, 8 and 32 with an 8,192-token context per sequence,
    for each chip and model: the step times the break-even below is read against (the sweep's mean step also holds long prefill
    steps)."""
    from disagg_sim.sim import Simulation
    out = {}
    for chip, cj in CHIPS.items():
        for m in MODELS:
            cfg, info = mh.build_cfg(dict(model=m, preset="agent", rate=0.1, stack=mh.STACK, **cj))
            cost = Simulation(cfg, []).instances[0].cost
            out[f"{chip}|{m}"] = {"chips_per_instance": info["chips_per_instance"],
                                  "decode_step_us": {str(b): cost.decode_sum(b * 8192, b).time * 1e6 for b in (1, 8, 32)}}
    return out


def worker(job: dict):
    return job_id(job), measure(job)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    jobs = build_jobs(a.quick)
    cache_path = a.out / ("sched_placement_cache_quick.jsonl" if a.quick else "sched_placement_cache.jsonl")
    cache = load_cache(cache_path)
    todo = [j for j in jobs if job_id(j) not in cache]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} cached", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex, cache_path.open("a") as f:
        for i, (jid, r) in enumerate(ex.map(worker, todo), 1):
            cache[jid] = r
            f.write(json.dumps({"id": jid, "result": clean(r)}) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"{i}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    out = {"meta": {"decode_steps_ctx8192": decode_steps(), "date": str(date.today()), "rung": "R4", "jobs": len(jobs), "quick": a.quick,
                    "assumptions": dict(rtts_s=RTTS, host_base_s=BASES, per_seq_s=PER_SEQ, per_session_s=PER_SESSION,
                                        event_frac=EVENT_FRAC, onchip_cycles=ONCHIP_CYCLES, clock_hz=CLOCK)},
           "results": [clean(cache[job_id(j)]) for j in jobs if job_id(j) in cache]}
    (a.out / ("sched_placement_quick.json" if a.quick else "sched_placement.json")).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
