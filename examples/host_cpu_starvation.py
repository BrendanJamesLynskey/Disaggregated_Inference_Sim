"""Host-CPU starvation in agent serving (brief INV-37, RQ-28).

    python examples/host_cpu_starvation.py --plan                  # the runs and what is cached
    python examples/host_cpu_starvation.py --wait                  # the runs -> host_cpu_starvation_cache.jsonl
    python examples/host_cpu_starvation.py --report                # examples/host_cpu_starvation.json from the cache, no simulation

Run it only while the machine has room (load under 6, more than 12 GB available; ``--wait`` polls) and under
``systemd-run --user --scope -p MemoryMax=6G nice -n 15``; at most 2 workers.

Method. Rung R4. Every run is INV-25's run at the capacity count of its cell (the largest burst of sessions that met the latency target
without a host model; ``reference_bottlenecks_brackets.jsonl``; same seed, workload, software stack and reference system), repeated with
``SimConfig.host_cpu`` on: the host cores of the node (8, 16, 32 or 64 per 8 accelerators, the simulated slice getting its share) queue
the per-call work (tokenise, hash the prompt), the per-step work (scheduler, detokenise, grammar masks) and, in the tools variants, the
tool calls. Reported per run: the share of calls meeting the target (INV-25 capacity needs 0.90), the change in task time against the
cell's INV-25 run, the host cores busy, the stall of the device and the host seconds on the critical path of a task. The capacity of a
cell with the host model is not re-searched (one run per cell, core count and variant); a run that misses the target at INV-25's
capacity says capacity is lower, not by how much.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import capacity_bisect as cb  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import reference_bottlenecks as rb  # noqa: E402
from agentic import _spans, clean, job_id, load_cache, steady_window  # noqa: E402
from disagg_sim.agent_metrics import critical_path  # noqa: E402
from disagg_sim.hostcpu import HostCpu  # noqa: E402

CACHE = HERE / "host_cpu_starvation_cache.jsonl"
OUT = HERE / "host_cpu_starvation.json"
PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv37.log")
CORES = (8, 16, 32, 64)                      # host cores per 8 accelerators
# Unit costs, each with its source or ASSUMPTION in the Lab's INV-37 write-up (results/investigation/inv37_host_cpu.md).
BASE = asdict(HostCpu())
VARIANTS = {
    "main": dict(),                                            # masks on structured steps, work overlapped with the device step, tools off the host
    "sync": dict(overlap=False),                               # no overlap: a step waits for its host work (vLLM V0 style)
    "tools": dict(tool_cpu_share=0.5),                         # a tool call is CPU-bound for half its wait, on a core of the same host (ASSUMPTION)
    "allmask": dict(mask="all"),                               # every emitted token constrained (structured output on all of them)
    "stress": dict(mask="all", overlap=False, tokenise_s_per_token=4e-6, detok_s_per_token=40e-6, mask_s_per_token=160e-6, step_base_s=800e-6),
    "x4": dict(tokenise_s_per_token=4e-6, detok_s_per_token=40e-6, mask_s_per_token=160e-6, step_base_s=800e-6),   # every per-unit cost x4
}
PLAN = {"main": (4,) + CORES, "allmask": (4, 8, 16), "tools": CORES, "sync": (8,), "x4": (4, 8), "stress": (8, 16)}
LAST: dict = {}


def say(msg: str) -> None:
    with open(PROGRESS, "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


_orig_bc = mh.build_cfg


def _bc(job: dict):
    cfg, info = _orig_bc(job)
    if job.get("host"):
        cfg = replace(cfg, host_cpu=HostCpu(**job["host"]))
    return cfg, info


mh.build_cfg = _bc
_orig_sim = mh.simulate


def _capturing_simulate(cfg, reqs):
    LAST["res"] = _orig_sim(cfg, reqs)
    return LAST["res"]


mh.simulate = _capturing_simulate


def host_job(cell_job: dict, variant: str, cores: int) -> dict:
    return dict(cell_job, host=dict(BASE, cores_per_node=float(cores), **VARIANTS[variant]), hv=f"{variant}|{cores}")


def measure(job: dict) -> dict:
    r = rb.measure(job)
    res = LAST.pop("res", None)
    if res is None or "error" in r:
        return r
    st, hc = res.host, job["host"]
    n_inst = len(res.instances)
    inst_s = res.horizon * n_inst
    by_rid = {q.rid: q for q in res.requests}
    groups: dict = {}
    for q in res.requests:
        if q.task is not None:
            groups.setdefault(q.task, []).append(q)
    cpu, lat, n = 0.0, 0.0, 0
    for tid, reqs in groups.items():
        if any(q.finish is None for q in reqs):
            continue
        last = max((q for q in reqs if q.agent == 0), key=lambda q: q.step)
        path = critical_path(last, by_rid)
        cpu += sum(q.cpu_s for q, _ in path)
        n += 1
    busy_total = sum(st.busy.values())
    lo, hi = steady_window(list(_spans(res)))
    if hi - lo < 20.0:
        lo, hi = 0.0, res.horizon
    secs = sorted(v for t, v in st.per_second.items() if lo <= t < hi)
    win_busy = sum(secs)
    accels = sum(i.cost.n_devices for i in res.instances)
    steady = dict(window_s=hi - lo, cores_busy_mean=win_busy / (hi - lo), cores_busy_p99=secs[min(len(secs) - 1, int(0.99 * len(secs)))] if secs else 0.0,
                  cores_busy_max=secs[-1] if secs else 0.0, per_node_mean=win_busy / (hi - lo) * 8 / accels,
                  per_node_p99=(secs[min(len(secs) - 1, int(0.99 * len(secs)))] if secs else 0.0) * 8 / accels)
    r["inv37"] = dict(
        steady=steady, cores=st.cores, accels_simulated=sum(i.cost.n_devices for i in res.instances), horizon_s=res.horizon,
        busy_core_s=dict(st.busy), cores_busy_mean=busy_total / res.horizon, core_utilisation=busy_total / (res.horizon * st.cores),
        step_stall_share_of_device_time=st.step_stall_s / inst_s, step_stall_s=st.step_stall_s, steps=st.steps, steps_stalled=st.steps_stalled,
        call_delay_mean_s=st.call_delay_s / st.calls if st.calls else 0.0, calls=st.calls,
        tool_delay_mean_s=st.tool_delay_s / st.tools if st.tools else 0.0, tools=st.tools,
        task_host_s_critical_path=cpu / n if n else None, tasks=n)
    return r


def worker(job: dict) -> tuple[str, dict]:
    return job_id(job), measure(job)


def cells() -> list[dict]:
    """Every INV-25 cell with a capacity count: (key, job at that count)."""
    cache = rb.make_cache()
    out = []
    for key, b in sorted(rb.load_brackets().items()):
        if b["lo"] is None:
            continue
        base = rb.base_job(cache, b["size"], b["system"], b["workload"], b["kv"])
        if base is None:
            continue
        out.append(dict(key=key, size=b["size"], system=b["system"], workload=b["workload"], n=b["lo"], job=cb.probe_job(base, b["lo"]),
                        base_id=job_id(cb.probe_job(base, b["lo"]))))
    return out


def todo(done: dict, only: set | None, variants: list[str]) -> list[tuple]:
    t = []
    for c in cells():
        if only and c["size"] not in only:
            continue
        for v in variants:
            for k in PLAN[v]:
                job = host_job(c["job"], v, k)
                if job_id(job) not in done:
                    t.append((c["key"], v, k, job))
    return t


def run_one(arg: tuple) -> tuple:
    key, v, k, job, wait = arg
    if wait:
        from agentic import wait_for_room
        wait_for_room(6 * 3600, lambda m: say(f"wait: {m}"))
    jid, r = worker(job)
    rb._append(CACHE, {"id": jid, "result": clean(r)})
    return key, v, k, r


def keeps(r: dict, ref: dict) -> bool:
    """The Lab's rule (scripts/inv37_host_cpu.py): at most 1 point fewer calls meeting the target and 2% longer tasks than the cell's 64-core main run, and the device waiting for the host at most 1% of its time."""
    return (ref["slo_attainment"] - r["slo_attainment"] <= 0.01 + 1e-12
            and r["inv25"]["task_s"]["latency"] / ref["inv25"]["task_s"]["latency"] - 1 <= 0.02 and r["inv37"]["step_stall_share_of_device_time"] <= 0.01)


EXTEND = {"sync": (16,), "x4": (16, 32, 64), "stress": (32, 64), "tools": (128, 256)}   # counts tried, in order, while a cell still loses capacity


def extend_cell(arg: tuple) -> list:
    """Per cell: for each variant, run the next larger core count while the cell does not keep capacity at the largest count run so far."""
    cell, wait = arg
    out = []
    cache = load_cache(CACHE)
    ref = cache[job_id(host_job(cell["job"], "main", 64))]
    for v, counts in EXTEND.items():
        have = [k for k in sorted(set(PLAN[v]) | set(counts)) if job_id(host_job(cell["job"], v, k)) in cache]
        if not have or keeps(cache[job_id(host_job(cell["job"], v, max(have)))], ref):
            continue
        for k in counts:
            if k <= max(have):
                continue
            job = host_job(cell["job"], v, k)
            if wait:
                from agentic import wait_for_room
                wait_for_room(6 * 3600, lambda m: say(f"wait: {m}"))
            jid, r = worker(job)
            rb._append(CACHE, {"id": jid, "result": clean(r)})
            cache[jid] = clean(r)
            out.append((cell["key"], v, k, r.get("slo_attainment")))
            say(f"extend {cell['key']} {v} {k}: slo {r.get('slo_attainment')}")
            if keeps(cache[jid], ref):
                break
    return out


def report() -> None:
    cache = rb.make_cache()
    mine = load_cache(CACHE)
    rows = []
    for c in cells():
        base = cache.get(c["base_id"])
        entry = dict(key=c["key"], size=c["size"], system=c["system"], workload=c["workload"], sessions=c["n"], base=rb.slim(base), runs={})
        for v in VARIANTS:
            for k in sorted(set(PLAN[v]) | set(EXTEND.get(v, ()))):
                rec = mine.get(job_id(host_job(c["job"], v, k)))
                if rec is not None:
                    entry["runs"][f"{v}|{k}"] = rb.slim(rec) | {"inv37": rec.get("inv37")}
        rows.append(entry)
    meta = dict(rung="R4 (system-level simulation; nothing measured on hardware)", base_host=BASE, variants=VARIANTS, plan={k: list(v) for k, v in PLAN.items()}, extend={k: list(v) for k, v in EXTEND.items()},
                cores_unit="host cores per 8 accelerators", slo_target=mh.SLO_TARGET, runs=len(mine))
    OUT.write_text(json.dumps({"meta": meta, "cells": rows}, indent=1, default=str))
    print(f"{len(rows)} cells, {len(mine)} runs -> {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--extend", action="store_true", help="after the plan: larger core counts for the cells that still lose capacity (sync, x4, stress, tools)")
    a = ap.parse_args()
    if a.report:
        report()
        return
    if a.extend:
        with ProcessPoolExecutor(max_workers=min(a.workers, 2)) as ex:
            n = sum(len(x) for x in ex.map(extend_cell, [(c, a.wait) for c in cells() if not a.only or c["size"] in a.only.split(",")]))
        say(f"extend: {n} runs")
        return
    done = load_cache(CACHE)
    t = todo(done, set(a.only.split(",")) - {""}, a.variants.split(","))
    if a.limit:
        t = t[:a.limit]
    say(f"plan: {len(t)} runs to do, {len(done)} cached [0 of {len(t)}]")
    if a.plan:
        for x in t:
            print(x[:3])
        return
    n = 0
    with ProcessPoolExecutor(max_workers=min(a.workers, 2)) as ex:
        for key, v, k, r in ex.map(run_one, [(*x, a.wait) for x in t]):
            n += 1
            say(f"{key} {v} {k}: slo {r.get('slo_attainment')} {r.get('seconds', 0):.0f} s [{n} of {len(t)}]")


if __name__ == "__main__":
    main()
