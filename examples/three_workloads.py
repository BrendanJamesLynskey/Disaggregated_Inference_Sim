"""Three workloads (brief INV-13): the decisive cells of INV-06, INV-08, INV-09 and INV-12 re-run on the ``agent-public`` preset
(INV-11's fit of 4,497 public trajectories, tool waits borrowed from INV-09's fitted durations), then read next to the same cells
of the two earlier workloads (``agent``, ``agent-measured``), which are NOT re-run: they are read from the earlier sweeps' own
files (screening.json, memory_hierarchy_cache.jsonl, tool_screen_cache.jsonl, sched_placement_cache.jsonl).

    python examples/three_workloads.py --quick            # a handful of runs, to test the script (not recorded)
    python examples/three_workloads.py                    # the runs -> examples/three_workloads_cache.jsonl
    python examples/three_workloads.py --report DIR       # DIR/inv13_three_workloads.json from the caches (no simulation)

Run it only while the machine has room (load under 6 and more than 12 GB available; ``wait_for_room`` polls, bounded) and under
``systemd-run --user --scope -p MemoryMax=8G nice``.

Method. Rung R4 (the system-level simulator; nothing measured on hardware). Every run is the earlier brief's own ``measure`` on
its own job dict with ``preset`` set to ``agent-public``: INV-06's reference cells (2 models x 3 systems at 0.1 sessions/s,
the levers named in ``S6_LEVERS``, plus tool waits x0.25 and x4 on four of them); INV-08's stage 1 (every configuration), the
capacity probes (stage 4) and the low-concurrency probes (stage 5) of the cheapest-placement screen; INV-09's tool levers on the
best stack (2 models x 2 systems, seeds 1 and 2, plus tool durations x0.25 and x4); INV-12's host-scheduling cells at a 10 us
round trip and a 200 us host base. Seeds as the earlier sweeps (seed 1; INV-09 also seed 2).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agentic  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import sched_placement as sp  # noqa: E402
import screening as sc  # noqa: E402
import tool_screen as ts  # noqa: E402
from agentic import clean, job_id, load_cache, wait_for_room  # noqa: E402

PUB = "agent-public"
CACHE = HERE / "three_workloads_cache.jsonl"
LOG = HERE / "three_workloads.log"
S6_LEVERS = ["base", "prefix", "keep", "swap", "adaptive", "chunked", "spec", "kv-fp8", "idle-gate", "prefix+keep", "prefix+swap",
             "prefix+adaptive", "prefix+adaptive+chunked", "prefix+adaptive+chunked+kv-fp8", "all", "prefix+adaptive+idle-gate",
             "all+idle-gate"]
S6_WAIT_LEVERS = ["base", "prefix", "adaptive", "all"]
S9_LEVERS = ["serial", "parallel", "parallel-calls", "early-dispatch", "jump-forward", "result-cap", "system-levers",
             "system-levers+cap", "all-tool-levers"]
S9_WAIT_LEVERS = ["serial", "parallel", "parallel-calls", "all-tool-levers"]
S12_CHIPS = ["h100", "hbm-4", "sram-1gib"]


def s6_jobs(quick: bool) -> list[dict]:
    jobs = []
    for model in (["llama3-8b"] if quick else list(agentic.MODELS)):
        for system in (["h100"] if quick else agentic.SYSTEMS):
            for lever in (["base", "prefix"] if quick else S6_LEVERS):
                jobs.append(sc.jobs_for(model, system, PUB, lever, {}, "ref", 6 if quick else None))
            if not quick:
                for ws in (0.25, 4.0):
                    for lever in S6_WAIT_LEVERS:
                        jobs.append(sc.jobs_for(model, system, PUB, lever, {"wait_scale": ws}, "axis:tool_wait"))
    return jobs


def s9_jobs(quick: bool) -> list[dict]:
    jobs = []
    for m in (["llama3-8b"] if quick else list(agentic.MODELS)):
        for s in (["h100"] if quick else ts.SYSTEMS):
            for seed in (ts.SEEDS[:1] if quick else ts.SEEDS):
                for stack in (["all"] if quick else ["all", "base"]):
                    for lever in (["serial", "parallel"] if quick else (S9_LEVERS if stack == "all" else ["serial", "parallel"])):
                        jobs.append(dict(model=m, system=s, preset=PUB, stack=stack, lever=lever, seed=seed, n=6 if quick else 16))
            if not quick:
                for ws in (0.25, 4.0):
                    for lever in S9_WAIT_LEVERS:
                        jobs.append(dict(model=m, system=s, preset=PUB, stack="all", lever=lever, seed=1, n=16, wait_scale=ws))
    return jobs


def s12_jobs(quick: bool) -> list[dict]:
    jobs = []
    for chip in (["hbm-4"] if quick else S12_CHIPS):
        for m in (["llama3-8b"] if quick else sp.MODELS):
            for rate in ([0.1] if quick else sp.RATES):
                for v in (dict(sched="none"), dict(sched="onchip"), dict(sched="host", rtt=10e-6, base=200e-6),
                          dict(sched="overlapped", rtt=10e-6, base=200e-6)):
                    jobs.append(dict(chip=chip, model=m, preset=PUB, rate=rate, n=6 if quick else sp.N_SESS[PUB], **v))
    return jobs


def run(task):
    """task = (kind, job); a top-level function so the pool can pickle it."""
    kind, job = task
    f = {"s6": agentic.measure, "s8": mh.measure, "s9": ts.measure, "s12": sp.measure}[kind]
    return f(job)


def tid(kind: str, job: dict) -> str:
    return kind + ":" + job_id(job)


def run_all(tasks: list[tuple], cache: dict, path: Path, workers: int, wait: bool, log) -> None:
    todo = [t for t in tasks if tid(*t) not in cache]
    log(f"{len(tasks)} runs, {len(tasks) - len(todo)} cached, {len(todo)} to run")
    recent, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex, path.open("a") as f:
        pending = list(todo)
        while pending:
            if wait:
                wait_for_room(3600, log, recent)
            batch, pending = pending[:workers * 2], pending[workers * 2:]
            for t, r in zip(batch, ex.map(run, batch)):
                cache[tid(*t)] = r
                f.write(json.dumps({"id": tid(*t), "result": clean(r)}) + "\n")
                f.flush()
                recent.append((time.time(), r.get("seconds", 0.0)))
            log(f"{len(cache)} done ({time.time() - t0:.0f} s)")


def s8_stage_jobs(cache: dict, quick: bool):
    """INV-08 stages for the public preset: 1 (every configuration), then 4 and 5 (probes) from stage-1 results."""
    mh.PRESETS = [PUB]
    if quick:                                    # stage1_jobs' quick grid is hard-wired to the `agent` preset
        return [dict(j, preset=PUB) for j in mh.stage1_jobs(True)]
    return [j for j in mh.stage1_jobs(False) if j["preset"] == PUB]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default="", help="comma list of s6,s8,s9,s12")
    ap.add_argument("--report", default="", help="write the raw tables of the three workloads to this directory; no simulation")
    a = ap.parse_args()
    if a.report:
        report(Path(a.report))
        return
    path = HERE / ("three_workloads_quick_cache.jsonl" if a.quick else CACHE.name)
    logf = open(HERE / ("three_workloads_quick.log" if a.quick else LOG.name), "a")

    def log(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    raw = load_cache(path)
    cache = {k: v for k, v in raw.items()}
    only = set(a.only.split(",")) if a.only else {"s6", "s9", "s12", "s8"}
    if "s6" in only:
        run_all([("s6", j) for j in s6_jobs(a.quick)], cache, path, a.workers, a.wait, log)
    if "s9" in only:
        run_all([("s9", j) for j in s9_jobs(a.quick)], cache, path, a.workers, a.wait, log)
    if "s12" in only:
        run_all([("s12", j) for j in s12_jobs(a.quick)], cache, path, a.workers, a.wait, log)
    if "s8" in only:
        j1 = s8_stage_jobs(cache, a.quick)
        run_all([("s8", j) for j in j1], cache, path, a.workers, a.wait, log)
        view = {job_id(j): cache[tid("s8", j)] for j in j1 if tid("s8", j) in cache}
        p4 = mh.probe_jobs(view, j1, 4, quick=a.quick)
        run_all([("s8", j) for j in p4], cache, path, a.workers, a.wait, log)
        view.update({job_id(j): cache[tid("s8", j)] for j in p4 if tid("s8", j) in cache})
        run_all([("s8", j) for j in mh.low_probe_jobs(view, j1, p4)], cache, path, a.workers, a.wait, log)



# ───────────────────────────────────────────── the report: three workloads side by side ──
WORKLOADS = ["agent", "agent-measured", PUB]
EPS = 0.005                                    # a gain inside +-0.5% is not called better or worse (as INV-06)
S6_SINGLE = ["prefix", "keep", "swap", "adaptive", "spec", "kv-fp8", "idle-gate", "all"]
METRIC3 = ("latency_p50", "energy_per_task", "cost_per_success")
MARG = [m for m in sc.MARGINALS if m[0] in ("adaptive", "keep", "swap", "chunked", "kv-fp8", "idle-gate")
        or m[0].startswith("spec")][:8]
MARG = [m for m in MARG if m[2] in ("prefix+adaptive", "prefix+keep", "prefix+swap", "prefix+adaptive+chunked",
                                    "prefix+adaptive+chunked+kv-fp8", "all", "prefix+adaptive+idle-gate", "all+idle-gate")]
EARLIER_SCREEN = HERE / "screening.json"


def sign(x, eps=EPS):
    return None if x is None else (1 if x > eps else -1 if x < -eps else 0)


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def gmg(xs):
    """Geometric mean of per-cell gains of lower-is-better metrics (INV-31; the statistic of the screen since INV-30), restated as a gain; None when empty."""
    xs = [x for x in xs if x is not None]
    return sc._gmean_gain(xs) if xs else None


def s6_runs(cache: dict) -> dict:
    """(model, system, preset, scenario, lever) -> compact run, from screening.json (two earlier workloads) and this cache."""
    runs = {tuple(k.split("|")): v for k, v in json.loads(EARLIER_SCREEN.read_text())["runs"].items()}
    for k, r in cache.items():
        if k.startswith("s6:") and "error" not in r:
            j = r["job"]
            runs[(j["model"], j["system"], j["preset"], sc.scenario_of(j), sc.lever_of(j))] = sc.compact(r)
    return runs


def s6_table(runs: dict) -> dict:
    out = {}
    cells = lambda w: [(m, s, w) for m in agentic.MODELS for s in agentic.SYSTEMS]  # noqa: E731
    for w in WORKLOADS:
        per = {}
        for lever in S6_SINGLE + [x[2] for x in MARG] + ["prefix+adaptive+chunked"]:
            row = {}
            for name in METRIC3:
                gs = [sc.cell_gains(runs, *c, "ref", lever, name) for c in cells(w)]
                gs = [g for g in gs if g is not None]
                row[name] = {"median": med(gs), "geomean": gmg(gs), "min": min(gs) if gs else None, "max": max(gs) if gs else None, "cells": len(gs),
                             "per_cell": {"|".join(c[:2]): sc.cell_gains(runs, *c, "ref", lever, name) for c in cells(w)}}
            per[lever] = row
        marg = {}
        for new, onto, stack in MARG:
            row = {}
            for name in METRIC3:
                xs = []
                for c in cells(w):
                    a, b = sc.cell_gains(runs, *c, "ref", stack, name), sc.cell_gains(runs, *c, "ref", onto, name)
                    if a is not None and b is not None and b != 1:
                        xs.append(1 - (1 - a) / (1 - b))
                row[name] = {"median": med(xs), "geomean": gmg(xs), "min": min(xs) if xs else None, "max": max(xs) if xs else None, "cells": len(xs)}
            marg[f"{new} | {onto}"] = row
        wait = {}
        for ws in (0.25, 4.0):
            for lever in S6_WAIT_LEVERS:
                if lever == "base":
                    continue
                for name in ("cost_per_success",):
                    gs = [sc.cell_gains(runs, *c, f"tool_wait={ws}", lever, name) for c in cells(w)]
                    gs = [g for g in gs if g is not None]
                    wait[f"x{ws:g}|{lever}|{name}"] = {"median": med(gs), "geomean": gmg(gs), "cells": len(gs)}
        per_sys, per_sys_gm = {}, {}
        for lever in ("idle-gate",):
            for s in agentic.SYSTEMS:
                gs = [sc.cell_gains(runs, m, s, w, "ref", lever, "energy_per_task") for m in agentic.MODELS]
                per_sys[f"{lever}|{s}"] = med(gs)
                per_sys_gm[f"{lever}|{s}"] = gmg(gs)
        out[w] = {"levers": per, "marginals": marg, "tool_wait_sensitivity": wait, "idle_gate_energy_by_system": per_sys,
                  "idle_gate_energy_by_system_geomean": per_sys_gm}
    return out


def s8_table(cache: dict) -> dict:
    import memory_hierarchy_report as rep
    recs = dict(load_cache(HERE / "memory_hierarchy_cache.jsonl"))
    recs.update({k: v for k, v in cache.items() if k.startswith("s8:")})
    s4 = rep.gather(recs, 4)
    for k, v in rep.gather(recs, 5).items():
        s4.setdefault(k, []).extend(v)
    out = {}
    for model in mh.MODELS:
        for w in WORKLOADS:
            row = {}
            for case, kw in rep.CASES:
                if case not in ("reference", "SRAM free", "DRAM cost x2", "generic chips priced as an H100 ($3.00/h)"):
                    continue
                allp = rep.best_per_placement(s4, model, w, **kw)
                if not allp:
                    continue
                wn = rep.winner(s4, model, w, **kw)
                gpus = {n: v[0] for n, v in allp.items() if n in mh.BASELINES}
                gen = {n: v[0] for n, v in allp.items() if n not in mh.BASELINES and not n.endswith("+spec")}
                srm = {n: v for n, v in gen.items() if n.startswith("sram")}
                row[case] = {"winner": wn[0], "winner_usd": wn[1][0], "best_gpu": min(gpus, key=gpus.get), "best_gpu_usd": min(gpus.values()),
                             "winner_over_best_gpu": wn[1][0] / min(gpus.values()),
                             "best_all_sram": min(srm, key=srm.get) if srm else None,
                             "best_sram_over_best_gpu": min(srm.values()) / min(gpus.values()) if srm else None,
                             "h100_usd": gpus.get("h100"), "b200_usd": gpus.get("b200"),
                             "per_placement": {n: v[0] for n, v in allp.items()}}
            out[f"{model}|{w}"] = row
    return out


def s9_table(cache: dict) -> dict:
    old = {}
    for line in (HERE / "tool_screen_cache.jsonl").read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            old[d["id"]] = d["result"]
    for k, r in cache.items():
        if k.startswith("s9:") and "error" not in r:
            old[ts.jid(r["job"])] = r
    out = {}
    for w in WORKLOADS:
        jobs = [j for j in ts.build_jobs(False) if j["preset"] == w]
        if w == PUB:
            jobs = [r["job"] for k, r in cache.items() if k.startswith("s9:")]
        data = ts.analyse(old, jobs)
        d = data["decomposition"]
        share = {k: v["tool_exec"] / v["latency"] for k, v in d.items() if v.get("latency")}
        lev = {}
        for key in ("all:parallel-calls", "all:system-levers", "all:system-levers+cap", "all:all-tool-levers", "all:early-dispatch",
                    "all:jump-forward", "all:result-cap"):
            m = data["levers"].get(key, {}).get("metrics", {})
            lev[key] = {k: {"median": m[k]["median"], "min": m[k]["min"], "max": m[k]["max"]} for k in m}
        out[w] = {"tool_exec_share": share, "decomposition": d, "levers": lev, "cells": len({(j["model"], j["system"]) for j in jobs})}
    return out


def s12_table(cache: dict) -> dict:
    old = {}
    for line in (HERE / "sched_placement_cache.jsonl").read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            old[d["id"]] = d["result"]
    for k, r in cache.items():
        if k.startswith("s12:") and "error" not in r:
            old[job_id(r["job"])] = r
    out = {}
    for w in WORKLOADS:
        rows = {}
        for v, name in ((dict(sched="none"), "none"), (dict(sched="onchip"), "onchip"),
                        (dict(sched="host", rtt=10e-6, base=200e-6), "host"), (dict(sched="overlapped", rtt=10e-6, base=200e-6), "overlapped")):
            xs = []
            for chip in S12_CHIPS:
                for m in sp.MODELS:
                    for rate in sp.RATES:
                        r = old.get(job_id(dict(chip=chip, model=m, preset=w, rate=rate, n=sp.N_SESS[w], **v)))
                        if r and "error" not in r:
                            xs.append(r)
            rows[name] = {"cells": len(xs), "exposed_frac_of_busy": [x["sched"]["exposed_frac_of_busy"] for x in xs],
                          "latency_p50": [x["latency_p50"] for x in xs], "usd_held": [x["usd_held"] for x in xs],
                          "mean_step_s": [x["mean_step_s"] for x in xs], "keys": [f'{x["chip"]}|{x["model"]}|{x["rate"]}' for x in xs]}
        base = rows["none"]
        s = {"cells": rows["host"]["cells"],
             "host_exposed_share_median": med(rows["host"]["exposed_frac_of_busy"]),
             "host_exposed_share_min": min(rows["host"]["exposed_frac_of_busy"], default=None),
             "host_exposed_share_max": max(rows["host"]["exposed_frac_of_busy"], default=None),
             "overlapped_exposed_share_max": max(rows["overlapped"]["exposed_frac_of_busy"], default=None),
             "onchip_exposed_share_max": max(rows["onchip"]["exposed_frac_of_busy"], default=None),
             "median_step_ms": med(rows["none"]["mean_step_s"]) * 1e3 if rows["none"]["mean_step_s"] else None}
        if base["cells"] == rows["host"]["cells"]:
            dl = [h / b - 1 for h, b in zip(rows["host"]["latency_p50"], base["latency_p50"]) if b]
            s["host_latency_p50_change_median"] = med(dl)
        out[w] = s
    return out


def pctf(x, d=0):
    return "n/a" if x is None else f"{x * 100:+.{d}f}%"


def report(outdir: Path) -> dict:
    cache = load_cache(CACHE)
    runs = s6_runs(cache)
    data = {"meta": {"rung": "R4 (system-level simulation; nothing measured on hardware)", "workloads": WORKLOADS,
                     "earlier_workloads_rerun": False, "public_runs": len(cache)},
            "inv06": s6_table(runs), "inv08": s8_table(cache), "inv09": s9_table(cache), "inv12": s12_table(cache)}
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "inv13_raw_tables.json").write_text(json.dumps(clean(data), indent=1, sort_keys=True) + "\n")
    return data


if __name__ == "__main__":
    main()
