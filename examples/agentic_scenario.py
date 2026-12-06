"""The agentic scenario AGS-1 (brief INV-28): cost per successful task and energy per successful task at the largest session count that meets
the scenario's latency and task rules, for the lab's design points on two TraceLab-timed workloads.

    python examples/agentic_scenario.py --plan            # the cells and what is cached
    python examples/agentic_scenario.py --wait            # the brackets -> agentic_scenario_cache.jsonl, agentic_scenario_brackets.jsonl
    python examples/agentic_scenario.py --report          # examples/agentic_scenario.json from the caches, no simulation

Run it only while the machine has room (load under 6, more than 12 GB available; ``--wait`` polls) and under
``systemd-run --user --scope -p MemoryMax=6G nice -n 15``; at most 2 workers.

Method. Rung R4 (the system-level simulator; nothing measured on hardware). Rules are in the lab's ``docs/agentic_scenario.md``.
Workloads: AGS-1I = ``agent-timed-public-interactive-first10`` (a human turn; 2 s to the first token of every call but the first call of a
session, which gets 10 s; 30 ms a token; 90% of calls), AGS-1U = ``agent-timed-public-unattended`` (a whole session; 2 s, 30 ms, 90% of calls; and the
median task time under load at most ``DEADLINE`` times the median at light load, an ASSUMPTION). The capacity is INV-19's bracketing probe
(``capacity_bisect.bisect_capacity``) with the scenario's ``meets`` (the run's attainment test and, for AGS-1U, the task deadline), a measured run
on each side, no utilisation-law factor; score ``memory_hierarchy.score(extrapolate=False)``. At the first failing count one resource is doubled
(INV-25's doubling test) to name the binding limit. Design points: INV-20's capacity-first and speed-first chips (job identity as INV-24, so its
cached runs answer), H100 and B200 (INV-25's parked-KV stack), INV-26's no-HBM chips, and the GB10 preset (8B only; one box, kept KV, an assumed
price of $4,000 over three years). Seed 1, Llama-3-70B and Llama-3-8B (BF16 weights unless named FP8).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import capacity_bisect as cb  # noqa: E402
import corrected_map as cm  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import probe_audit as pa  # noqa: E402
import reference_bottlenecks as rb  # noqa: E402  (installs the opt-in doubling counterfactual ``cf`` in build_cfg)
import speed_vs_capacity as sv  # noqa: E402
import usage_mix as um  # noqa: E402
from agentic import clean, job_id, load_cache  # noqa: E402
from disagg_sim.hardware import GB10  # noqa: E402

CACHE = HERE / "agentic_scenario_cache.jsonl"
BRACKETS = HERE / "agentic_scenario_brackets.jsonl"
OUT = HERE / "agentic_scenario.json"
PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv28.log")
SCEN = {"AGS-1I": um.INT + um.F10, "AGS-1U": um.UNA}
DEADLINE = 1.25            # ASSUMPTION: AGS-1U, median task time under load over the median at light load
GB10_USD_PER_H = 4000 / (3 * 8760)   # ASSUMPTION: a $4,000 box over three years of 8,760 hours (range $3,000 to $5,000)
mh.USD_PER_HOUR_FIXED.setdefault("gb10", GB10_USD_PER_H)

_orig_build = mh.build_cfg


def _build(job: dict):
    """Opt-in GB10 placement (absent from every earlier job): the H100 capacity rule picks the chips (one for 8B), the device is the GB10 preset."""
    if job.get("placement") == "gb10":
        cfg, info = _orig_build(dict(job, placement="h100"))
        return replace(cfg, device=GB10), info
    return _orig_build(job)


mh.build_cfg = _build

NOHBM8 = dict(sram_gib=0.0, kv="native")
DESIGNS = {   # design key -> job fields beyond model/stack/preset; capacity and speed take INV-20's job through probe_audit.base_of
    "capacity": None, "speed": None,
    "h100": dict(placement="h100", sram_gib=0.0, kv="park-host"), "b200": dict(placement="b200", sram_gib=0.0, kv="park-host"),
    "lp8": dict(placement="lp8", **NOHBM8), "lp8-tp8": dict(placement="lp8", tp_force=8, **NOHBM8),
    "lp8-tp8-fp8": dict(placement="lp8", tp_force=8, weights_fp8=True, weight_fmt="fp8", **NOHBM8),
    "gb10": dict(placement="gb10", sram_gib=0.0, kv="native"),
}
ORDER = {"70b": ["capacity", "speed", "h100", "b200", "lp8-tp8", "lp8-tp8-fp8"],
         "8b": ["capacity", "speed", "h100", "b200", "lp8", "lp8-tp8", "gb10"]}


def say(msg: str) -> None:
    with open(PROGRESS, "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


def make_cache() -> dict:
    cache = um.make_cache()
    cache.update(load_cache(CACHE))
    return cache


def key_of(scen: str, size: str, design: str) -> str:
    return f"{scen}|{size}|{design}"


def base_of(scen: str, size: str, design: str) -> dict:
    preset = SCEN[scen]
    if design in ("capacity", "speed"):
        return pa.base_of(um.cell_of(preset, size), design, {"preset": preset}, 1)
    return dict(model=sv.MODEL_KEY[size], stack=mh.STACK, **DESIGNS[design], preset=preset)


def light_of(scen: str, size: str, design: str) -> dict:
    rate, n = um.light_load(SCEN[scen])
    return dict(base_of(scen, size, design), rate=rate, n=n, stage=1)


def cells() -> list[tuple]:
    return [(s, z, d) for z in ("70b", "8b") for s in SCEN for d in ORDER[z]]


def slim(r: dict | None) -> dict | None:
    if r is None:
        return None
    keys = ("slo_attainment", "success_rate", "concurrent_sessions", "devices", "chips_per_instance", "latency_mean", "latency_p50", "latency_p95",
            "busy_frac", "kv_peak_frac", "tok_s_user_p50", "tok_s_device", "tool_wait_frac", "window", "n_ok", "n_tasks", "avg_power_w", "idle_w_total",
            "dev_s_all", "dyn_j_ok", "static_j_ok", "sessions", "error")
    return {k: r[k] for k in keys if k in r}


def run_cell(arg: tuple) -> dict:
    scen, size, design, wait = arg
    run = cm.Runner(make_cache(), wait, sim=um.measure_ext, path=CACHE)
    base = base_of(scen, size, design)
    t0 = time.time()
    light = run(light_of(scen, size, design))
    light_p50 = light.get("latency_p50")
    orig_meets = cb.meets

    def meets(rec: dict) -> bool:                       # the scenario's rules: attainment, a succeeding task, and (AGS-1U) the task deadline
        if not orig_meets(rec):
            return False
        if scen == "AGS-1U" and light_p50:
            return rec.get("latency_p50") is not None and rec["latency_p50"] <= DEADLINE * light_p50
        return True

    cb.meets = meets
    try:
        res = cb.bisect_capacity(run, base)
    finally:
        cb.meets = orig_meets
    rec = res["record"]
    hi_rec = run.cache.get(job_id(cb.probe_job(base, res["hi"]))) if res["hi"] else None
    cf = {}
    if res["hi"] is not None:
        for c in ("kvcap", "bw", "flops"):
            cf[c] = slim(run(dict(cb.probe_job(base, res["hi"]), cf=c)))
    out = {"key": key_of(scen, size, design), "scenario": scen, "size": size, "design": design, "status": res["status"], "lo": res["lo"], "hi": res["hi"],
           "runs": res["runs"], "simulated": run.n_sim, "seconds": round(time.time() - t0, 1), "light": slim(light), "light_p50_s": light_p50,
           "record": slim(rec), "record_hi": slim(hi_rec), "cf": cf}
    if rec is not None and "busy_frac" in rec:
        s = mh.score(rec, extrapolate=False)
        out["score"] = {k: s.get(k) for k in ("usd_total", "usd_capital", "usd_energy", "energy_j", "sessions_per_chip", "price_per_hour", "meets_slo")}
        out["task_stretch"] = rec["latency_p50"] / light_p50 if light_p50 else None
    cm._append(BRACKETS, clean(out))
    return out


def load_brackets() -> dict:
    return cm.load_brackets(BRACKETS)


def main_run(workers: int, wait: bool, plan: bool) -> None:
    done = load_brackets()
    allc = cells()
    todo = [c for c in allc if key_of(*c) not in done]
    say(f"plan: {len(allc)} cells, {len(allc) - len(todo)} done, {len(todo)} to run")
    if plan:
        for c in todo:
            print(c)
        return
    n = 0
    with ProcessPoolExecutor(max_workers=min(workers, 2)) as ex:
        futs = {ex.submit(run_cell, (*c, wait)): c for c in todo}
        for f, c in futs.items():
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                say(f"ERROR {c}: {e!r}")
                continue
            n += 1
            say(f"cell {r['key']}: {r['status']} lo {r['lo']} hi {r['hi']}, ${(r.get('score') or {}).get('usd_total') or 0:.4f} a task, {r['simulated']} runs, "
                f"{r['seconds']:.0f} s [{n} of {len(todo)}]")


def report() -> None:
    br = load_brackets()
    meta = {"rung": "R4 (system-level simulation; nothing measured on hardware)", "seed": 1, "stack": mh.STACK, "slo_target": mh.SLO_TARGET,
            "scenarios": SCEN, "deadline_factor": DEADLINE, "first_call_ttft_s": um.FIRST_TTFT, "gb10_usd_per_hour": GB10_USD_PER_H,
            "usd_kwh": mh.USD_PER_KWH, "pue": mh.PUE, "runs_in_cache": sum(1 for _ in open(CACHE)) if CACHE.exists() else 0}
    OUT.write_text(json.dumps({"meta": meta, "cells": [br[key_of(*c)] for c in cells() if key_of(*c) in br]}, indent=1, default=str))
    print(f"{len(br)} cells -> {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.report:
        report()
    else:
        main_run(a.workers, a.wait, a.plan)


if __name__ == "__main__":
    main()
