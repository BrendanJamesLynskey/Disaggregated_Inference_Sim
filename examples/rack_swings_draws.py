"""Per-instance session draws and the speed-first chip for the rack-swing study (brief INV-43, follow-up of INV-42, RQ-29).

    python examples/rack_swings_draws.py --plan        # the cells
    python examples/rack_swings_draws.py --run         # the runs -> examples/rack_swings_draws_raw.json (git-ignored; the Lab keeps the copy)

Method. Rung R4 (the system-level simulator; nothing measured on hardware). Reuses the read-only step logger of ``load_release.py`` (INV-32) and the second-instance
logger of ``rack_swings.py`` (INV-42). No library code is changed; defaults are bit-identical.

INV-42 rotated the order of the preset's 40 parent tasks in five steps, so a rack of 23 to 71 instances shared ten session draws. Here every run takes its own random order
of the parent tasks (``shuffled_preset``, seeded by the run's draw number), and a run holds two instances, so a rack of N instances needs N / 2 runs of distinct draws.
  * ``capdraw``: the capacity-first chip (4 HBM3e stacks), fan-out bursts of k = 1, 4, 8 sessions an instance (rate 1000 a second, n = 2 k), 12 draws for k = 1 and
    12 (70B) or 36 (8B) draws for k = 4 and 8, both instances of a run logged.
  * ``speed``: the speed-first chip (1 GiB SRAM + 1 HBM3e stack, a pipelined instance of 280 chips at 70B and 24 at 8B), bursts of F = 8, 32, 128 sessions on the instance
    (n = 2 F) over three draws, and steady Poisson load (30 sessions a run) over three seeds; instance 0 logged (the pipelined instance is one step-averaged block, INV-32 C3).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import load_release as lm  # noqa: E402
import rack_swings as rs  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
import memory_hierarchy as mh  # noqa: E402

OUT = HERE / "rack_swings_draws_raw.json"
PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv43.log")
PRESET = rs.PRESET
DRAWS = {("70b", 1): 12, ("8b", 1): 12, ("70b", 4): 12, ("8b", 4): 36, ("70b", 8): 12, ("8b", 8): 36}
SPEED_F = (8, 32, 128)
SPEED_DRAWS = 3
SPEED_HI = (1.0, 400)                              # speed-first steady load at about a hundred sessions in progress per instance: arrival rate a second, sessions a run
SPEED_STEADY_RATE = 0.1
STEADY_N = rs.STEADY_N


def shuffled_preset(draw: int) -> str:
    """The sub-agent preset with its parent tasks in a random order (seed = ``draw``; sub-agents stay with their parents): a different set of sessions in a burst."""
    key = f"{PRESET}-draw{draw}"
    if key not in mh.AGENT_WORKLOADS:
        w = mh.AGENT_WORKLOADS[PRESET]
        tasks = w.tasks()
        parents = [t for t in tasks if t.get("parent") is None]
        kids = [t for t in tasks if t.get("parent") is not None]
        random.Random(1000 + draw).shuffle(parents)
        mh.AGENT_WORKLOADS[key] = sv.PointPreset(key, key, "", ttft_slo=w.ttft_slo, tpot_slo=w.tpot_slo, task_list=tuple(parents + kids))
        mh.N_SESSIONS.setdefault(key, 12)
    return key


def cells() -> list:
    out = []
    for (size, k), nd in DRAWS.items():
        for d in range(nd):
            out.append((size, "capdraw", k, d))
    for size in ("70b", "8b"):
        for f in SPEED_F:
            for d in range(SPEED_DRAWS):
                out.append((size, "speedburst", f, d))
        for s in (1, 2, 3):
            out.append((size, "speedsteady", 0, s))
        for s in (1, 2):
            out.append((size, "speedsteadyhi", 0, s))
    return out


def job_of(size: str, kind: str, k: int, d: int) -> dict:
    if kind == "capdraw":
        return dict(model=sv.MODEL_KEY[size], stack=mh.STACK, **sv.DESIGNS[size]["capacity"], preset=shuffled_preset(d), rate=1000.0, n=2 * k if k > 1 else 1, stage=5, seed=1)
    spd = dict(model=sv.MODEL_KEY[size], stack=mh.STACK, **sv.DESIGNS[size]["speed"])
    if kind == "speedburst":
        return dict(spd, preset=shuffled_preset(d), rate=1000.0, n=2 * k, stage=5, seed=1)
    if kind == "speedsteadyhi":
        return dict(spd, preset=PRESET, rate=SPEED_HI[0], n=SPEED_HI[1], stage=5, seed=d)
    return dict(spd, preset=PRESET, rate=SPEED_STEADY_RATE, n=STEADY_N, stage=5, seed=d)


def run_one(kind: str, job: dict) -> dict:
    if kind == "capdraw":
        return rs.run_one(job)
    return lm.one(job, "x", "measured")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated cell keys, e.g. 70b|capdraw|8|0")
    ap.add_argument("--kind", default="", help="only this kind (capdraw, speedburst, speedsteady)")
    a = ap.parse_args()
    cs = cells()
    if a.only:
        cs = [c for c in cs if "|".join(map(str, c)) in a.only.split(",")]
    if a.kind:
        cs = [c for c in cs if c[1] == a.kind]
    if a.plan or not a.run:
        for c in cs:
            j = job_of(*c)
            print(c, j["n"], j["rate"])
        print(len(cs), "runs")
        return
    lm.install()
    rs.install_second()
    out = json.loads(OUT.read_text()) if OUT.exists() else {"meta": {}, "cells": {}}
    out["meta"] = {"rung": "R4 (system-level simulator; nothing measured on hardware)", "stack": mh.STACK, "preset": PRESET, "step_overhead_s": 0.5e-3, "window_steps": lm.WINDOW,
                   "draws": {f"{s}|{k}": n for (s, k), n in DRAWS.items()}, "speed_f": list(SPEED_F), "speed_draws": SPEED_DRAWS, "speed_steady_rate": SPEED_STEADY_RATE, "speed_hi": list(SPEED_HI), "steady_n": STEADY_N}
    for c in cs:
        key = "|".join(map(str, c))
        if key in out["cells"]:
            continue
        rec = run_one(c[1], job_of(*c))
        out["cells"][key] = rec
        lm.say.__globals__["PROGRESS"] = PROGRESS
        with open(PROGRESS, "a") as f:
            f.write(f"{time.strftime('%F %T')} rack_swings_draws {key}: {rec.get('steps_total')} steps, {rec.get('seconds')} s, sip {rec.get('sessions_in_progress')}, slo {rec.get('slo')}, err {rec.get('error')}\n")
        OUT.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
