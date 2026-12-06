"""Step logs for the rack-swing study (brief INV-42, RQ-29): sub-agent fan-out bursts and desynchronised steady load, per instance.

    python examples/rack_swings.py --plan        # the cells
    python examples/rack_swings.py --run         # the runs -> examples/rack_swings_raw.json (git-ignored; the Lab keeps the copy)

Method. Rung R4 (the system-level simulator; nothing measured on hardware). Reuses the read-only step logger of ``load_release.py`` (INV-32): one row
per step of instance 0, run-length encoded, with the chip's busy seconds and the dynamic joules of compute and of memory. No library code is changed.

Cells: the capacity-first chip (4 HBM3e stacks) at Llama-3-70B and 8B, the ``agent-measured-subagent`` preset (the sub-agent class of INV-03: short,
tool-heavy sessions).
  * ``burst``: k sub-agent sessions per instance arriving together (rate 1000 a second, n = 2 k because a run holds two instances), k = 1, 2, 4, 8, 16,
    seeds 1 to 3. This is a fan-out: an orchestrator starts k sub-agents at once and they begin their first prefill together.
  * ``steady``: Poisson arrivals at a rate that holds about 4, 8 or 16 sessions in progress per instance (30 sessions a run), seeds 1 to 3: the
    desynchronised reference, in which every session started at its own time.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import load_release as lm  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
import memory_hierarchy as mh  # noqa: E402

OUT = HERE / "rack_swings_raw.json"
PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv42.log")
PRESET = "agent-measured-subagent"
KS = (1, 4, 8)
SEEDS = (1, 2, 3)                                 # steady runs
ROTS = tuple(range(5))                            # burst runs: rotation of the parent-task order, in steps of ROT_STEP tasks
ROT_STEP = 7
STEADY_N = 30
STEADY_RATE = {4: 0.05, 8: 0.1, 16: 0.2}          # sessions a second for the whole run (two instances); the achieved sessions in progress are recorded


def rotated_preset(rot: int) -> str:
    """The sub-agent preset with its parent tasks rotated by ``rot`` x ROT_STEP places (a different set of sessions in a burst; sub-agents stay with their parents)."""
    if rot == 0:
        return PRESET
    key = f"{PRESET}-rot{rot}"
    if key not in mh.AGENT_WORKLOADS:
        w = mh.AGENT_WORKLOADS[PRESET]
        tasks = w.tasks()
        parents = [t for t in tasks if t.get("parent") is None]
        kids = [t for t in tasks if t.get("parent") is not None]
        r = (rot * ROT_STEP) % len(parents)
        mh.AGENT_WORKLOADS[key] = sv.PointPreset(key, key, "", ttft_slo=w.ttft_slo, tpot_slo=w.tpot_slo, task_list=tuple(parents[r:] + parents[:r] + kids))
        mh.N_SESSIONS.setdefault(key, 12)
    return key


def base(size: str, rot: int = 0) -> dict:
    return dict(model=sv.MODEL_KEY[size], stack=mh.STACK, **sv.DESIGNS[size]["capacity"], preset=rotated_preset(rot))


def cells() -> list:
    out = []
    for size in ("70b", "8b"):
        for k in KS:
            for s in (ROTS if k > 1 else ROTS[:3]):
                out.append((size, "burst", k, s))
        for c in STEADY_RATE:
            for s in SEEDS:
                out.append((size, "steady", c, s))
    return out


def job_of(size: str, kind: str, k: int, seed: int) -> dict:
    if kind == "burst":                      # ``seed`` is the rotation here
        # the router sends a pair of sessions to one instance (prefix-aware), so k = 1 is a single session (n = 1) and k >= 4 splits k and k over the two instances
        return dict(base(size, seed), rate=1000.0, n=2 * k if k > 1 else 1, stage=5, seed=1)
    return dict(base(size), rate=STEADY_RATE[k], n=STEADY_N, stage=5, seed=seed)


LOG1: list = []


def install_second() -> None:
    """Also log instance 1 (not staged: the capacity-first chip), into LOG1. Read-only, like the first logger."""
    from disagg_sim import sim as simmod
    I = simmod.Instance
    if getattr(I, "_rs42", False):
        return
    o_ap = I.account_power

    def ap(self, dt, ec, em, bound):
        if self.idx == 1 and not isinstance(self, simmod.StagedInstance):
            b, pre, fin = getattr(self, "_lr_comp", lm.LAST["c"])
            LOG1.append((self.env.now - dt, dt, dt, ec, em, self.cost.n_devices, b, pre, fin, bound[0]))
        return o_ap(self, dt, ec, em, bound)

    I.account_power = ap
    I._rs42 = True


def run_one(job: dict) -> dict:
    LOG1.clear()
    rec = lm.one(job, "x", "measured")
    if "error" in rec or not LOG1:
        return rec
    runs = lm.rle(list(LOG1))
    if len(runs) > lm.WINDOW:
        a = max(0, len(runs) // 2 - lm.WINDOW // 2)
        runs = runs[a:a + lm.WINDOW]
    rec["instance1_rows"] = [[round(x[0], 6), round(x[1], 7), round(x[2], 7), round(x[3], 6), round(x[4], 6), x[5], x[6], x[7], x[8], x[9], x[10], round(x[11], 6)] for x in runs]
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    cs = cells()
    if a.only:
        cs = [c for c in cs if "|".join(map(str, c)) in a.only.split(",")]
    if a.plan or not a.run:
        for c in cs:
            print(c, job_of(*c)["n"], job_of(*c)["rate"])
        print(len(cs), "runs")
        return
    lm.install()
    install_second()
    out = json.loads(OUT.read_text()) if OUT.exists() else {"meta": {}, "cells": {}}
    out["meta"] = {"rung": "R4 (system-level simulator; nothing measured on hardware)", "stack": mh.STACK, "preset": PRESET, "step_overhead_s": 0.5e-3,
                   "window_steps": lm.WINDOW, "burst_rotations": list(ROTS), "rot_step": ROT_STEP, "steady_rate": STEADY_RATE, "steady_n": STEADY_N}
    for c in cs:
        key = "|".join(map(str, c))
        if key in out["cells"]:
            continue
        rec = run_one(job_of(*c))
        out["cells"][key] = rec
        lm.say.__globals__["PROGRESS"] = PROGRESS
        with open(PROGRESS, "a") as f:
            f.write(f"{time.strftime('%F %T')} rack_swings {key}: {rec.get('steps_total')} steps, {rec.get('seconds')} s, sip {rec.get('sessions_in_progress')}, slo {rec.get('slo')}\n")
        OUT.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
