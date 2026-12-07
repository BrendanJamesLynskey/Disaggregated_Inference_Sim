"""Per-stage log of the speed-first pipelined instance, for the rack-swing study (brief INV-46, follow-up of INV-43, RQ-29).

    python examples/rack_swings_stages.py --plan        # the cells
    python examples/rack_swings_stages.py --run         # the runs -> examples/rack_swings_stages_raw.json (git-ignored; the Lab keeps the copy)

Method. Rung R4 (the system-level simulator; nothing measured on hardware). Same speed-first cells as ``rack_swings_draws.py`` (INV-43: 1 GiB SRAM + 1 HBM3e stack,
a pipelined instance of 280 chips at 70B and 24 at 8B; the INV-10 pipeline-overlap model, ``pp_microbatches`` = 40 or 4) with the opt-in ``Instance.stage_log_window`` set
on instance 0: every step that starts inside the window records its micro-batch count, its period, the busy seconds a first, a middle and a last stage spend on one
micro-batch, and the dynamic watts of a busy stage's chips, all from the simulator's own cost model. The analysis lays the micro-batches of a step out evenly over the
period, each entering stage 0 and moving on stage by stage (the schedule the step-time formula assumes), so a stage's pulses come from the simulated steps and not
from a busy fraction quoted from INV-18. Defaults of the library are unchanged (log off = bit-identical, see tests/test_stage_log_inv46.py). The step-averaged rows of
``load_release.py`` are kept too, for the macro power and the token rate.
Cells: steady Poisson load at about a dozen sessions in progress (30 sessions a run, rate 0.1 a second) and at about a hundred and fifty (400 sessions, rate 1 a second), three seeds each.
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
import rack_swings as rs  # noqa: E402
import rack_swings_draws as rd  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
from disagg_sim import sim as simmod  # noqa: E402

OUT = HERE / "rack_swings_stages_raw.json"
PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv46.log")
WINDOW_S = (600.0, 605.0)            # five seconds of steps at the middle of each run (the steady series of INV-43 also start at 600 s)
CAP: dict = {}


def cells() -> list:
    return [(size, load, seed) for size in ("70b", "8b") for load in ("lo", "hi") for seed in (1, 2, 3)]


def job_of(size: str, load: str, seed: int) -> dict:
    spd = dict(model=sv.MODEL_KEY[size], stack=mh.STACK, **sv.DESIGNS[size]["speed"])
    if load == "hi":
        return dict(spd, preset=rd.PRESET, rate=rd.SPEED_HI[0], n=rd.SPEED_HI[1], stage=5, seed=seed)
    return dict(spd, preset=rd.PRESET, rate=rd.SPEED_STEADY_RATE, n=rd.STEADY_N, stage=5, seed=seed)


def install_window() -> None:
    S = simmod.Instance
    if getattr(S, "_inv46", False):
        return
    o = S.__init__

    def init(self, sim, idx, *a, **k):
        o(self, sim, idx, *a, **k)
        if idx == 0:
            self.stage_log_window = WINDOW_S
            CAP["inst"] = self

    S.__init__ = init
    S._inv46 = True


def run_one(job: dict) -> dict:
    CAP.clear()
    rec = lm.one(job, "x", "measured")
    inst = CAP.get("inst")
    if "error" in rec or inst is None:
        return rec
    log = inst.stage_log
    rec["window_s"] = list(WINDOW_S)
    par = inst.cost.parallel
    rec["stages"], rec["tp"] = par.pp, par.tp
    rec["steps"] = [[round(x[0], 7), round(x[1], 7), x[2], round(x[3], 7), round(x[4], 8), round(x[5], 8), round(x[6], 8), round(x[7], 3)] for x in log]
    rows = rec["rows"]            # the step-averaged rows are kept: they give the macro power series of seed 3 at the high load (INV-43 ran two seeds)
    tok = sum(r[6] * r[10] for r in rows)
    span = rows[-1][11] - rows[0][0]
    rec["tokens_per_s_instance"] = round(tok / span, 3) if span > 0 else None
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    cs = cells()
    if a.plan or not a.run:
        for c in cs:
            j = job_of(*c)
            print(c, j["n"], j["rate"])
        print(len(cs), "runs")
        return
    lm.install()
    install_window()
    out = json.loads(OUT.read_text()) if OUT.exists() else {"meta": {}, "cells": {}}
    out["meta"] = {"rung": "R4 (system-level simulator; nothing measured on hardware)", "stack": mh.STACK, "preset": rd.PRESET, "window_s": list(WINDOW_S),
                   "columns": ["start_s", "step_s", "micro_batches", "period_s", "first_stage_busy_s", "middle_stage_busy_s", "last_stage_busy_s", "busy_dynamic_w_per_chip"]}
    for c in cs:
        key = "|".join(map(str, c))
        if key in out["cells"]:
            continue
        rec = run_one(job_of(*c))
        out["cells"][key] = rec
        with open(PROGRESS, "a") as f:
            f.write(f"{time.strftime('%F %T')} rack_swings_stages {key}: {rec.get('steps_total')} steps, {len(rec.get('steps', []))} logged steps, {rec.get('seconds')} s, sip {rec.get('sessions_in_progress')}, err {rec.get('error')}\n")
        OUT.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
