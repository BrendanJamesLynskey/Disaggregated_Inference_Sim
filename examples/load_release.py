"""Step log for the load-release study (brief INV-32, RQ-26): what each step of a chip looks like to the power rail.

    python examples/load_release.py --plan        # the cells
    python examples/load_release.py --run         # the runs -> examples/load_release_raw.json   (at most two cells at once is NOT needed: one process, in order)

Method. Rung R4 (the system-level simulator; nothing measured on hardware). No library code is changed: this script wraps three cost-model
methods (to remember the batch composition of the step just costed) and ``Instance.account_power`` (called once per step, or per micro-batch
launch of a pipelined instance) to record one row per step: start time, chip busy seconds, dynamic joules of compute and of memory for the
instance, the instance's chips, decode rows, prefill tokens and the number of prompts that finish in it. The wrappers only read; every
timed quantity is the simulator's own, so a run with the wrappers equals one without (the cost methods return their value unchanged).

Cells are INV-26's and INV-28's capacity points: the capacity-first chip (4 HBM3e stacks) and the speed-first chip of INV-20, Llama-3-70B and
8B, on the measured interactive workload (``agent-measured``, INV-26's capacity count) and the TraceLab interactive workload
(``agent-timed-public-interactive-first10``, INV-28's count), each at the largest session count that met the latency target (``lo`` of the
bracketing probe) and at light load (12 sessions at the preset's light rate). Logged: instance 0 only, the whole run, run-length encoded (consecutive steps of one composition and busy time within 1% are one row with a step count), at most
``WINDOW`` rows around the middle; the instances are identical and load-balanced.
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
import capacity_bisect as cb  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
import usage_mix as um  # noqa: E402
from disagg_sim import hardware as hw  # noqa: E402
from disagg_sim import sim as simmod  # noqa: E402

OUT = HERE / "load_release_raw.json"
PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv32.log")
WINDOW = 30000
# capacity counts (``lo`` of the bracketing probe): INV-26 for the measured workload (INV-20 for the 70B speed-first chip), INV-28 for TraceLab
LO = {("measured", "70b", "capacity"): 20, ("measured", "70b", "speed"): 640, ("measured", "8b", "capacity"): 45, ("measured", "8b", "speed"): 320,
      ("tracelab", "70b", "capacity"): 13, ("tracelab", "70b", "speed"): 520, ("tracelab", "8b", "capacity"): 60, ("tracelab", "8b", "speed"): 520}
PRESET = {"measured": "agent-measured", "tracelab": um.INT + um.F10}

LAST = {"c": (0, 0, 0)}        # (decode rows, prefill tokens, prompts finishing) of the step just costed
LOG: list = []
PREV = {}


def install() -> None:
    """Wrap the cost methods (remember the composition) and ``account_power`` (log). Idempotent; read-only."""
    C = hw.CostModel
    if getattr(C, "_inv32", False):
        return
    o_mixed, o_prefill, o_dec = C.step_mixed, C.prefill, C.decode_sum

    def mixed(self, ctx, b, chunks, *a, **k):
        r = o_mixed(self, ctx, b, chunks, *a, **k)
        LAST["c"] = (b, sum(c for _, c, _f in chunks), sum(1 for _, _c, f in chunks if f))
        return r

    def prefill(self, lens, *a, **k):
        r = o_prefill(self, lens, *a, **k)
        LAST["c"] = (0, sum(lens), len(lens))
        return r

    def dec(self, ctx, b, *a, **k):
        r = o_dec(self, ctx, b, *a, **k)
        LAST["c"] = (b, 0, 0)
        return r

    C.step_mixed, C.prefill, C.decode_sum = mixed, prefill, dec
    S = simmod.ScheduledInstance
    o_ss = S.sched_step

    def sched_step(self, cost, label, batch, rows=None):
        self._lr_comp = LAST["c"]          # the composition just costed: read at entry, before any other instance can cost a step (simulated time passes only after this)
        yield from o_ss(self, cost, label, batch, rows)

    S.sched_step = sched_step
    I = simmod.Instance
    o_ap = I.account_power

    def ap(self, dt, ec, em, bound):
        if self.idx == 0:
            staged = isinstance(self, simmod.StagedInstance)
            nd = self.cost.n_devices
            if staged:
                busy = (self.stage_busy - PREV.get("sb", 0.0)) / nd
                PREV["sb"] = self.stage_busy
                t0 = self.env.now
            else:
                busy, t0 = dt, self.env.now - dt
            b, pre, fin = LAST["c"] if staged else getattr(self, "_lr_comp", LAST["c"])
            LOG.append((t0, busy, dt, ec, em, nd, b, pre, fin, bound[0]))
        return o_ap(self, dt, ec, em, bound)

    I.account_power = ap
    C._inv32 = True


def say(msg: str) -> None:
    with open(PROGRESS, "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


def base_job(wl: str, size: str, design: str) -> dict:
    if wl == "measured":
        return dict(model=sv.MODEL_KEY[size], stack=mh.STACK, **sv.DESIGNS[size][design], preset=PRESET[wl])
    import agentic_scenario as ags
    return ags.base_of("AGS-1I", size, design)


def jobs(wl: str, size: str, design: str) -> dict:
    base = base_job(wl, size, design)
    if wl == "measured":
        rate, n = sv.LIGHT_RATE, sv.LIGHT_N
    else:
        rate, n = um.light_load(PRESET[wl])
    return {"capacity": cb.probe_job(base, LO[(wl, size, design)]), "light": dict(base, rate=rate, n=n, stage=1)}


def rle(rows: list) -> list:
    """Merge consecutive steps of one composition (same decode rows, prefill tokens, finishing prompts, bound), busy time within 1% and no idle gap: a run of
    ``n`` steps keeps its first step's values and its end time. Steps that differ, or are separated by a gap longer than 1% of the step, stay apart."""
    out: list = []
    for x in rows:
        if out:
            y = out[-1]
            same = list(x[6:10]) == y[6:10] and abs(x[1] - y[1]) <= 0.01 * y[1]
            gap = x[0] - y[11]
            if same and abs(gap) <= 0.01 * y[1]:
                y[10] += 1
                y[11] = x[0] + x[1]
                continue
        out.append([x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], 1, x[0] + x[1]])
    return out


def one(job: dict, kind: str, wl: str) -> dict:
    LOG.clear()
    PREV.clear()
    t0 = time.time()
    r = sv.measure(job) if wl == "measured" else um.measure_ext(job)[1]     # TraceLab: INV-28's runner (first call of a session judged on its own TTFT)
    rows = list(LOG)
    if "error" in r:
        return {"error": r["error"]}
    n = len(rows)
    t_lo, t_hi = rows[0][0], rows[-1][0] + rows[-1][1]
    runs = rle(rows)
    if len(runs) > WINDOW:
        a = max(0, len(runs) // 2 - WINDOW // 2)
        runs = runs[a:a + WINDOW]
    cols = ["t0_s", "busy_s", "step_s", "compute_j", "memory_j", "chips", "decode_rows", "prefill_tokens", "prefills_finishing", "bound", "steps_in_run", "end_s"]
    rd = [[round(x[0], 6), round(x[1], 7), round(x[2], 7), round(x[3], 6), round(x[4], 6), x[5], x[6], x[7], x[8], x[9], x[10], round(x[11], 6)] for x in runs]
    return {"steps_total": n, "run_start_s": round(t_lo, 3), "run_end_s": round(t_hi, 3), "columns": cols, "rows": rd, "slo": r.get("slo_attainment"),
            "sessions_in_progress": r.get("concurrent_sessions"), "chips_per_instance": r.get("chips_per_instance"), "devices": r.get("devices"),
            "seconds": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    cells = [(w, s, d) for w in ("measured", "tracelab") for s in ("70b", "8b") for d in ("capacity", "speed")]
    if a.only:
        cells = [c for c in cells if "|".join(c) in a.only.split(",")]
    if a.plan or not a.run:
        for c in cells:
            print(c, LO[c])
        return
    install()
    out = json.loads(OUT.read_text()) if OUT.exists() else {"meta": {}, "cells": {}}
    out["meta"] = {"rung": "R4 (system-level simulator; nothing measured on hardware)", "stack": mh.STACK, "window_steps": WINDOW, "lo": {"|".join(k): v for k, v in LO.items()},
                   "presets": PRESET, "step_overhead_s": 0.5e-3}
    for c in cells:
        key = "|".join(c)
        if key in out["cells"]:
            continue
        j = jobs(*c)
        rec = {}
        for kind in ("light", "capacity"):
            rec[kind] = one(j[kind], kind, c[0])
            say(f"load_release {key} {kind}: {rec[kind].get('steps_total')} steps, {rec[kind].get('seconds')} s")
        out["cells"][key] = rec
        OUT.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
