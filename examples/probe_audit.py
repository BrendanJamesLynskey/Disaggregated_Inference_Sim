"""Audit of the capacity probe (brief INV-19): why two readings of one cell differ by 2.75x, how noisy a cost ratio is, and what an
opt-in bracketing probe (``capacity_bisect``) changes.

    python examples/probe_audit.py --phase protocol --wait   # the dense `agent` cell: kv mode, session count, seeds at the 40-session probe
    python examples/probe_audit.py --phase noise --wait      # 6 cells x 5 seeds, the default probe (40 sessions, then 16, 8, 4)
    python examples/probe_audit.py --phase bisect --wait     # the same cells and seeds, the bracketing probe
    python examples/probe_audit.py --phase light --wait      # light-load latency of both designs per cell and seed (for INV-17's v*)
    python examples/probe_audit.py --report                  # examples/probe_audit.json from the caches, no simulation

Run it only while the machine has room (load under 6, more than 12 GB available; ``--wait`` polls) and under
``systemd-run --user --scope -p MemoryMax=8G nice``; ``--workers 1`` while another sweep is running.

Method. Rung R4 (the system-level simulator; nothing measured on hardware). Every job is INV-15's or INV-16's own (same job
identity, so their cached runs answer: seed 1 and, for the 70B cells, seed 2) or one of the same kind with another ``seed``. Cells:
the 70B coding (t = 0) and reasoning (t = 1) anchors of INV-15's map at 2% and 50% tool share, the dense `agent` preset, and the 8B
cell (t = 0.2, 50% share) where INV-15's capacity-first cost jumped 2.9x against its neighbour. Designs: capacity-first (four HBM3e
stacks, no SRAM) and speed-first (1 GiB SRAM plus HBM for KV, pipeline overlap at M = pp), plus H100 and B200 on the `agent` cell.
The seed changes the generated tasks (point cells) and the arrival times; for a point cell the tool wait that gives the cell's share
is recalibrated per seed (INV-16's rule). The cell definition (share, t) is fixed, the draw is not.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import capacity_bisect as cb  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import job_id, load_cache  # noqa: E402

CACHE = HERE / "probe_audit_cache.jsonl"
OUT = HERE / "probe_audit.json"
LOG = HERE / "probe_audit.log"
READ_ONLY = ["speed_vs_capacity_cache.jsonl", "model_churn_cache.jsonl", "memory_hierarchy_cache.jsonl"]
SEEDS = [1, 2, 3, 4, 5]
CELLS = [  # name -> (size, t, share) ; t None = the `agent` preset
    ("70B coding, 2% tool share", "70b", 0.0, 0.02), ("70B coding, 50% tool share", "70b", 0.0, 0.50),
    ("70B reasoning, 2% tool share", "70b", 1.0, 0.02), ("70B reasoning, 50% tool share", "70b", 1.0, 0.50),
    ("70B `agent` preset", "70b", None, None), ("8B, t 0.2, 50% tool share", "8b", 0.2, 0.50)]
DESIGNS_OF = {"capacity", "speed"}
GPUS = ("h100", "b200")


def designs(cell: str) -> list[str]:
    return ["capacity", "speed"] + (list(GPUS) if "preset" in cell else [])


# ───────────────────────────────────────────────────────── jobs ──
def with_seed(job: dict, seed: int) -> dict:
    return dict(job, seed=seed) if seed != 1 else job


def pt(t: float, wait_ms: float, share: float | None, seed: int) -> dict:
    d = {"t": t, "wait_ms": wait_ms}
    if share is not None:
        d["share"] = share
    if seed != 1:
        d["seed"] = seed
    return {"point": d}


def cal_job(size: str, t: float, seed: int) -> dict:
    return with_seed(sv.job_for(size, "capacity", pt(t, sv.CAL_WAIT_MS, None, seed), "light"), seed)


def wait_for(cache: dict, size: str, t: float, share: float, seed: int) -> float | None:
    r = cache.get(job_id(cal_job(size, t, seed)))
    if r is None or "error" in r or not r.get("tool_wait_frac"):
        return None
    f0 = r["tool_wait_frac"]
    return round(sv.CAL_WAIT_MS * (1 - f0) / f0 * share / (1 - share), 3)


def src_of(cache: dict, cell: tuple, seed: int) -> dict | None:
    _, size, t, share = cell
    if t is None:
        return {"preset": "agent"}
    w = wait_for(cache, size, t, share, seed)
    return None if w is None else pt(t, w, share, seed)


def job_for(cell: tuple, design: str, src: dict, kind: str, seed: int) -> dict:
    return with_seed(sv.job_for(cell[1], design, src, kind), seed)


def base_of(cell: tuple, design: str, src: dict, seed: int) -> dict:
    j = job_for(cell, design, src, "probe", seed)
    return {k: v for k, v in j.items() if k not in ("rate", "n", "stage")}


def ladder_jobs(cache: dict, cell: tuple, src: dict, seed: int, kinds=("probe",)) -> list[dict]:
    return [job_for(cell, d, src, k, seed) for d in designs(cell[0]) for k in kinds]


def low_jobs(cache: dict, cell: tuple, src: dict, seed: int) -> list[dict]:
    out = []
    for d in designs(cell[0]):
        p = cache.get(job_id(job_for(cell, d, src, "probe", seed)))
        if p is not None and "error" not in p and (p["slo_attainment"] is None or p["slo_attainment"] < mh.SLO_TARGET):
            out += [job_for(cell, d, src, f"low{n}", seed) for n in mh.LOW_PROBES]
    return out


# ───────────────────────────────────────────────────────── running ──
def make_cache() -> dict:
    cache: dict = {}
    for f in READ_ONLY:
        cache.update(load_cache(HERE / f))
    cache.update(load_cache(CACHE))
    return cache


class Runner:
    """A cached simulation: ``run(job)`` returns the record, simulating (and appending to the cache file) when it is not there."""

    def __init__(self, cache: dict, wait: bool, log):
        self.cache, self.wait, self.log, self.recent = cache, wait, log, []

    def __call__(self, job: dict) -> dict:
        jid = job_id(job)
        if jid in self.cache:
            return self.cache[jid]
        if self.wait:
            from agentic import wait_for_room
            wait_for_room(3600, self.log, self.recent)
        t0 = time.time()
        _, r = sv.worker(job)
        self.cache[jid] = r
        with CACHE.open("a") as f:
            from agentic import clean
            f.write(json.dumps({"id": jid, "result": clean(r)}) + "\n")
        self.recent.append((time.time(), r.get("seconds", 0.0)))
        self.log(f"  ran {job['placement']} n={job['n']} seed={job.get('seed', 1)} ({time.time() - t0:.0f} s)")
        return r


def calibrate(run: Runner) -> None:
    for cell in CELLS:
        if cell[2] is None:
            continue
        for seed in SEEDS:
            run(cal_job(cell[1], cell[2], seed))


def phase_protocol(run: Runner, log) -> None:
    """The dense `agent` four-stack cell: INV-08's and INV-15's probe is the same code; what differs is the KV mode of the configuration
    each picked (park-lpddr against native) and which side of the 90% threshold 40 sessions fell. Sweep n for both modes, then five seeds
    at 40 sessions."""
    base = dict(model="llama3-70b", stack=mh.STACK, placement="hbm-4", sram_gib=0.0, preset="agent")
    for kv in ("native", "park-lpddr"):
        for n in (8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48):
            run(dict(base, kv=kv, rate=3.0, n=n, stage=4 if n == 40 else 5))
        for seed in SEEDS:
            run(dict(base, kv=kv, rate=3.0, n=40, stage=4, seed=seed) if seed != 1 else dict(base, kv=kv, rate=3.0, n=40, stage=4))
    for rate in (1.0, 10.0):                                 # the arrival-rate swap
        for kv in ("native", "park-lpddr"):
            run(dict(base, kv=kv, rate=rate, n=40, stage=6))


def phase_noise(run: Runner, log) -> None:
    calibrate(run)
    for cell in CELLS:
        for seed in SEEDS:
            src = src_of(run.cache, cell, seed)
            for j in ladder_jobs(run.cache, cell, src, seed):
                run(j)
            for j in low_jobs(run.cache, cell, src, seed):
                run(j)
            log(f"noise: {cell[0]} seed {seed} done")


def phase_bisect(run: Runner, log, cells=None, seeds=None) -> None:
    calibrate(run)
    for cell in (cells or CELLS):
        for seed in (seeds or SEEDS):
            src = src_of(run.cache, cell, seed)
            for d in designs(cell[0]):
                r = cb.bisect_capacity(run, base_of(cell, d, src, seed))
                log(f"bisect: {cell[0]} seed {seed} {d}: {r['status']} lo {r['lo']} hi {r['hi']} ({len(r['runs'])} runs)")


def phase_light(run: Runner, log) -> None:
    """The light-load run (0.1 sessions/s, 12 sessions: the task latency p50) of both designs in every cell and seed, for the break-even
    value of time (INV-17) recomputed with the bracketed costs."""
    calibrate(run)
    for cell in CELLS:
        for seed in SEEDS:
            src = src_of(run.cache, cell, seed)
            for d in ("capacity", "speed"):
                run(job_for(cell, d, src, "light", seed))
        log(f"light: {cell[0]} done")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="protocol", choices=["protocol", "noise", "bisect", "light"])
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--cells", default="", help="comma list of cell indexes, in the order to run them (bisect phase; default all)")
    ap.add_argument("--seeds", default="", help="comma list of seeds (bisect phase; default all)")
    a = ap.parse_args()
    logf = open(LOG, "a")

    def log(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    cache = make_cache()
    if a.report:
        import probe_audit_report as rep
        rep.build(cache)
        return
    run = Runner(cache, a.wait, log)
    if a.phase == "bisect" and (a.cells or a.seeds):
        phase_bisect(run, log, [CELLS[int(i)] for i in a.cells.split(",")] if a.cells else None,
                     [int(i) for i in a.seeds.split(",")] if a.seeds else None)
    else:
        {"protocol": phase_protocol, "noise": phase_noise, "bisect": phase_bisect, "light": phase_light}[a.phase](run, log)


if __name__ == "__main__":
    main()
