"""INV-48 (RQ-31): a hybrid design point, SRAM-resident weights with a DRAM tier for the KV, against the capacity-first and speed-first designs of INV-20.

    python examples/inv48_hybrid.py --plan             # what would run: brackets, no simulation
    python examples/inv48_hybrid.py --wait             # the brackets -> inv48_hybrid_cache.jsonl, inv48_hybrid_brackets.jsonl
    python examples/inv48_hybrid.py --report           # examples/inv48_hybrid.json from the caches, no simulation

Run it only while the machine has room (load under 6, more than 12 GB available; ``--wait`` polls) and under
``systemd-run --user --scope -p MemoryMax=6G nice -n 15``; at most 2 workers.

Method. Rung R4 (the system-level simulator; nothing measured on hardware). The cells of INV-40 (INV-20's map: Llama-3-70B on the shape t and tool-share
grid, the measured presets; Llama-3-8B on the 3 x 3 sub-grid), the same job identity and the same bracketing probe (``capacity_bisect``) as
``corrected_map.py``, three seeds. Designs: ``capacity`` and ``speed`` are INV-20's (four HBM3e stacks; 1 GiB SRAM per chip with weights in SRAM over
N chips and the KV in one HBM stack, which is already a hybrid); the new ones are ``hyb-hbm1`` and ``hyb-lpddr`` (the same chip, chip count by SRAM
capacity: ``memory_hierarchy.choose_chips_hybrid``), and ``hyb-hbm2`` and ``hyb-hbm4`` (two and four HBM3e stacks per chip: the KV tier bandwidth
the coding corner would need). Brackets of INV-20's seeds 1 and 2 of the 70B capacity-first and speed-first designs are read from
``corrected_map_brackets.jsonl``, not run again. Every light-load run here carries the job key ``ttft`` (time to first token).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import capacity_bisect as cb  # noqa: E402
import corrected_map as cm  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import probe_audit as pa  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import clean, job_id, load_cache  # noqa: E402

CACHE = HERE / "inv48_hybrid_cache.jsonl"
BRACKETS = HERE / "inv48_hybrid_brackets.jsonl"
OUT = HERE / "inv48_hybrid.json"
PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv48.log")
READ_ONLY = cm.READ_ONLY + ["corrected_map_cache.jsonl"]
SEEDS = [1, 2, 3]
N_MAX = 20480
HYB = ("hyb-hbm1", "hyb-lpddr")
SWEEP = ("hyb-hbm2", "hyb-hbm4")
BASE = ("capacity", "speed")
for _size, _mb in (("70b", 20), ("8b", 4)):
    for _d, _pl in (("hyb-hbm1", "hyb-hbm1"), ("hyb-lpddr", "hyb-lpddr"), ("hyb-hbm2", "hyb-hbm2"), ("hyb-hbm4", "hyb-hbm4")):
        sv.DESIGNS[_size][_d] = dict(placement=_pl, sram_gib=1.0, kv="native", pp_mb=_mb)      # M = pp (INV-10), pp = 20 at 70B, 4 at 8B

for _size, _mb in (("70b", 20), ("8b", 4)):
    sv.DESIGNS[_size]["hyb-hbm1-park"] = dict(placement="hyb-hbm1", sram_gib=1.0, kv="park-host", pp_mb=_mb)      # KV parked in host DRAM over each tool wait (INV-36's policy)
PARK = ("hyb-hbm1-park",)

# INV-48 follow-up to INV-47b: the link latency per all-reduce ring step at 1 microsecond instead of the preset's 5 (default results unchanged), the three designs
# whose device preset is NVLink 5, in the headline cells.
import latency_at_concurrency as _L  # noqa: E402
_L1 = _L._link_with_latency("nvlink5", 1.0)
for _size in ("70b", "8b"):
    for _d, _base in (("capacity-l1", "capacity"), ("speed-l1", "speed"), ("hyb-hbm1-l1", "hyb-hbm1")):
        sv.DESIGNS[_size][_d] = dict(sv.DESIGNS[_size][_base], link=_L1)
L1 = ("capacity-l1", "speed-l1", "hyb-hbm1-l1")

C70 = {c[0]: c for c in cm.cell_order("70b")}
C8 = {c[0]: c for c in cm.cell_order("8b")}
CODING = ["70B shape t=0, 2% tool share", "70B shape t=0, 90% tool share"]
CELLS70 = CODING + ["70B shape t=1, 2% tool share", "70B shape t=1, 90% tool share"]
PRESET_CELLS = [("70B `agent-measured` preset", "70b", None, None, "agent-measured")]
CELLS8 = ["8B shape t=0, 2% tool share", "8B shape t=1, 2% tool share"]
CELLS = [C70[n] for n in CELLS70] + PRESET_CELLS + [C8[n] for n in CELLS8]
# Scope (the brackets take 3 to 15 minutes each and the machine allows two workers): the hybrid with one HBM stack and the baselines at three seeds in these seven cells,
# the LPDDR5X variant at seed 1 and the KV-tier sweep at seed 1 in the two 70B coding corners.


def say(msg: str) -> None:
    with open(PROGRESS, "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


def make_cache() -> dict:
    cache: dict = {}
    for f in READ_ONLY:
        cache.update(load_cache(HERE / f))
    cache.update(load_cache(CACHE))
    return cache


def load_done(path: Path = BRACKETS) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


def have_baseline(cell: tuple, seed: int, design: str) -> bool:
    """INV-20 ran the 70B capacity-first and speed-first brackets at seeds 1 and 2, the 8B ones at seed 1 (corrected_map_brackets.jsonl)."""
    return cm.task_key(cell, seed, design) in cm.load_brackets() and cm.load_brackets()[cm.task_key(cell, seed, design)].get("usd_per_task") is not None


def tasks() -> list[tuple]:
    """(cell, seed, design) in the order they run: seed 1, then seeds 2 and 3 with the baselines they need."""
    out = []

    def add(cell, seed, designs):
        for d in designs:
            if d in BASE and have_baseline(cell, seed, d):
                continue
            out.append((cell, seed, d))
    for c in CELLS:
        add(c, 1, ("hyb-hbm1",))
    for c in [C70[n] for n in CODING]:
        add(c, 1, ("hyb-lpddr",) + SWEEP)
    for c in CELLS:
        if c not in [C70[n] for n in CODING]:
            add(c, 1, ("hyb-lpddr",))
    for seed in (2, 3):
        for c in CELLS:
            add(c, seed, BASE + ("hyb-hbm1",))
    return out


def park_tasks() -> list[tuple]:
    """The KV-parking check: the hybrid with park-host at the two 70B coding corners and the 8B coding corner, three seeds (the unparked pair is in ``tasks``)."""
    return [(c, seed, d) for seed in SEEDS for c in [C70[n] for n in CODING] + [C8[CELLS8[0]]] for d in PARK]


def run_task(arg: tuple) -> dict:
    """One bracket (cell, seed, design); its light-load run, with time to first token, is made with it."""
    cell, seed, design = arg
    cache = make_cache()
    run = cm.Runner(cache, True, path=CACHE)
    src = cm.src_of(cache, cell, seed)
    if src is None:
        run(pa.cal_job(cell[1], cell[2], seed))
        src = cm.src_of(run.cache, cell, seed)
    t0 = time.time()
    light = run(dict(pa.job_for(cell, design, src, "light", seed), ttft=1))
    res = cb.bisect_capacity(run, pa.base_of(cell, design, src, seed), n_max=N_MAX)
    rec = {"key": cm.task_key(cell, seed, design), "n_max": N_MAX, "cell": cell[0], "size": cell[1], "t": cell[2], "share": cell[3], "preset": cell[4],
           "seed": seed, "design": design, "light_latency_p50_s": light.get("latency_p50"), "light_tool_share": light.get("tool_wait_frac"),
           "light_ttft_p50_s": light.get("ttft_p50"), "light_ttft_p95_s": light.get("ttft_p95"), "light_tok_s_user_p50": light.get("tok_s_user_p50"),
           "light_chips_per_instance": light.get("chips_per_instance"), "light_tp": light.get("tp"), "light_pp": light.get("pp"),
           "wait_ms": (src.get("point") or {}).get("wait_ms"), "simulated": run.n_sim, "seconds": round(time.time() - t0, 1), **cm.summarise(res)}
    cm._append(BRACKETS, rec)
    return rec


def run_light(arg: tuple) -> dict:
    """The light-load run with time to first token of a baseline bracket INV-20 already made (no bracket)."""
    cell, seed, design = arg
    cache = make_cache()
    run = cm.Runner(cache, True, path=CACHE)
    src = cm.src_of(cache, cell, seed)
    return run(dict(pa.job_for(cell, design, src, "light", seed), ttft=1))


def main_light(workers: int) -> None:
    todo = [(c, s, d) for c in CELLS for s in SEEDS for d in BASE if have_baseline(c, s, d)]
    say(f"light: {len(todo)} baseline light-load runs with time to first token")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(run_light, todo), 1):
            say(f"light {todo[i - 1][0][0]} seed {todo[i - 1][1]} {todo[i - 1][2]}: ttft p50 {r.get('ttft_p50')} [{i} of {len(todo)}]")


def heavy_tasks() -> list[tuple]:
    """INV-48's second pass over the 70B 90% tool share cells, in priority order (the seed-1 sweep showed that the KV tier's capacity, not its bandwidth, decides the
    coding column at 90% tool share): the 2-stack and LPDDR5X variants and the one-stack hybrid at seed 2, the same at seed 3 with the baselines, then a parked-KV bracket."""
    c = C70[CODING[1]]
    out = [(C70[CODING[0]], s_, "hyb-hbm2") for s_ in (2, 3)]
    out += [(c, 2, d) for d in ("hyb-lpddr", "hyb-hbm2", "hyb-hbm1")] + [(c, 3, d) for d in ("hyb-hbm2", "hyb-lpddr", "hyb-hbm1", "capacity", "speed")] + [(c, 1, "hyb-hbm1-park")]
    return [t for t in out if not (t[2] in BASE and have_baseline(t[0], t[1], t[2]))]


def link1_tasks() -> list[tuple]:
    """The 1 microsecond link sensitivity: seed 1 in four headline cells, seeds 2 and 3 in the 70B coding corner at 2% tool share."""
    c4 = [C70[CODING[0]], C70[CELLS70[2]], PRESET_CELLS[0], C8[CELLS8[0]]]
    return [(c, 1, d) for c in c4 for d in L1] + [(C70[CODING[0]], s_, d) for s_ in (2, 3) for d in L1]


def heavy(t: tuple) -> bool:
    """The 70B cells at 90% tool share: brackets of 2,000 to 5,000 sessions whose runs need several GB each."""
    return t[0][1] == "70b" and t[0][3] == 0.90


def main_run(workers: int, plan: bool, park: bool = False, which: str = "all", seeds: str = "", reverse: bool = False) -> None:
    todo_all = [t for t in (link1_tasks() if which == "link1" else heavy_tasks() if which == "pass2" else park_tasks() if park else tasks()) if which in ("pass2", "link1") or (which == "all" or (which == "heavy") == heavy(t)) and (not seeds or str(t[1]) in seeds.split(","))]
    done = load_done()
    todo = [t for t in todo_all if cm.task_key(*t) not in done]
    if reverse:
        todo.reverse()
    say(f"plan: {len(todo_all)} brackets, {len(todo_all) - len(todo)} already done, {len(todo)} to run, {workers} workers")
    if plan:
        for c, s, d in todo:
            print(s, d, c[0])
        print(len(todo), "to run")
        return
    n, t0 = 0, time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_task, t): t for t in todo}
        for f in as_completed(futs):
            c, seed, d = futs[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                say(f"ERROR {c[0]} seed {seed} {d}: {e!r}")
                continue
            n += 1
            say(f"{c[0]} seed {seed} {d}: {r['status']} lo {r['lo']} hi {r['hi']}, ${r.get('usd_per_task') or 0:.4f} a task, {r['seconds']:.0f} s [{n} of {len(todo)}]")
    say(f"batch finished: {n} brackets in {(time.time() - t0) / 60:.0f} min")


def build() -> dict:
    """Every bracket of the cells and designs (INV-20's baselines from corrected_map_brackets.jsonl, the new ones from this file), by cell, seed and design."""
    old, new = cm.load_brackets(), load_done()
    cache = make_cache()
    out = {"meta": {"rung": "R4 (system-level simulation; nothing measured on hardware)", "seeds": SEEDS, "n_max": N_MAX, "runs_in_cache": len(cache),
                    "designs": {size: {d: sv.DESIGNS[size][d] for d in sv.DESIGNS[size]} for size in ("70b", "8b")}}, "cells": []}
    for cell in CELLS:
        ent = {"cell": cell[0], "size": cell[1], "t": cell[2], "share": cell[3], "preset": cell[4], "seeds": {}}
        for seed in SEEDS:
            per = {}
            for d in BASE + HYB + SWEEP + PARK + L1:
                k = cm.task_key(cell, seed, d)
                r = new.get(k) or old.get(k)
                if r:
                    src = cm.src_of(cache, cell, seed)
                    lj = cache.get(job_id(dict(pa.job_for(cell, d, src, "light", seed), ttft=1))) if src else None
                    dd = sv.DESIGNS[cell[1]][d]
                    per[d] = dict(r, placement=dd["placement"], sram_gib=dd["sram_gib"], rule_usd_per_hour=mh.usd_per_hour(dd["placement"], dd["sram_gib"]), light={k2: lj.get(k2) for k2 in ("latency_p50", "tool_wait_frac", "tok_s_user_p50", "ttft_p50", "ttft_p95", "chips_per_instance", "tp", "pp", "devices",
                                                                   "time_split_s")} if lj and "error" not in lj else {})
            if per:
                ent["seeds"][str(seed)] = per
        out["cells"].append(ent)
    OUT.write_text(json.dumps(clean(out), indent=1, sort_keys=True) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="run the tasks last first (a second process on the same list)")
    ap.add_argument("--seeds", default="", help="only these seeds, e.g. 3 (a second process on the heavy brackets)")
    ap.add_argument("--which", default="all", choices=["all", "heavy", "light", "pass2", "link1"], help="heavy: the 70B 90% tool share brackets only; light: all the others (run with one worker each when memory is short)")
    ap.add_argument("--park", action="store_true", help="the KV-parking check (hybrid with park-host) instead of the main set")
    ap.add_argument("--light", action="store_true", help="the light-load runs with time to first token of the baselines INV-20 bracketed")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        build()
        return
    if a.light:
        main_light(min(a.workers, 2))
        return
    main_run(min(a.workers, 2), a.plan, a.park, a.which, a.seeds, a.reverse)


if __name__ == "__main__":
    main()
