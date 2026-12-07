"""INV-49: the INV-40 / INV-48 headline cells with the evidenced link latency per ring step at low, middle and high (``hardware.LINK_LATENCY_US``, scale-up switch).

    python examples/inv49_link_default.py --plan | --wait | --report

Same job identity and bracketing probe as ``inv48_hybrid.py`` (which this imports); designs ``capacity``, ``speed`` and ``hyb-hbm1`` on the NVLink 5 preset with
the link replaced by ``link_at("nvlink5", level)``. Seed 1. Own caches. Run under ``systemd-run --user --scope -p MemoryMax=6G nice -n 15``, at most 2 workers.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import corrected_map as cm  # noqa: E402
import inv48_hybrid as h  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import clean  # noqa: E402
from disagg_sim.hardware import LINK_LATENCY_US, LINK_LEVELS, link_at  # noqa: E402

h.CACHE = HERE / "inv49_cache.jsonl"
h.BRACKETS = HERE / "inv49_brackets.jsonl"
h.OUT = HERE / "inv49_link_default.json"
h.PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv49.log")
h.READ_ONLY = h.READ_ONLY + ["inv48_hybrid_cache.jsonl"]
TAG = {"low": "lo", "middle": "mid", "high": "hi"}
BASES = ("capacity", "speed", "hyb-hbm1")
for _size in ("70b", "8b"):
    for _lv in LINK_LEVELS:
        for _b in BASES:
            sv.DESIGNS[_size][f"{_b}-{TAG[_lv]}"] = dict(sv.DESIGNS[_size][_b], link=link_at("nvlink5", _lv))


def designs(level: str) -> tuple:
    return tuple(f"{b}-{TAG[level]}" for b in BASES)


def tasks() -> list[tuple]:
    """Seed 1 first (the measured preset, the 70B coding and reasoning cells, at middle then low and high), then seeds 2 and 3 of the 70B coding cell at the middle value
    (the headline cell: seed 1 alone is a poor draw for a ratio), then 8B and the 90% tool share coding cell at the middle value, then the rest. Cut by the time allowed."""
    c = h.C70
    cod, meas, rea, e8 = c[h.CODING[0]], h.PRESET_CELLS[0], c[h.CELLS70[2]], h.C8[h.CELLS8[0]]
    out = []
    for cell in (cod, meas, rea):
        for lv in ("middle", "low", "high"):
            out += [(cell, 1, d) for d in designs(lv)]
    out += [(cod, sd, d) for sd in (2, 3) for d in designs("middle")]
    out += [(e8, 1, d) for d in designs("middle")] + [(c[h.CODING[1]], 1, d) for d in designs("middle")]
    # cut for time: seeds 2 and 3 of the coding cell and the 8B cell at low and high are not run (``--extra`` adds them)
    if "--extra" in sys.argv:
        out += [(cod, sd, d) for sd in (2, 3) for lv in ("low", "high") for d in designs(lv)]
        out += [(e8, 1, d) for lv in ("low", "high") for d in designs(lv)]
    return out


def run_all(plan: bool, workers: int = 2) -> None:
    done = h.load_done(h.BRACKETS)
    todo = [t for t in tasks() if cm.task_key(*t) not in done]
    h.say(f"plan: {len(tasks())} brackets, {len(todo)} to run, {workers} workers")
    if plan:
        for c, s, d in todo:
            print(s, d, c[0])
        print(len(todo), "to run")
        return
    n = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(h.run_task, t): t for t in todo}
        for f in as_completed(futs):
            c, seed, d = futs[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                h.say(f"ERROR {c[0]} {d}: {e!r}")
                continue
            n += 1
            h.say(f"{c[0]} {d}: {r['status']} lo {r['lo']} hi {r['hi']}, ${r.get('usd_per_task') or 0:.4f} a task, {r['seconds']:.0f} s [{n} of {len(todo)}]")


def report() -> None:
    import memory_hierarchy as mh
    done = h.load_done(h.BRACKETS)
    rows = []
    for r in done.values():
        d = sv.DESIGNS[r["size"]][r["design"]]
        rows.append(dict(r, placement=d["placement"], sram_gib=d["sram_gib"], rule_usd_per_hour=mh.usd_per_hour(d["placement"], d["sram_gib"]),
                         step_us=hw_link_us(d["link"])))
    out = {"meta": {"levels_us_per_step": {k: dict(zip(LINK_LEVELS, v)) for k, v in LINK_LATENCY_US.items()}, "seed": 1, "class": "scale-up-switch"}, "rows": rows}
    h.OUT.write_text(json.dumps(clean(out), indent=1, sort_keys=True) + "\n")


def hw_link_us(key: str) -> float:
    import disagg_sim.hardware as hw
    return hw.LINKS[key].latency * 1e6


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--report" in a:
        report()
    else:
        run_all("--plan" in a, 2)
