"""INV-52: the SRAM-weights many-chip designs (speed-first, hybrid) at 8-bit (FP8) weights, at the evidenced link latency per ring step (``hardware.LINK_LATENCY_US``).

    python examples/inv52_sram_fp8.py --plan [--stage N] | --run [--stage N] [--workers 2] | --sizing | --report

Same job identity, cells and bracketing probe as ``inv51_multichip_dram.py`` / ``inv49_link_default.py``. Designs, FP8 weights and FP8 compute (``weights_fp8``, ``weight_fmt``),
chip counts from the simulator's own rules at FP8: ``spd`` speed-first (1 GiB of SRAM a chip, KV in HBM, ``choose_chips``; 112 chips a copy at 70B, 10 at 8B; 40 micro-batches
at 70B and 4 at 8B as INV-47), ``hyb`` hybrid (INV-48's SRAM-capacity rule, ``hyb-hbm1``; 80 chips a copy at 70B, 10 at 8B; micro-batches = pipeline stages as INV-48), ``cap8`` the 8B
capacity-first chip with FP8 weights (one four-stack HBM3e chip). The 70B capacity-first FP8 reference (``cap-fp8-*``) is INV-51's, read from its brackets. Link at middle (0.4 us a step)
and high (1.8 us), suffix mid / hi. Own caches; INV-51's and INV-49's read-only. Run under ``systemd-run --user --scope -p MemoryMax=6G nice -n 15``, at most 2 workers.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import corrected_map as cm  # noqa: E402
import inv48_hybrid as h  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import clean  # noqa: E402
from disagg_sim.hardware import LINK_LATENCY_US, LINK_LEVELS, link_at  # noqa: E402

h.CACHE = HERE / "inv52_cache.jsonl"
h.BRACKETS = HERE / "inv52_brackets.jsonl"
h.OUT = HERE / "inv52_sram_fp8.json"
h.PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv52.log")
h.READ_ONLY = h.READ_ONLY + ["inv48_hybrid_cache.jsonl", "inv49_cache.jsonl", "inv51_cache.jsonl"]
INV49 = HERE / "inv49_brackets.jsonl"
INV51 = HERE / "inv51_brackets.jsonl"
TAG = {"low": "lo", "middle": "mid", "high": "hi"}
FP8 = dict(weights_fp8=True, weight_fmt="fp8")
for _lv in ("middle", "high"):
    _t, _L = TAG[_lv], link_at("nvlink5", _lv)
    sv.DESIGNS["70b"][f"spd-fp8-{_t}"] = dict(placement="sram+hbm-kv", sram_gib=1.0, kv="native", pp_mb=40, link=_L, **FP8)
    sv.DESIGNS["70b"][f"hyb-fp8-{_t}"] = dict(placement="hyb-hbm1", sram_gib=1.0, kv="native", pp_mb=10, link=_L, **FP8)
    # sensitivity to the micro-batch count (stage 7): the speed-first chip with micro-batches = pipeline stages (16) and the hybrid with twice its stages (20)
    sv.DESIGNS["70b"][f"spd16-fp8-{_t}"] = dict(placement="sram+hbm-kv", sram_gib=1.0, kv="native", pp_mb=16, link=_L, **FP8)
    sv.DESIGNS["70b"][f"hyb20-fp8-{_t}"] = dict(placement="hyb-hbm1", sram_gib=1.0, kv="native", pp_mb=20, link=_L, **FP8)
    sv.DESIGNS["8b"][f"spd-fp8-{_t}"] = dict(placement="sram+hbm-kv", sram_gib=1.0, kv="native", pp_mb=4, link=_L, **FP8)
    sv.DESIGNS["8b"][f"hyb-fp8-{_t}"] = dict(placement="hyb-hbm1", sram_gib=1.0, kv="native", pp_mb=2, link=_L, **FP8)
    sv.DESIGNS["8b"][f"cap8-fp8-{_t}"] = dict(placement="hbm-4", sram_gib=0.0, kv="native", link=_L, **FP8)
    # the 70B capacity-first FP8 reference at the same link: INV-51's job (three chips)
    sv.DESIGNS["70b"].setdefault(f"cap-fp8-{_t}", dict(placement="hbm-4", sram_gib=0.0, kv="native", tp_force=3, link=_L, **FP8))

for _lv in ("middle", "high"):          # INV-49's BF16 designs (their brackets are read from inv49_brackets.jsonl), for the report and the 16-bit comparison
    for _size in ("70b", "8b"):
        for _b in ("capacity", "speed", "hyb-hbm1"):
            sv.DESIGNS[_size][f"{_b}-{TAG[_lv]}"] = dict(sv.DESIGNS[_size][_b], link=link_at("nvlink5", _lv))

C70, C8 = h.C70, h.C8
CODING, MEAS, REA = C70[h.CODING[0]], h.PRESET_CELLS[0], C70[h.CELLS70[2]]
C90 = C70[h.CODING[1]]
E8 = C8[h.CELLS8[0]]
MID, HI = "middle", "high"


def dn(base: str, lv: str) -> str:
    return f"{base}-{TAG[lv]}"


def stage_tasks(stage: int) -> list[tuple]:
    """Stages in priority order: 1 70B coding 2% seed 1 at middle and high; 2 measured preset, 90% tool share, reasoning at middle; 3 8B coding at middle and high (with the 8B FP8
    capacity-first reference); 4 seeds 2 and 3 of the coding cell at middle; 5 the other cells at high (with the 70B reference at high); 6 seeds 2 and 3 at high."""
    D = ("spd-fp8", "hyb-fp8")
    out = []
    if stage == 1:
        out += [(CODING, 1, dn(d, lv)) for lv in (MID, HI) for d in D]
    elif stage == 2:
        out += [(c, 1, dn(d, MID)) for c in (MEAS, C90, REA) for d in D]
    elif stage == 3:
        out += [(E8, 1, dn(d, lv)) for lv in (MID, HI) for d in D + ("cap8-fp8",)]
    elif stage == 4:
        out += [(CODING, sd, dn(d, MID)) for sd in (2, 3) for d in D]
    elif stage == 5:
        out += [(c, 1, dn(d, HI)) for c in (MEAS, C90, REA) for d in D + ("cap-fp8",)]
    elif stage == 6:
        out += [(CODING, sd, dn(d, HI)) for sd in (2, 3) for d in D]
    elif stage == 7:
        out += [(c, 1, dn(d, MID)) for c in (CODING, MEAS) for d in ("spd16-fp8", "hyb20-fp8")]
    return out


BIND = HERE / "inv52_binding.jsonl"


def bind_tasks() -> list[tuple]:
    """INV-25's doubling test at the first failing count of selected brackets (memory capacity, memory bandwidth, compute, and a no-link-latency run), as INV-51."""
    out = [(c, 1, dn(d, MID)) for c in (CODING, C90, MEAS, REA) for d in ("spd-fp8", "hyb-fp8")]
    out += [(CODING, 1, dn(d, HI)) for d in ("spd-fp8", "hyb-fp8")] + [(E8, 1, dn(d, MID)) for d in ("spd-fp8", "hyb-fp8")]
    return out


def bind_one(arg: tuple) -> dict:
    import capacity_bisect as cb
    import reference_bottlenecks as rb  # noqa: F401  (installs the ``cf`` counterfactual in ``build_cfg``)
    from dataclasses import replace
    import disagg_sim.hardware as hw
    cell, seed, design = arg
    b = h.load_done(h.BRACKETS)[cm.task_key(cell, seed, design)]
    cache = h.make_cache()
    run = cm.Runner(cache, True, path=h.CACHE)
    src = cm.src_of(cache, cell, seed)
    base = __import__("probe_audit").base_of(cell, design, src, seed)
    hi = b["hi"]
    out = {"key": cm.task_key(cell, seed, design), "hi": hi, "slo": {}}
    out["slo"]["base"] = run(cb.probe_job(base, hi)).get("slo_attainment")
    for c in ("kvcap", "bw", "flops"):
        out["slo"][c] = run(dict(cb.probe_job(base, hi), cf=c)).get("slo_attainment")
    lk = base.get("link") or "nvlink5"
    nl = "nolink:" + lk
    if nl not in hw.LINKS:
        hw.LINKS[nl] = replace(hw.LINKS[lk], latency=1e-9)
    out["slo"]["link"] = run(cb.probe_job(dict(base, link=nl), hi)).get("slo_attainment")
    cm._append(BIND, out)
    return out


def run_bind(plan: bool, workers: int) -> None:
    done = {json.loads(l)["key"] for l in BIND.read_text().splitlines() if l.strip()} if BIND.exists() else set()
    bk = h.load_done(h.BRACKETS)
    todo = [t for t in bind_tasks() if cm.task_key(*t) not in done and cm.task_key(*t) in bk]
    h.say(f"binding: {len(todo)} to run")
    if plan:
        for t in todo:
            print(cm.task_key(*t))
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(bind_one, t) for t in todo]):
            try:
                r = f.result()
                h.say(f"binding {r['key']}: {r['slo']}")
            except Exception as e:  # noqa: BLE001
                h.say(f"ERROR binding: {e!r}")


def load_ref() -> dict:
    return {**h.load_done(INV49), **h.load_done(INV51)}


def run_all(plan: bool, stage: int, workers: int) -> None:
    done = h.load_done(h.BRACKETS)
    ref = load_ref()
    todo = [t for t in stage_tasks(stage) if cm.task_key(*t) not in done and not (cm.task_key(*t) in ref and ref[cm.task_key(*t)].get("usd_per_task") is not None)]
    h.say(f"stage {stage}: {len(stage_tasks(stage))} brackets, {len(todo)} to run, {workers} workers")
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
                h.say(f"ERROR {c[0]} seed {seed} {d}: {e!r}")
                continue
            n += 1
            h.say(f"{c[0]} seed {seed} {d}: {r['status']} lo {r['lo']} hi {r['hi']}, ${r.get('usd_per_task') or 0:.4f} a task, {r['seconds']:.0f} s [{n} of {len(todo)}]")


def sizing() -> dict:
    """Chips a copy by the simulator's own rules, BF16 and FP8, for the designs of this study."""
    from dataclasses import replace
    out = {}
    for mk in ("llama3-70b", "llama3-8b"):
        m = mh.MODELS[mk]
        for fmt, mm in (("bf16", m), ("fp8", replace(m, weight_bytes=1.0))):
            s = mh.choose_chips(mm, "sram+hbm-kv", 1.0)
            y = mh.choose_chips_hybrid(mm, "hyb-hbm1", 1.0)
            out[f"{mk}|{fmt}"] = {"speed": dict(tp=s[0], pp=s[1], chips=s[0] * s[1]), "hybrid": dict(tp=y[0], pp=y[1], chips=y[0] * y[1])}
    return out


def report() -> None:
    done = {**load_ref(), **h.load_done(h.BRACKETS)}
    rows = []
    keep = {"capacity", "cap-fp8", "speed", "hyb-hbm1", "spd-fp8", "hyb-fp8", "cap8-fp8", "spd16-fp8", "hyb20-fp8"}
    for r in done.values():
        base, lv = r["design"].rsplit("-", 1)
        if base not in keep or lv not in ("mid", "hi") or r["cell"] not in {c[0] for c in (CODING, MEAS, REA, C90, E8)}:
            continue
        d = sv.DESIGNS[r["size"]].get(r["design"])
        if d is not None and "link" in d:
            rows.append(dict(r, placement=d["placement"], sram_gib=d["sram_gib"], tp_force=d.get("tp_force"), fp8=bool(d.get("weights_fp8")),
                             rule_usd_per_hour=mh.usd_per_hour(d["placement"], d["sram_gib"]), step_us=hw_link_us(d["link"])))
        else:                       # an INV-49 or INV-51 reference row, kept as run (its own record carries placement, the rule price and the precision)
            rows.append(dict(r, fp8=bool(r.get("fp8", False))))
    out = {"meta": {"levels_us_per_step": {k: dict(zip(LINK_LEVELS, v)) for k, v in LINK_LATENCY_US.items()}, "class": "scale-up-switch", "sizing": sizing()}, "rows": rows}
    h.OUT.write_text(json.dumps(clean(out), indent=1, sort_keys=True) + "\n")
    print(len(rows), "rows ->", h.OUT)


def hw_link_us(key: str) -> float:
    import disagg_sim.hardware as hw
    return hw.LINKS[key].latency * 1e6


if __name__ == "__main__":
    a = sys.argv[1:]
    stg = int(a[a.index("--stage") + 1]) if "--stage" in a else 1
    wk = int(a[a.index("--workers") + 1]) if "--workers" in a else 2
    if "--bind" in a:
        run_bind("--plan" in a, min(wk, 2))
    elif "--sizing" in a:
        print(json.dumps(sizing(), indent=1))
    elif "--report" in a:
        report()
    else:
        run_all("--plan" in a, stg, min(wk, 2))
