"""INV-54: 4-bit weights with the 8-bit KV cache, on INV-52's like-for-like set, at the evidenced link latency per ring step (middle, 0.4 us).

    python examples/inv54_4bit_weights.py --plan [--stage N] [--cap cap1|cap2|cap3] | --run [--stage N] [--cap ..] [--workers 2] | --sizing | --report | --bind

Same job identity, cells and bracketing probe as ``inv52_sram_fp8.py``. Weights are block-scaled 4-bit floating point (``weights_fp4`` for the chip count and ``weight_fmt`` fp4
for the simulation: ``QUANT_FORMATS["fp4"]`` = 0.53125 bytes a weight, 4.25 bits, one 8-bit scale per 32 values; FP4 matmul units at ``fp4_x`` times the BF16 rate, default 4.0,
twice the FP8 rate). The KV cache is FP8 in every job (the primary stack's ``kv-fp8`` lever): ``check_precision`` builds each design's simulation and reads ``model.kv_bytes`` and
``model.weight_bytes`` from it. Designs: ``spd`` speed-first (1 GiB SRAM a chip, KV in HBM; 48 chips a copy at 70B, 5 at 8B; micro-batches 2.5x the 8 stages as INV-47), ``hyb`` hybrid
(INV-48's rule, 48 and 5; micro-batches = stages), ``cap1`` / ``cap2`` / ``cap3`` capacity-first on 1, 2, 3 four-stack HBM3e chips (INV-51 used 3 at FP8; the capacity rule now gives 1),
``lp8`` 16 chips of 8-channel LPDDR5X (INV-51's design). Suffix ``d`` on the format (``fp4d``) is the derated gain: FP4 matmul at the FP8 rate (``fp4_x`` 2.0) and weight traffic charged
at 1/1.4 of the 8-bit bytes (``weight_read_scale``), the practitioner's 1.4x a precision step in decode speed; residency and chip counts are the true 4.25 bits. Own caches; earlier INVs'
read-only. Run under ``systemd-run --user --scope -p MemoryMax=6G nice -n 15``, at most 2 workers.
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
from disagg_sim.hardware import LINK_LATENCY_US, LINK_LEVELS, QUANT_FORMATS, link_at  # noqa: E402

h.CACHE = HERE / "inv54_cache.jsonl"
h.BRACKETS = HERE / "inv54_brackets.jsonl"
h.OUT = HERE / "inv54_4bit_weights.json"
h.PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv54.log")
h.READ_ONLY = h.READ_ONLY + ["inv48_hybrid_cache.jsonl", "inv49_cache.jsonl", "inv51_cache.jsonl", "inv52_cache.jsonl"]
INV49, INV51, INV52 = HERE / "inv49_brackets.jsonl", HERE / "inv51_brackets.jsonl", HERE / "inv52_brackets.jsonl"
FP4 = dict(weights_fp4=True, weight_fmt="fp4")
DERATE = 1.4                                                    # practitioners' decode-speed gain per precision step
FP4D = dict(FP4, fp4_x=2.0, weight_read_scale=(1.0 / DERATE) / QUANT_FORMATS["fp4"])
_L = link_at("nvlink5", "middle")
for _tag, _f in (("fp4", FP4), ("fp4d", FP4D)):
    sv.DESIGNS["70b"][f"spd-{_tag}-mid"] = dict(placement="sram+hbm-kv", sram_gib=1.0, kv="native", pp_mb=20, link=_L, **_f)
    sv.DESIGNS["70b"][f"hyb-{_tag}-mid"] = dict(placement="hyb-hbm1", sram_gib=1.0, kv="native", pp_mb=8, link=_L, **_f)
    for _n in (1, 2, 3):
        sv.DESIGNS["70b"][f"cap{_n}-{_tag}-mid"] = dict(placement="hbm-4", sram_gib=0.0, kv="native", tp_force=_n, link=_L, **_f)
    sv.DESIGNS["70b"][f"lp8-{_tag}-mid"] = dict(placement="lp8", sram_gib=0.0, kv="native", tp_force=16, link=_L, **_f)
    sv.DESIGNS["8b"][f"spd-{_tag}-mid"] = dict(placement="sram+hbm-kv", sram_gib=1.0, kv="native", pp_mb=1, link=_L, **_f)
    sv.DESIGNS["8b"][f"hyb-{_tag}-mid"] = dict(placement="hyb-hbm1", sram_gib=1.0, kv="native", pp_mb=1, link=_L, **_f)
    sv.DESIGNS["8b"][f"cap1-{_tag}-mid"] = dict(placement="hbm-4", sram_gib=0.0, kv="native", link=_L, **_f)

C70, C8 = h.C70, h.C8
CODING, MEAS, REA = C70[h.CODING[0]], h.PRESET_CELLS[0], C70[h.CELLS70[2]]
C90 = C70[h.CODING[1]]
E8 = C8[h.CELLS8[0]]
ALL_CELLS = (CODING, MEAS, REA, C90, E8)


def stage_tasks(stage: int, cap: str = "cap1") -> list[tuple]:
    """Stages in priority order: 1 70B coding 2% seed 1, speed-first, hybrid, LPDDR5X x16 and capacity-first on 1, 2 and 3 chips; 2 the measured preset, 90% tool share and reasoning
    (seed 1; capacity-first on ``cap`` chips, the cheapest of stage 1); 3 8B coding (speed-first, hybrid, capacity-first); 4 seeds 2 and 3 of the coding cell; 5 the derated gain, coding
    cell seed 1; 6 derated gain, one more cell (90% tool share) and the one-chip count's neighbours at 8B are not run."""
    D = ("spd-fp4-mid", "hyb-fp4-mid", "lp8-fp4-mid")
    out = []
    if stage == 1:
        out += [(CODING, 1, d) for d in D + tuple(f"cap{n}-fp4-mid" for n in (1, 2, 3))]
    elif stage == 2:
        out += [(c, 1, d) for c in (MEAS, C90, REA) for d in D + (f"{cap}-fp4-mid",)]
    elif stage == 3:
        out += [(E8, 1, d) for d in ("spd-fp4-mid", "hyb-fp4-mid", "cap1-fp4-mid")]
    elif stage == 4:
        out += [(CODING, sd, d) for sd in (2, 3) for d in D + (f"{cap}-fp4-mid",)]
    elif stage == 5:
        out += [(CODING, 1, d.replace("fp4", "fp4d")) for d in D + (f"{cap}-fp4-mid",)]
    elif stage == 6:
        out += [(C90, 1, d.replace("fp4", "fp4d")) for d in D + (f"{cap}-fp4-mid",)]
    elif stage == 7:      # the capacity-first reference in each cell is the cheapest of 1, 2 and 3 chips: the other counts in the other 70B cells
        out += [(c, 1, f"cap{n}-fp4-mid") for c in (MEAS, C90, REA) for n in (1, 2, 3)]
    return out


BIND = HERE / "inv54_binding.jsonl"


def bind_tasks(cap: str = "cap1") -> list[tuple]:
    """INV-25's doubling test at the first failing count (memory capacity, memory bandwidth, compute, no link latency) for the 4-bit SRAM designs and the capacity-first reference, coding cell."""
    return [(CODING, 1, d) for d in ("spd-fp4-mid", "hyb-fp4-mid", f"{cap}-fp4-mid")] + [(C90, 1, d) for d in ("spd-fp4-mid", "hyb-fp4-mid")]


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


def run_bind(plan: bool, workers: int, cap: str) -> None:
    done = {json.loads(l)["key"] for l in BIND.read_text().splitlines() if l.strip()} if BIND.exists() else set()
    bk = h.load_done(h.BRACKETS)
    todo = [t for t in bind_tasks(cap) if cm.task_key(*t) not in done and cm.task_key(*t) in bk]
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
    return {**h.load_done(INV49), **h.load_done(INV51), **h.load_done(INV52)}


def run_all(plan: bool, stage: int, workers: int, cap: str) -> None:
    done = h.load_done(h.BRACKETS)
    todo = [t for t in stage_tasks(stage, cap) if cm.task_key(*t) not in done]
    h.say(f"stage {stage}: {len(stage_tasks(stage, cap))} brackets, {len(todo)} to run, {workers} workers")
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
    """Chips a copy by the simulator's own rules, 8-bit and 4-bit weights (the 4-bit job's chips are those of ``build_cfg``)."""
    from dataclasses import replace
    out = {}
    for mk in ("llama3-70b", "llama3-8b"):
        m = mh.MODELS[mk]
        for fmt, mm in (("fp8", replace(m, weight_bytes=1.0)), ("fp4", replace(m, weight_bytes=QUANT_FORMATS["fp4"]))):
            s = mh.choose_chips(mm, "sram+hbm-kv", 1.0)
            y = mh.choose_chips_hybrid(mm, "hyb-hbm1", 1.0)
            c = mh.choose_chips(mm, "hbm-4", 0.0)
            out[f"{mk}|{fmt}"] = {"speed": dict(tp=s[0], pp=s[1], chips=s[0] * s[1]), "hybrid": dict(tp=y[0], pp=y[1], chips=y[0] * y[1]),
                                  "capacity_rule": dict(tp=c[0], pp=c[1], chips=c[0] * c[1]), "weights_gb": round(mm.weight_bytes_total / 1e9, 1)}
    return out


def check_precision() -> dict:
    """Build every 4-bit design's simulation (not the defaults: ``build_cfg`` then ``Simulation``) and read what it will use."""
    from disagg_sim.sim import Simulation
    out = {}
    cell = {"70b": CODING, "8b": E8}
    for size in ("70b", "8b"):
        for d in sv.DESIGNS[size]:
            if "-fp4" not in d:
                continue
            src = {"point": {"t": cell[size][2], "wait_ms": 4000.0}}
            job = sv.job_for(size, d, src, "light")
            cfg, info = mh.build_cfg(job)
            sim = Simulation(cfg, [])
            m = sim.cfg.model
            out[f"{size}|{d}"] = {"weight_bytes": m.weight_bytes, "kv_bytes": m.kv_bytes, "weight_read_scale": m.weight_read_scale, "weight_format": sim.cfg.weight_format,
                                  "kv_format": sim.cfg.kv_format, "compute_format": sim.cfg.compute_format, "compute_speedup": sim.cost_for("colocated").compute_speedup, "chips": info["chips_per_instance"],
                                  "tp": info["tp"], "pp": info["pp"]}
    return out


def report() -> None:
    done = {**load_ref(), **h.load_done(h.BRACKETS)}
    rows = []
    for r in done.values():
        base, lv = r["design"].rsplit("-", 1)
        if lv not in ("mid",) or r["cell"] not in {c[0] for c in ALL_CELLS}:
            continue
        d = sv.DESIGNS[r["size"]].get(r["design"])
        if d is not None and "-fp4" in r["design"]:
            rows.append(dict(r, placement=d["placement"], sram_gib=d["sram_gib"], tp_force=d.get("tp_force"), fp4=True, derated="fp4d" in r["design"],
                             rule_usd_per_hour=mh.usd_per_hour(d["placement"], d["sram_gib"])))
    out = {"meta": {"levels_us_per_step": {k: dict(zip(LINK_LEVELS, v)) for k, v in LINK_LATENCY_US.items()}, "class": "scale-up-switch", "sizing": sizing(),
                    "precision_check": check_precision(), "derate_gain_per_step": DERATE, "quant_formats": {k: QUANT_FORMATS[k] for k in ("bf16", "fp8", "fp4")}}, "rows": rows}
    h.OUT.write_text(json.dumps(clean(out), indent=1, sort_keys=True) + "\n")
    print(len(rows), "rows ->", h.OUT)


if __name__ == "__main__":
    a = sys.argv[1:]
    stg = int(a[a.index("--stage") + 1]) if "--stage" in a else 1
    wk = int(a[a.index("--workers") + 1]) if "--workers" in a else 2
    cp = a[a.index("--cap") + 1] if "--cap" in a else "cap1"
    if "--bind" in a:
        run_bind("--plan" in a, min(wk, 2), cp)
    elif "--sizing" in a:
        print(json.dumps(sizing(), indent=1))
    elif "--check" in a:
        print(json.dumps(check_precision(), indent=1))
    elif "--report" in a:
        report()
    else:
        run_all("--plan" in a, stg, min(wk, 2), cp)
