"""INV-51: many chips with the weights and the KV cache both in external DRAM (LPDDR5X), at the evidenced link latency per ring step (``hardware.LINK_LATENCY_US``).

    python examples/inv51_multichip_dram.py --plan [--stage N] | --run [--stage N] [--workers 2] | --report

Same job identity, cells and bracketing probe as ``inv49_link_default.py`` / ``inv48_hybrid.py``. Designs (weights FP8 at 70B, BF16 at 8B, KV kept in place on the chip's DRAM):
``lp4-n8`` is LPDDR5X with 4 channels (128 GB, 0.61 TB/s a chip) over 8 chips as one tensor-parallel group; ``lp8-n16`` the 8-channel chip (256 GB, 1.23 TB/s) over 16;
``lp8-t4p4`` 16 chips as 4 pipeline stages of 4 tensor-parallel chips (opt-in ``pp_force``, microbatches = stages). References: ``capacity`` (INV-40, BF16, four HBM3e stacks,
3 chips), ``cap-fp8`` (the same chips with FP8 weights), ``b200`` and ``b200-fp8`` (KV parked in host memory as INV-25). Every design carries the link at low / middle / high
(suffix lo / mid / hi). GDDR7 has no preset in the simulator and none is invented. Seed 1 unless a stage says otherwise. Own caches. Run under
``systemd-run --user --scope -p MemoryMax=6G nice -n 15``, at most 2 workers.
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
import memory_hierarchy as mh  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import clean  # noqa: E402
from disagg_sim.hardware import LINK_LATENCY_US, LINK_LEVELS, link_at  # noqa: E402

h.CACHE = HERE / "inv51_cache.jsonl"
h.BRACKETS = HERE / "inv51_brackets.jsonl"
h.OUT = HERE / "inv51_multichip_dram.json"
h.PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv51.log")
h.READ_ONLY = h.READ_ONLY + ["inv48_hybrid_cache.jsonl", "inv49_cache.jsonl"]
INV49 = HERE / "inv49_brackets.jsonl"
TAG = {"low": "lo", "middle": "mid", "high": "hi", "legacy": "5us"}
LEVELS4 = LINK_LEVELS + ("legacy",)
FP8 = dict(weights_fp8=True, weight_fmt="fp8")
# 70B: (name, placement, tensor chips, pipeline stages)
LP70 = []
for _pl in ("lp8", "lp4"):
    for _n in (4, 8, 16, 32):
        LP70.append((f"{_pl}-n{_n}", _pl, _n, 1))
    LP70 += [(f"{_pl}-t4p4", _pl, 4, 4), (f"{_pl}-t8p4", _pl, 8, 4)]
LP8B = [(f"{pl}-n{n}", pl, n, 1) for pl in ("lp8", "lp4") for n in (1, 2, 4)]
REFS = ("capacity", "cap-fp8", "b200", "b200-fp8")


def _L(lv: str) -> str:
    return "nvlink5" if lv == "legacy" else link_at("nvlink5", lv)


def _lp(placement: str, tp: int, pp: int, size: str, lv: str) -> dict:
    d = dict(placement=placement, sram_gib=0.0, kv="native", tp_force=tp, link=_L(lv))
    if size == "70b":
        d.update(FP8)
    if pp > 1:
        d.update(pp_force=pp, pp_mb=pp)
    return d


GD70 = [(f"gd-n{n}", "gddr6", n, 1) for n in (8, 16, 32)]
for _lv in LINK_LEVELS:        # the GDDR6 many-chip design: Ethernet chip to chip at the Ethernet class value (INV-49), 190 MB of SRAM a chip (``sram_gib`` 0.177)
    for _name, _pl, _tp, _pp in GD70:
        sv.DESIGNS["70b"][f"{_name}-{TAG[_lv]}"] = dict(placement=_pl, sram_gib=0.177, kv="native", tp_force=_tp, link=link_at("eth-mesh", _lv, "ethernet-scale-up"), **FP8)
for _lv in LEVELS4:
    _t = TAG[_lv]
    for _size, _set in (("70b", LP70), ("8b", LP8B)):
        for _name, _pl, _tp, _pp in _set:
            sv.DESIGNS[_size][f"{_name}-{_t}"] = _lp(_pl, _tp, _pp, _size, _lv)
        L = _L(_lv)
        sv.DESIGNS[_size][f"capacity-{_t}"] = dict(sv.DESIGNS[_size]["capacity"], link=L)          # INV-49's design, same job as its brackets
        for _b in ("speed", "hyb-hbm1"):          # INV-49's SRAM-weights designs, for the report only (their brackets are read from inv49_brackets.jsonl)
            sv.DESIGNS[_size][f"{_b}-{_t}"] = dict(sv.DESIGNS[_size][_b], link=L)
        sv.DESIGNS[_size][f"b200-{_t}"] = dict(placement="b200", sram_gib=0.0, kv="park-host", link=L)
    sv.DESIGNS["70b"][f"cap-fp8-{_t}"] = dict(placement="hbm-4", sram_gib=0.0, kv="native", tp_force=3, link=_L(_lv), **FP8)
    sv.DESIGNS["70b"][f"b200-fp8-{_t}"] = dict(placement="b200", sram_gib=0.0, kv="park-host", tp_force=2, link=_L(_lv), **FP8)

C70, C8 = h.C70, h.C8
CODING, MEAS, REA = C70[h.CODING[0]], h.PRESET_CELLS[0], C70[h.CELLS70[2]]
C90 = C70[h.CODING[1]]
E8 = C8[h.CELLS8[0]]
CORE70 = ("lp8-n4", "lp8-n8", "lp8-n16", "lp8-t4p4", "lp4-n8", "lp4-n16", "lp4-t4p4")


def dn(base: str, lv: str) -> str:
    return f"{base}-{TAG[lv]}"


def stage_tasks(stage: int) -> list[tuple]:
    """Stages, in priority order (the time allowed cuts the later ones): 1 the 70B coding 2% cell at the middle value, seed 1, every design and reference;
    2 the measured preset and the reasoning cell, core designs and references, middle; 3 the coding cell at low and high; 4 the 90% tool share cell, middle;
    5 8B coding at 1, 2, 4 chips (middle and references); 6 seeds 2 and 3 of the coding cell at the middle value (core designs and references);
    7 the other cells at low and high for the core designs; 8 the remaining designs in the other cells."""
    m = "middle"
    allm = [dn(n[0], m) for n in LP70]
    refs = lambda lv, sz="70b": [dn(r, lv) for r in REFS if sz == "70b" or r in ("capacity", "b200")]
    core = lambda lv: [dn(n, lv) for n in CORE70]
    out = []
    if stage == 1:
        out += [(CODING, 1, d) for d in refs(m) + allm]
    elif stage == 2:
        out += [(c, 1, d) for c in (MEAS, REA) for d in refs(m) + core(m)]
    elif stage == 3:
        out += [(CODING, 1, d) for lv in ("low", "high") for d in refs(lv) + core(lv)]
    elif stage == 4:
        out += [(C90, 1, d) for d in refs(m) + core(m)]
    elif stage == 5:
        out += [(E8, 1, d) for d in refs(m, "8b") + [dn(n[0], m) for n in LP8B]]
    elif stage == 6:
        out += [(CODING, sd, d) for sd in (2, 3) for d in refs(m) + core(m)]
    elif stage == 7:
        out += [(c, 1, d) for c in (MEAS, REA, C90) for lv in ("low", "high") for d in refs(lv) + core(lv)]
    elif stage == 10:      # the GDDR6 many-chip design: 8, 16, 32 chips in the coding (three link values), reasoning and measured cells
        out += [(CODING, 1, dn(n[0], lv)) for lv in ("middle", "low", "high") for n in GD70]
        out += [(c, 1, dn(n[0], "middle")) for c in (REA, MEAS, C90) for n in GD70]
    elif stage == 9:
        out += [(CODING, 1, d) for d in refs("legacy") + core("legacy")] + [(MEAS, 1, d) for d in refs("legacy") + core("legacy")]
    elif stage == 8:
        out += [(c, 1, d) for c in (MEAS, REA, C90) for d in allm if d not in core(m)]
        out += [(E8, 1, d) for lv in ("low", "high") for d in [dn(n[0], lv) for n in LP8B] + refs(lv, "8b")]
    return out


BIND = Path(__file__).resolve().parent / "inv51_binding.jsonl"


def bind_tasks() -> list[tuple]:
    """INV-25's doubling test at the first failing count (``hi``) of selected brackets, plus a no-link-latency counterfactual: memory capacity, memory bandwidth, compute and
    link latency set to 0. (cell, seed, design) at the middle and high link values."""
    out = []
    for lv in ("middle", "high"):
        for d in ("lp8-n8", "lp8-n16", "lp8-n32", "lp4-n8", "lp8-t4p4", "lp4-n16"):
            out.append((CODING, 1, dn(d, lv)))
    for d in ("lp8-n4", "lp8-n8", "lp4-n8", "lp8-n16"):
        out.append((C90, 1, dn(d, "middle")))
    out += [(MEAS, 1, dn(d, "middle")) for d in ("lp8-n8", "lp8-n16", "lp4-n8")]
    out += [(CODING, 1, dn(d, "middle")) for d in ("capacity", "cap-fp8", "b200-fp8", "gd-n16", "gd-n32")] + [(MEAS, 1, dn("gd-n32", "middle"))]
    return out


def bind_one(arg: tuple) -> dict:
    import capacity_bisect as cb
    import reference_bottlenecks as rb  # noqa: F401  (installs the ``cf`` counterfactual in ``build_cfg``)
    from agentic import job_id
    from dataclasses import replace
    import disagg_sim.hardware as hw
    cell, seed, design = arg
    done = h.load_done(h.BRACKETS)
    b = done.get(cm.task_key(cell, seed, design)) or load_inv49().get(cm.task_key(cell, seed, design))
    cache = h.make_cache()
    run = cm.Runner(cache, True, path=h.CACHE)
    src = cm.src_of(cache, cell, seed)
    base = __import__("probe_audit").base_of(cell, design, src, seed)
    hi = b["hi"]
    out = {"key": cm.task_key(cell, seed, design), "hi": hi, "slo": {}}
    r0 = run(cb.probe_job(base, hi))
    out["slo"]["base"] = r0.get("slo_attainment")
    for c in ("kvcap", "bw", "flops"):
        r = run(dict(cb.probe_job(base, hi), cf=c))
        out["slo"][c] = r.get("slo_attainment")
    lk = base.get("link") or "nvlink5"
    nl = "nolink:" + lk
    if nl not in hw.LINKS:
        hw.LINKS[nl] = replace(hw.LINKS[lk], latency=1e-9)
    r = run(cb.probe_job(dict(base, link=nl), hi))
    out["slo"]["link"] = r.get("slo_attainment")
    cm._append(BIND, out)
    return out


def run_bind(plan: bool, workers: int) -> None:
    done = {json.loads(l)["key"] for l in BIND.read_text().splitlines() if l.strip()} if BIND.exists() else set()
    d49 = load_inv49()
    todo = [t for t in bind_tasks() if cm.task_key(*t) not in done and (cm.task_key(*t) in h.load_done(h.BRACKETS) or cm.task_key(*t) in d49)]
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


def load_inv49() -> dict:
    return h.load_done(INV49)


def run_all(plan: bool, stage: int, workers: int) -> None:
    done = h.load_done(h.BRACKETS)
    d49 = load_inv49()
    todo = [t for t in stage_tasks(stage) if cm.task_key(*t) not in done and not (cm.task_key(*t) in d49 and d49[cm.task_key(*t)].get("usd_per_task") is not None)]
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


def report() -> None:
    done = {**load_inv49(), **h.load_done(h.BRACKETS)}
    rows = []
    for r in done.values():
        if r["design"] not in sv.DESIGNS[r["size"]]:
            continue
        d = sv.DESIGNS[r["size"]][r["design"]]
        if "link" not in d:
            continue
        rows.append(dict(r, placement=d["placement"], sram_gib=d["sram_gib"], tp_force=d.get("tp_force"), pp_force=d.get("pp_force"), fp8=bool(d.get("weights_fp8")),
                         rule_usd_per_hour=mh.usd_per_hour(d["placement"], d["sram_gib"]), step_us=hw_link_us(d["link"])))
    mem = {p: dict(mem_gb=mh.make_device(p, 0.0).mem_capacity / 1e9, bw_tb_s=mh.make_device(p, 0.0).mem_bw / 1e12) for p in ("lp4", "lp8", "hbm-4")}
    for p in ("gddr6",):
        mem[p] = dict(mem_gb=mh.make_device(p, 0.177).mem_capacity / 1e9, bw_tb_s=mh.make_device(p, 0.177).mem_bw / 1e12, area_mm2=mh.area_mm2(p, 0.177), extra_phy_mm2=mh.extra_phy_mm2(p),
                      rule_usd_per_hour=mh.usd_per_hour(p, 0.177), sram_mb=mh.make_device(p, 0.177).sram_bytes / 1e6)
    mem["sram-only-0.177"] = dict(area_mm2=mh.area_mm2("sram-only", 0.177), rule_usd_per_hour=mh.usd_per_hour("sram-only", 0.177), sram_mb=0.177 * 1073.7)
    mem["speed-first-chip"] = dict(rule_usd_per_hour=mh.usd_per_hour("sram+hbm-kv", 1.0))
    out = {"meta": {"levels_us_per_step": {k: dict(zip(LINK_LEVELS, v)) for k, v in LINK_LATENCY_US.items()}, "class": "scale-up-switch", "chips": mem}, "rows": rows}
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
    elif "--report" in a:
        report()
    else:
        run_all("--plan" in a, stg, min(wk, 2))
