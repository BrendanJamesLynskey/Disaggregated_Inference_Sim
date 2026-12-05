"""Capacity-first chips without HBM (brief INV-26, RQ-19): LPDDR5X-only, DDR5-only and a small SRAM in front of LPDDR5X, against the
four-HBM3e-stack capacity-first chip, the speed-first chip and the best GPU.

    python examples/memory_without_hbm.py --plan              # the cells, what is done
    python examples/memory_without_hbm.py --wait              # the brackets -> memory_without_hbm_cache.jsonl, _brackets.jsonl
    python examples/memory_without_hbm.py --report            # examples/memory_without_hbm.json from the caches, no simulation

Run it only while the machine has room (load under 6, more than 12 GB available; ``--wait`` polls) and under
``systemd-run --user --scope -p MemoryMax=6G nice -n 15``; at most 2 workers.

Method. Rung R4 (the system-level simulator; nothing measured on hardware). Every cell is INV-20's: the chip's capacity is INV-19's
bracketing probe (``capacity_bisect``: the largest burst of sessions in which 90% of model calls meet the preset's TTFT and TPOT targets,
a measured run on each side, no utilisation-law factor), seed 1, INV-06's software stack, KV kept in place (``kv = native``, as INV-20's
capacity-first chip). Workloads: ``interactive`` (``agent-measured``) and ``public`` (``agent-public``). Models: Llama-3-70B and 8B (BF16
weights). The variants change only the memory of the chip (``memory_hierarchy.NOHBM``: the same 1,000 TFLOP/s logic die, scale-up link,
price rule and capacity rule); parameters and sources are in that module and in the JSON ``meta``. At the first burst that misses the
target (``hi``) one resource is doubled in a re-run (memory capacity, memory bandwidth, compute: INV-25's doubling test, through
``reference_bottlenecks``), and the doubling that regains the 90% target names the limit. The light-load run (12 sessions at 0.1 per
second) gives the task latency. Reference rows are not re-run when a bracket exists: INV-20's brackets (capacity-first and speed-first
chips, 70B) and INV-25's (H100 and B200 with the parked-KV stack).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import capacity_bisect as cb  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import reference_bottlenecks as rb  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import clean, job_id, load_cache  # noqa: E402

CACHE = HERE / "memory_without_hbm_cache.jsonl"
BRACKETS = HERE / "memory_without_hbm_brackets.jsonl"
OUT = HERE / "memory_without_hbm.json"
PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv26.log")
rb.CACHE, rb.BRACKETS, rb.PROGRESS = CACHE, BRACKETS, PROGRESS
rb.READ_ONLY = rb.READ_ONLY + ["corrected_map_cache.jsonl", "reference_bottlenecks_cache.jsonl", "agentic_cache.jsonl"]
WL = {"interactive": "agent-measured", "public": "agent-public"}
SIZES = ["70b", "8b"]
# design key -> job fields; the first five are INV-26's variants, hbm-4 is INV-20's capacity-first chip, speed is INV-20's speed-first chip
DESIGNS = {
    "lp2": dict(placement="lp2", sram_gib=0.0, kv="native"),
    "lp4": dict(placement="lp4", sram_gib=0.0, kv="native"),
    "lp8": dict(placement="lp8", sram_gib=0.0, kv="native"),
    "ddr5-8": dict(placement="ddr5-8", sram_gib=0.0, kv="native"),
    "lp4-sram": dict(placement="lp4-sram", sram_gib=1.0, kv="native"),
    "hbm-4": sv.DESIGNS["70b"]["capacity"],
}
SPEED = {"70b": sv.DESIGNS["70b"]["speed"], "8b": sv.DESIGNS["8b"]["speed"]}
ORDER = ["hbm-4", "lp4", "lp2", "lp8", "ddr5-8", "lp4-sram"]
VARIANTS = ["lp2", "lp4", "lp8", "ddr5-8", "lp4-sram"]
# More chips per instance than the capacity rule gives, to buy bandwidth (``tp_force``, opt-in): 70B at tensor-parallel 8; 8B at 2, 4 and 8.
FORCED = {"70b": (8,), "8b": (2, 4, 8)}
for _v in VARIANTS:
    for _tp in (2, 4, 8):
        DESIGNS[f"{_v}-tp{_tp}"] = dict(DESIGNS[_v], tp_force=_tp)
N_MAX = {"speed": 1280}


# Llama-3-70B with FP8 weights (``weights_fp8`` for the chip count and ``weight_fmt`` fp8 for the simulation: weights at 1 byte and FP8 compute, W8A8), the fairest attempt to make a no-HBM chip meet the 30 ms target:
# the two LPDDR variants with the most bandwidth per chip at tensor-parallel 8, the HBM capacity-first chip and the two GPUs (kv as INV-25), the
# last three at the chips the BF16 capacity rule gives them (3, 4 and 2 per instance: only the bytes read per token change).
FP8_70B = {"hbm-4-fp8": dict(DESIGNS["hbm-4"], weights_fp8=True, weight_fmt="fp8", tp_force=3), "lp4-tp8-fp8": dict(DESIGNS["lp4-tp8"], weights_fp8=True, weight_fmt="fp8"),
           "lp8-tp8-fp8": dict(DESIGNS["lp8-tp8"], weights_fp8=True, weight_fmt="fp8"),
           "h100-fp8": dict(placement="h100", sram_gib=0.0, kv="park-host", weights_fp8=True, weight_fmt="fp8", tp_force=4),
           "b200-fp8": dict(placement="b200", sram_gib=0.0, kv="park-host", weights_fp8=True, weight_fmt="fp8", tp_force=2)}
DESIGNS.update(FP8_70B)


def say(msg: str) -> None:
    with open(PROGRESS, "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


def design_fields(size: str, design: str) -> dict:
    return SPEED[size] if design == "speed" else DESIGNS[design]


def base_job(cache: dict, size: str, design: str, wl: str, kv: str = "native") -> dict:
    """The job without rate, n and stage; the same fields and order as ``speed_vs_capacity.job_for`` so INV-20's cached runs answer."""
    return dict(model=sv.MODEL_KEY[size], stack=mh.STACK, **design_fields(size, design), preset=WL[wl])


rb.base_job = base_job


def key_of(size: str, design: str, wl: str) -> str:
    return f"{size}|{design}|{wl}"


def slim(rec: dict | None) -> dict | None:
    """``reference_bottlenecks.slim`` plus the fields ``memory_hierarchy.score`` needs."""
    if rec is None:
        return None
    out = rb.slim(rec)
    out.update({k: rec[k] for k in ("dyn_j_ok", "static_j_ok", "kv_mean_frac", "tool_wait_frac") if k in rec})
    return out


def run_cell(arg: tuple) -> dict:
    size, design, wl, wait = arg
    cache = rb.make_cache()
    run = rb.Runner(cache, wait)
    base = base_job(cache, size, design, wl)
    t0 = time.time()
    light = run(dict(base, rate=sv.LIGHT_RATE, n=sv.LIGHT_N, stage=1))
    res = cb.bisect_capacity(run, base, n_max=N_MAX.get(design, 640))
    cf = {}
    if res["hi"] is not None:
        for c in ("kvcap", "bw", "flops"):
            cf[c] = slim(run(dict(cb.probe_job(base, res["hi"]), cf=c)))
    rec = {"key": key_of(size, design, wl), "size": size, "design": design, "workload": wl, "status": res["status"], "lo": res["lo"],
           "hi": res["hi"], "runs": res["runs"], "simulated": run.n_sim, "seconds": round(time.time() - t0, 1),
           "light": slim(light), "record": slim(res["record"]), "record_hi": slim(run.cache.get(job_id(cb.probe_job(base, res["hi"]))) if res["hi"] else None),
           "cf": cf}
    rb._append(BRACKETS, clean(rec))
    return rec


def load_brackets(path: Path = BRACKETS) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


def gpu_light(size: str, gpu: str, wl: str) -> dict:
    """The light-load run of INV-25's GPU cell (its stack and parked-KV policy), for the task latency."""
    return dict(model=sv.MODEL_KEY[size], stack=mh.STACK, placement=gpu, sram_gib=0.0, kv="park-host", preset=WL[wl], rate=sv.LIGHT_RATE,
                n=sv.LIGHT_N, stage=1)


def cells() -> list[tuple]:
    out = []
    for size in SIZES:
        for wl in WL:
            out += [(size, d, wl) for d in ORDER]
            out += [(size, f"{v}-tp{tp}", wl) for v in VARIANTS for tp in FORCED[size]]
    out += [("70b", d, wl) for d in FP8_70B for wl in WL]
    out += [("8b", "speed", wl) for wl in WL]
    return out


def main_run(workers: int, wait: bool, plan: bool) -> None:
    allc = cells()
    done = load_brackets()
    todo = [c for c in allc if key_of(*c) not in done]
    say(f"plan: {len(allc)} cells, {len(allc) - len(todo)} done, {len(todo)} to run, {workers} workers [0 of {len(todo)}]")
    if plan:
        for c in todo:
            print(c)
        return
    n = 0
    run = rb.Runner(rb.make_cache(), wait)
    for size in SIZES:
        for wl in WL:
            for g in ("h100", "b200"):
                run(gpu_light(size, g, wl))
    say("GPU light-load runs done (8)")
    with ProcessPoolExecutor(max_workers=min(workers, 2)) as ex:
        futs = {ex.submit(run_cell, (*c, wait)): c for c in todo}
        for f, c in futs.items():
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                say(f"ERROR {c}: {e!r}")
                continue
            n += 1
            say(f"cell {r['key']}: {r['status']} lo {r['lo']} hi {r['hi']}, {r['simulated']} runs, {r['seconds']:.0f} s [{n} of {len(todo)}]")


# ───────────────────────────────────────────────────────── report ──
def cost_of(rec: dict | None) -> dict | None:
    """Cost and sessions of a bracketed record (a slim or full run record): ``memory_hierarchy.score`` without extrapolation."""
    if not rec or "busy_frac" not in rec:
        return None
    full = dict(rec)
    for k in ("dev_s_all", "dyn_j_ok", "static_j_ok", "idle_w_total"):
        if k not in full:
            return None
    s = mh.score(full, extrapolate=False)
    return {"usd_per_task": s.get("usd_total") if s["meets_slo"] else None, "usd_capital": s.get("usd_capital"), "usd_energy": s.get("usd_energy"),
            "energy_kj": (s["energy_j"] / 1e3) if s.get("energy_j") == s.get("energy_j") and s.get("energy_j") is not None else None,
            "sessions_in_progress": rec["concurrent_sessions"], "sessions_per_chip": s.get("sessions_per_chip"), "price_per_hour": s["price_per_hour"],
            "devices": rec["devices"], "chips_per_instance": rec.get("chips_per_instance"), "kv_peak_frac": rec["kv_peak_frac"],
            "busy_frac": rec["busy_frac"], "slo_attainment": rec["slo_attainment"]}


def binding(b: dict) -> dict | None:
    """INV-25's doubling test: the doubling that gives the highest share of calls inside the target at the first missing count."""
    if not b.get("cf") or not b.get("record_hi"):
        return None
    base = b["record_hi"]["slo_attainment"]
    gains = {k: (v["slo_attainment"] if v and v.get("slo_attainment") is not None else None) for k, v in b["cf"].items()}
    names = {"kvcap": "memory capacity", "bw": "memory bandwidth", "flops": "compute"}
    ok = {k: g for k, g in gains.items() if g is not None}
    if not ok:
        return None
    best = max(ok, key=ok.get)
    regain = [names[k] for k, g in ok.items() if g >= mh.SLO_TARGET]
    gain = 100 * (ok[best] - base)
    return {"miss_slo": base, "with": {names[k]: g for k, g in gains.items()}, "named": names[best] if gain > 0 else None, "largest_gain_points": gain,
            "regain_target": regain}


def report() -> None:
    mine = load_brackets()
    cm = load_brackets(HERE / "corrected_map_brackets.jsonl")
    ref = load_brackets(HERE / "reference_bottlenecks_brackets.jsonl")
    cache = rb.make_cache()
    rows = []
    for size in SIZES:
        for wl in WL:
            for d in ORDER + [f"{v}-tp{tp}" for v in VARIANTS for tp in FORCED[size]] + (list(FP8_70B) if size == "70b" else []) + ["speed", "h100", "b200"]:
                r = {"size": size, "workload": wl, "design": d}
                b = mine.get(key_of(size, d, wl))
                if d in ("h100", "b200"):
                    g = ref.get(f"{size}|{d}|{wl}|park-host")
                    if g:
                        r.update(source="INV-25 bracket (parked-KV stack)", status=g["status"], lo=g["lo"], hi=g["hi"], cost=cost_of(g["record"]))
                        light = cache.get(job_id(gpu_light(size, d, wl)))
                        r["task_latency_p50_s"] = light.get("latency_p50") if light else None
                elif d == "speed" and size == "70b":
                    c = cm.get(f"70B `{WL[wl]}` preset|1|speed")
                    if c:
                        r.update(source="INV-20 bracket", status=c["status"], lo=c["lo"], hi=c["hi"],
                                 cost={"usd_per_task": c.get("usd_per_task"), "usd_capital": c.get("usd_capital"), "usd_energy": c.get("usd_energy"),
                                       "sessions_in_progress": c.get("sessions_in_progress"), "sessions_per_chip": c.get("sessions_per_chip"),
                                       "devices": c.get("devices"), "chips_per_instance": c.get("chips_per_instance")},
                                 task_latency_p50_s=c.get("light_latency_p50_s"))
                elif b:
                    r.update(source="INV-26 bracket", status=b["status"], lo=b["lo"], hi=b["hi"], runs=b["runs"], cost=cost_of(b["record"]),
                             task_latency_p50_s=(b.get("light") or {}).get("latency_p50"), light_tok_s_user=(b.get("light") or {}).get("tok_s_user_p50"), binding=binding(b))
                    if d == "hbm-4" and size == "70b":                       # INV-20's own bracket, for the check
                        c = cm.get(f"70B `{WL[wl]}` preset|1|capacity")
                        if c:
                            r["inv20_usd_per_task"] = c.get("usd_per_task")
                if "cost" in r:
                    rows.append(r)
    chips = {}
    for p in ORDER:
        f = DESIGNS[p]
        dev = mh.make_device(p, f["sram_gib"])
        row = dict(mem_gb=dev.mem_capacity / 1e9, bw_tb_s=dev.mem_bw / 1e12, pj_per_byte=dev.pj_per_byte, idle_w=dev.idle_w, tdp_w=dev.tdp_w,
                   sram_gib=f["sram_gib"], relative_cost=mh.relative_cost(p, f["sram_gib"]), usd_per_hour=mh.usd_per_hour(p, f["sram_gib"]),
                   area_mm2=mh.area_mm2(p, f["sram_gib"]))
        if p in mh.NOHBM:
            d = mh.nohbm_dram(p)
            row.update(units=d["units"], phy_mm2=d["phy_mm2"], extra_phy_mm2=mh.extra_phy_mm2(p), dram_rc=d["rc"])
        else:
            row.update(dram_rc=mh.dram_of(p)["rc"])
        for m in ("llama3-8b", "llama3-70b"):
            row["chips_" + m] = mh.choose_chips(mh.MODELS[m], p, f["sram_gib"])
        chips[p] = row
    meta = {"rung": "R4 (system-level simulation; nothing measured on hardware)", "seed": 1, "stack": mh.STACK, "kv": "native (kept in place)",
            "probe": "bracketing probe (capacity_bisect), n_max 640 (speed-first 8B 1,280)", "slo_target": mh.SLO_TARGET,
            "workloads": WL, "runs_simulated": sum(1 for _ in open(CACHE)) if CACHE.exists() else 0,
            "units": {"lpddr5x": mh.LP_UNIT, "ddr5": mh.DDR5_UNIT}, "hbm_phy_allowance_mm2": mh.HBM_PHY_ALLOWANCE_MM2,
            "usd_per_rc_hour": mh.USD_PER_RC_HOUR, "usd_kwh": mh.USD_PER_KWH, "pue": mh.PUE, "inv05": mh.INV05_PJ_PER_BIT}
    OUT.write_text(json.dumps({"meta": meta, "chips": chips, "rows": rows}, indent=1, default=str))
    print(f"{len(rows)} rows -> {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.report:
        report()
    else:
        main_run(a.workers, a.wait, a.plan)


if __name__ == "__main__":
    main()
