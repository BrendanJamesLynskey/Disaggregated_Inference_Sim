"""INV-16 results from the caches (no simulation): ``model_churn.json``.

    .venv/bin/python examples/model_churn.py --report

Per shape: the 3 x 3 map (cost per successful task and task latency p50 of the two designs, winner and margin, the parity price, chips
per instance), the three measured presets with the winner check over INV-08's placements, the KV-multiplier ladder at the cell nearest a
crossover, and the second-seed comparison of INV-15's 70B map. Scoring is INV-08's ``score`` on the best probe that meets the target.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import memory_hierarchy as mh  # noqa: E402
import model_churn as mc  # noqa: E402
import pipeline_overlap as po  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
import speed_vs_capacity_report as svr  # noqa: E402
from agentic import clean, job_id  # noqa: E402
from disagg_sim import reasoning as rs  # noqa: E402
from disagg_sim.workload import AGENT_WORKLOADS  # noqa: E402


def design_result(cache: dict, shape: str, design: str, src: dict, scale=None, seed: int = 1) -> dict:
    try:
        jobs = [mc.job_for(shape, design, src, k, scale, seed) for k in ("light", "probe", "low16", "low8", "low4")]
    except ValueError as e:
        return {"error": str(e), "does_not_fit": True}
    light = cache.get(job_id(jobs[0]))
    if light is None or "error" in light:
        return {"error": (light or {}).get("error", "no run")}
    pjobs = jobs[1:]
    pc = {job_id(j): cache[job_id(j)] for j in pjobs if job_id(j) in cache}
    pk = po.pick(pc, pjobs)
    out = {"latency_p50_s": light["latency_p50"], "tool_share": light["tool_wait_frac"], "tok_s_user_p50": light["tok_s_user_p50"],
           "chips_per_instance": light.get("chips_per_instance"), "tp": light.get("tp"), "pp": light.get("pp")}
    if pk is None:
        out["usd_per_task"] = None
        return out
    rec, s = pk
    out.update(usd_per_task=s.get("usd_total") if s["meets_slo"] else None, meets_target=s["meets_slo"], probe_n=rec["job"]["n"],
               probe_sessions=rec["concurrent_sessions"], sessions_per_chip=s.get("sessions_per_chip"), capacity_limit=s.get("limit"),
               busy_frac=rec["busy_frac"], kv_peak_frac=rec["kv_peak_frac"], devices=rec["devices"], usd_capital=s.get("usd_capital"),
               usd_energy=s.get("usd_energy"), tok_s_user_probe=rec["tok_s_user_p50"])
    sbf = rec.get("stage_busy_frac")
    if design == "speed" and sbf:
        s2 = mh.score(rec, overlap=1.0 / sbf)
        out["usd_per_task_stage_fill"] = s2.get("usd_total") if s2["meets_slo"] else None
        out["stage_busy_frac"] = sbf
    return out


def point_record(cache: dict, shape: str, src: dict, scale=None, seed: int = 1, extra: bool = False) -> dict:
    res = {d: design_result(cache, shape, d, src, scale, seed) for d in list(mc.DESIGNS) + (list(mc.EXTRA) if extra else [])}
    cap, spd = res["capacity"], res["speed"]
    if "error" in cap:
        return {"designs": res, "error": "capacity-first run failed"}
    if "error" in spd:
        return {"designs": res, "cost": {"winner": "capacity", "margin": None, "note": "speed-first design does not run: " + spd["error"]},
                "latency": {"winner": "capacity", "margin": None, "note": "speed-first design does not run"}}
    cost = svr.verdict(cap, spd, "usd_per_task")
    lat = svr.verdict(cap, spd, "latency_p50_s")
    fill = svr.verdict(cap, dict(spd, usd_per_task=spd.get("usd_per_task_stage_fill")), "usd_per_task")
    parity = None
    if spd.get("usd_capital") and cap.get("usd_per_task") is not None and spd.get("usd_energy") is not None:
        parity = (cap["usd_per_task"] - spd["usd_energy"]) / spd["usd_capital"]
    gpus = [res[g]["usd_per_task"] for g in ("h100", "b200") if res[g].get("usd_per_task")]
    return {"designs": res, "cost": cost, "latency": lat, "cost_stage_fill_reading": fill, "speed_price_fraction_for_cost_parity": parity,
            "best_gpu_usd_per_task": min(gpus) if gpus else None}


def winner_check(rec: dict) -> dict:
    """INV-08's check: cost per successful task by weight placement (cheapest first), per shape and preset."""
    costs = {d: r.get("usd_per_task") for d, r in rec["designs"].items() if "error" not in r}
    ranked = sorted((c, d) for d, c in costs.items() if c is not None)
    return {"usd_per_task": costs, "winner": ranked[0][1] if ranked else None,
            "ratio_to_winner": {d: c / ranked[0][0] for c, d in ranked} if ranked else {}}


def shape_entry(cache: dict, shape: str) -> dict:
    cells = []
    for t in mc.T_GRID:
        ratio = rs.ratio_of(rs.reasoning_tasks(t, 48, 1))
        for s in mc.S_GRID:
            w = mc.wait_for_share(cache, shape, t, s)
            if w is None:
                continue
            src = mc.pt(t, w, s)
            cells.append({"t": t, "ratio": ratio, "share": s, "wait_median_ms": w, **point_record(cache, shape, src)})
    presets = {}
    for p in sv.PRESETS:
        rec = point_record(cache, shape, {"preset": p}, extra=True)
        tasks = AGENT_WORKLOADS[p].tasks()
        inp = sum(x["new_input_tokens"] + x["prefix_reused_tokens"] for t in tasks for x in t["steps"])
        o = sum(x["output_tokens"] for t in tasks for x in t["steps"])
        presets[p] = {"ratio": inp / o, **rec, "winner_check": winner_check(rec)}
    sh = mc.SHAPES[shape]
    m = mc.model_of(shape)
    tp_pp = mc.chips_of(shape)
    return {"label": sh["label"], "model": sh["model"], "kv_scale": sh.get("kv_scale"), "kv_bytes_per_token_bf16": m.kv_bytes_per_token,
            "kv_bytes_per_token_fp8": m.kv_bytes_per_token / 2, "kv_vs_dense_gqa": m.kv_bytes_per_token / (2 * 80 * 8 * 128 * 2),
            "kv_values_arithmetic": sh["kv_values"], "source": sh["source"], "params_b": m.params / 1e9,
            "speed_chip_fits": tp_pp is not None, "speed_chips_per_instance": tp_pp[0] * tp_pp[1] if tp_pp else None,
            "grid": {"cells": cells, "summary": svr.summary(cells)}, "presets": presets}


def ladder(cache: dict) -> dict:
    src = mc.best_cell(cache)
    if src is None:
        return {}
    rows = []
    for sc in mc.SCALES:
        rec = point_record(cache, "dense-gqa", src, scale=None if sc == 1.0 else sc)
        sp, cp = rec["designs"]["speed"], rec["designs"]["capacity"]
        rows.append({"kv_scale": sc, "kv_bytes_per_token_bf16": 327680.0 * sc, "cost": rec.get("cost"), "latency": rec.get("latency"),
                     "parity_price_fraction": rec.get("speed_price_fraction_for_cost_parity"),
                     "speed_sessions_per_chip": sp.get("sessions_per_chip"), "speed_limit": sp.get("capacity_limit"),
                     "capacity_sessions_per_chip": cp.get("sessions_per_chip"), "capacity_limit": cp.get("capacity_limit"),
                     "stage_fill_ratio": (rec.get("cost_stage_fill_reading") or {}).get("speed_over_capacity")})
    ratios = [r["cost"]["speed_over_capacity"] for r in rows if r.get("cost") and r["cost"].get("speed_over_capacity")]
    return {"cell": src["point"], "rows": rows, "crossover_in_range": any(r < 1 for r in ratios),
            "lowest_ratio": min(ratios, default=None)}


def seed_check(cache: dict) -> dict:
    cells = []
    for t in sv.T_GRID:
        for s in sv.S_GRID:
            w1, w2 = mc.wait_for_share(cache, "dense-gqa", t, s), mc.wait_for_share(cache, "dense-gqa", t, s, mc.SEEDS_SECOND)
            if w1 is None or w2 is None:
                continue
            a = point_record(cache, "dense-gqa", mc.pt(t, w1, s))
            b = point_record(cache, "dense-gqa", mc.pt(t, w2, s, mc.SEEDS_SECOND), seed=mc.SEEDS_SECOND)
            ra, rb = a.get("cost", {}).get("speed_over_capacity"), b.get("cost", {}).get("speed_over_capacity")
            la, lb = a.get("latency", {}).get("speed_over_capacity"), b.get("latency", {}).get("speed_over_capacity")
            ca, cb = a["designs"]["capacity"].get("usd_per_task"), b["designs"]["capacity"].get("usd_per_task")
            cells.append({"t": t, "share": s, "cost_ratio_seed1": ra, "cost_ratio_seed2": rb,
                          "cost_ratio_change": (rb / ra - 1) if ra and rb else None,
                          "latency_ratio_seed1": la, "latency_ratio_seed2": lb, "latency_ratio_change": (lb / la - 1) if la and lb else None,
                          "capacity_usd_seed1": ca, "capacity_usd_seed2": cb,
                          "winner_cost": [a.get("cost", {}).get("winner"), b.get("cost", {}).get("winner")],
                          "winner_latency": [a.get("latency", {}).get("winner"), b.get("latency", {}).get("winner")],
                          "tool_share_seed1": a["designs"]["capacity"].get("tool_share"), "tool_share_seed2": b["designs"]["capacity"].get("tool_share")})
    pres = {}
    for p in sv.PRESETS:
        a, b = point_record(cache, "dense-gqa", {"preset": p}), point_record(cache, "dense-gqa", {"preset": p}, seed=mc.SEEDS_SECOND)
        ra, rb = a.get("cost", {}).get("speed_over_capacity"), b.get("cost", {}).get("speed_over_capacity")
        pres[p] = {"cost_ratio_seed1": ra, "cost_ratio_seed2": rb, "cost_ratio_change": (rb / ra - 1) if ra and rb else None,
                   "winner_cost": [a.get("cost", {}).get("winner"), b.get("cost", {}).get("winner")]}
    ch = [abs(c["cost_ratio_change"]) for c in cells if c["cost_ratio_change"] is not None]
    lh = [abs(c["latency_ratio_change"]) for c in cells if c["latency_ratio_change"] is not None]
    cc = [abs(c["capacity_usd_seed2"] / c["capacity_usd_seed1"] - 1) for c in cells if c["capacity_usd_seed1"] and c["capacity_usd_seed2"]]
    return {"cells": cells, "presets": pres, "n_cells": len(cells), "max_abs_cost_ratio_change": max(ch, default=None),
            "max_abs_latency_ratio_change": max(lh, default=None), "max_abs_capacity_cost_change": max(cc, default=None),
            "cost_winner_changes": sum(1 for c in cells if c["winner_cost"][0] != c["winner_cost"][1]),
            "latency_winner_changes": sum(1 for c in cells if c["winner_latency"][0] != c["winner_latency"][1]),
            "cost_ratio_range_seed1": [min(c["cost_ratio_seed1"] for c in cells), max(c["cost_ratio_seed1"] for c in cells)] if cells else None,
            "cost_ratio_range_seed2": [min(c["cost_ratio_seed2"] for c in cells), max(c["cost_ratio_seed2"] for c in cells)] if cells else None}


def build(cache: dict) -> dict:
    out = {"meta": {"generated": date.today().isoformat(), "rung": "R4 (system-level simulation; nothing measured on hardware)",
                    "seed": 1, "second_seed": mc.SEEDS_SECOND, "stack": mh.STACK, "t_grid": mc.T_GRID, "s_grid": mc.S_GRID,
                    "kv_scales": mc.SCALES, "runs_in_cache": len(cache)}, "shapes": {}}
    for shape in mc.SHAPES:
        out["shapes"][shape] = shape_entry(cache, shape)
    out["scale_ladder"] = ladder(cache)
    out["second_seed"] = seed_check(cache)
    OUT = mc.OUT
    OUT.write_text(json.dumps(clean(out), indent=1, sort_keys=True) + "\n")
    return out
