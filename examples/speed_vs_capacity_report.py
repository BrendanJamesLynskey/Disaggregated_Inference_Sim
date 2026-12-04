"""The crossover map of INV-15 from ``speed_vs_capacity_cache.jsonl`` (no simulation): ``speed_vs_capacity.json``.

    .venv/bin/python examples/speed_vs_capacity.py --report

Per point and design: task latency p50 at light load (the light-load run), cost per successful task (INV-08's ``score`` on the
best probe that meets the latency target, a utilisation-law extrapolation of one probe), the winner of the two designs on each
metric and the margin (loser over winner minus one). Sensitivities are exact re-scorings of the same runs (SRAM cost per MB,
static power) or a re-reading of the same runs against another per-token target (probes that exist only; no extra runs).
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
import pipeline_overlap as po  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import clean, job_id  # noqa: E402
from disagg_sim import reasoning as rs  # noqa: E402
from disagg_sim.workload import AGENT_WORKLOADS  # noqa: E402

OUT = HERE / "speed_vs_capacity.json"
VARIANTS = {"reference": {}, "sram cost x0.5": dict(sram_cost_scale=0.5), "sram cost x2": dict(sram_cost_scale=2.0),
            "static power x0.5": dict(static_scale=0.5), "static power x2": dict(static_scale=2.0),
            "per-token target 15 ms": dict(tpot=0.015), "per-token target 60 ms": dict(tpot=0.06)}


def probes_for(cache: dict, size: str, design: str, src: dict, tpot: float | None) -> dict:
    jobs = [sv.job_for(size, design, src, k) for k in ("probe", "low16", "low8", "low4")]
    if tpot is None:
        return {job_id(j): cache[job_id(j)] for j in jobs if job_id(j) in cache}
    out = {}
    for j in jobs:
        r = cache.get(job_id(j))
        if r is not None and "error" not in r:
            out[job_id(j)] = dict(r, slo_attainment=r["slo_by_tpot"][f"{tpot:g}"])
    return out


def design_result(cache: dict, size: str, design: str, src: dict, **kw) -> dict:
    tpot = kw.pop("tpot", None)
    light = cache.get(job_id(sv.job_for(size, design, src, "light")))
    if light is None or "error" in light:
        return {"error": (light or {}).get("error", "no run")}
    pc = probes_for(cache, size, design, src, tpot)
    jobs = [sv.job_for(size, design, src, k) for k in ("probe", "low16", "low8", "low4")]
    pk = po.pick(pc, jobs, **kw)
    out = {"latency_p50_s": light["latency_p50"], "tool_share": light["tool_wait_frac"], "tok_s_user_p50": light["tok_s_user_p50"],
           "time_split_s": light.get("time_split_s"), "chips_per_instance": light.get("chips_per_instance"),
           "tp": light.get("tp"), "pp": light.get("pp")}
    if pk is None:
        out["usd_per_task"] = None
        return out
    rec, s = pk
    out.update(usd_per_task=s.get("usd_total") if s["meets_slo"] else None, meets_target=s["meets_slo"],
               probe_n=rec["job"]["n"], probe_sessions=rec["concurrent_sessions"], sessions_per_chip=s.get("sessions_per_chip"),
               capacity_limit=s.get("limit"), busy_frac=rec["busy_frac"], kv_peak_frac=rec["kv_peak_frac"],
               tok_s_user_probe=rec["tok_s_user_p50"], devices=rec["devices"], slo_at_probe=rec["slo_attainment"],
               usd_capital=s.get("usd_capital"), usd_energy=s.get("usd_energy"),
               time_split_probe_s=rec.get("time_split_s"))
    sbf = rec.get("stage_busy_frac")
    if design == "speed" and sbf:
        s2 = mh.score(rec, overlap=1.0 / sbf, **kw)
        out["usd_per_task_stage_fill"] = s2.get("usd_total") if s2["meets_slo"] else None
        out["stage_busy_frac"] = sbf
    return out


def verdict(cap: dict, spd: dict, key: str, lower_better: bool = True) -> dict:
    a, b = cap.get(key), spd.get(key)
    if a is None and b is None:
        return {"winner": None}
    if a is None:
        return {"winner": "speed", "margin": None, "note": "capacity-first design meets no tested concurrency"}
    if b is None:
        return {"winner": "capacity", "margin": None, "note": "speed-first design meets no tested concurrency"}
    w = "speed" if b < a else "capacity"
    return {"winner": w, "margin": max(a, b) / min(a, b) - 1, "speed_over_capacity": b / a}


def point_record(cache: dict, size: str, src: dict, **kw) -> dict:
    res = {d: design_result(cache, size, d, src, **kw) for d in sv.DESIGNS[size]}
    if any("error" in r for r in res.values()):
        return {"designs": res, "error": "a run failed"}
    cost = verdict(res["capacity"], res["speed"], "usd_per_task")
    lat = verdict(res["capacity"], res["speed"], "latency_p50_s")
    cost_fill = verdict(res["capacity"], dict(res["speed"], usd_per_task=res["speed"].get("usd_per_task_stage_fill")), "usd_per_task")
    sp_, cp_ = res["speed"], res["capacity"]
    parity = None                                    # the price per hour of the speed-first chip, as a fraction of the rule's, at which the costs are equal
    if sp_.get("usd_capital") and cp_.get("usd_per_task") is not None and sp_.get("usd_energy") is not None:
        parity = (cp_["usd_per_task"] - sp_["usd_energy"]) / sp_["usd_capital"]
    gpus = [res[g]["usd_per_task"] for g in ("h100", "b200") if res[g].get("usd_per_task")]
    return {"designs": res, "cost": cost, "latency": lat, "cost_stage_fill_reading": cost_fill, "speed_price_fraction_for_cost_parity": parity,
            "best_gpu_usd_per_task": min(gpus) if gpus else None,
            "best_gpu_latency_p50_s": min(res[g]["latency_p50_s"] for g in ("h100", "b200"))}


def crossing(pts: list[tuple[float, float]]) -> float | None:
    """The first share at which ln(speed/capacity) crosses zero going up the tool-share axis (linear in the share); None if it does not."""
    for (s0, v0), (s1, v1) in zip(pts, pts[1:]):
        if v0 is None or v1 is None:
            continue
        if (v0 > 0) != (v1 > 0) and v1 != v0:
            return s0 + (0 - v0) / (v1 - v0) * (s1 - s0)
    return None


def grid_for(cache: dict, size: str, **kw) -> dict:
    ts, ss = (sv.T_GRID_8B, sv.S_GRID_8B) if size == "8b" else (sv.T_GRID, sv.S_GRID)
    cells, cols = [], []
    for t in ts:
        ratio = rs.ratio_of(rs.reasoning_tasks(t, 48, 1))
        col = []
        for s in ss:
            w = sv.wait_for_share(cache, size, t, s)
            if w is None:
                continue
            src = {"point": {"t": t, "wait_ms": w, "share": s}}
            rec = point_record(cache, size, src, **kw)
            c = {"t": t, "ratio": ratio, "share": s, "wait_median_ms": w, **rec}
            cells.append(c)
            r = rec.get("cost", {}).get("speed_over_capacity")
            col.append((s, math.log(r) if r else None))
        cols.append({"t": t, "ratio": ratio, "cost_crossing_share": crossing(col)})
    return {"cells": cells, "columns": cols}


def summary(cells: list[dict]) -> dict:
    """Counts and ranges over a grid's cells (cells with a missing run are left out and counted)."""
    def ratios(key):
        return [c[key]["speed_over_capacity"] for c in cells if c.get(key, {}).get("speed_over_capacity") is not None]
    cr, lr, fr = ratios("cost"), ratios("latency"), ratios("cost_stage_fill_reading")
    return {"cells": len(cells), "cost_speed_wins": sum(1 for c in cells if c.get("cost", {}).get("winner") == "speed"),
            "cost_capacity_wins": sum(1 for c in cells if c.get("cost", {}).get("winner") == "capacity"),
            "latency_speed_wins": sum(1 for c in cells if c.get("latency", {}).get("winner") == "speed"),
            "latency_capacity_wins": sum(1 for c in cells if c.get("latency", {}).get("winner") == "capacity"),
            "cost_ratio_min": min(cr, default=None), "cost_ratio_max": max(cr, default=None),
            "cost_ratio_stage_fill_min": min(fr, default=None), "cost_ratio_stage_fill_max": max(fr, default=None),
            "latency_ratio_min": min(lr, default=None), "latency_ratio_max": max(lr, default=None),
            "parity_price_fraction_max": max([c["speed_price_fraction_for_cost_parity"] for c in cells
                                              if c.get("speed_price_fraction_for_cost_parity") is not None], default=None)}


def build(cache: dict) -> dict:
    out = {"meta": {"generated": date.today().isoformat(), "rung": "R4 (system-level simulation; nothing measured on hardware)",
                    "seed": 1, "stack": mh.STACK, "designs": sv.DESIGNS, "t_grid": sv.T_GRID, "s_grid": sv.S_GRID,
                    "reasoning_anchors": rs.ANCHORS, "tpot_targets_s": sv.TPOT_TARGETS, "light_load": [sv.LIGHT_RATE, sv.LIGHT_N],
                    "probe_sessions": sv.PROBE_N, "runs_in_cache": len(cache)}, "sizes": {}}
    for size in ("70b", "8b"):
        if not any(r["job"]["model"] == sv.MODEL_KEY[size] for r in cache.values() if "job" in r):
            continue
        entry = {"variants": {}}
        for name, kw in VARIANTS.items():
            g = grid_for(cache, size, **kw)
            if name == "reference":
                entry["grid"] = g
                entry["summary"] = summary(g["cells"])
            else:
                entry["variants"][name] = {"columns": g["columns"], "summary": summary(g["cells"]),
                                           "cost_winners": {f'{c["t"]}|{c["share"]}': c.get("cost", {}).get("winner") for c in g["cells"]}}
        entry["presets"] = {}
        for p in sv.PRESETS:
            src = {"preset": p}
            rec = point_record(cache, size, src)
            tasks = AGENT_WORKLOADS[p].tasks()
            inp = sum(s["new_input_tokens"] + s["prefix_reused_tokens"] for t in tasks for s in t["steps"])
            o = sum(s["output_tokens"] for t in tasks for s in t["steps"])
            entry["presets"][p] = {"ratio": inp / o, **rec}
        out["sizes"][size] = entry
    OUT.write_text(json.dumps(clean(out), indent=1, sort_keys=True) + "\n")
    return out
