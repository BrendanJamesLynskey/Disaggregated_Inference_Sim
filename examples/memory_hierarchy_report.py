"""Tables, JSON and charts of the memory-hierarchy sweep (brief INV-08), read from ``memory_hierarchy_cache.jsonl``.

    .venv/bin/python examples/memory_hierarchy.py --report   # writes examples/memory_hierarchy.json
    python3 examples/memory_hierarchy_plots.py               # the PNGs from that JSON (system Python: matplotlib, no simulator)
    python3 examples/memory_hierarchy_report.py --section    # prints the winner table for results.md

No simulation runs here. Every figure is rung R4 (system-level simulation); the headline cost is capital-derived cost per
device-hour (``memory_hierarchy.usd_per_hour``, an ASSUMPTION rule) over the devices provisioned for the highest offered load at
which 90% of model calls meet the preset's TTFT and TPOT SLOs, per successful task, plus electricity (assumed) per task.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import memory_hierarchy as mh  # noqa: E402
from agentic import clean, job_id, load_cache  # noqa: E402

OUT = HERE / "memory_hierarchy.json"
MODELS = list(mh.MODELS)
PRESETS = mh.PRESETS
COLOUR = {"sram-only": "#D55E00", "sram+hbm-kv": "#E69F00", "sram+lpddr-kv": "#CC79A7", "sram-cache+hbm": "#009E73",
          "sram-cache+lpddr": "#56B4E9", "hbm-1": "#7a7a7a", "hbm-4": "#444444", "h100": "#0072B2", "b200": "#000000"}


def ckey(j: dict) -> tuple:
    return (j["model"], j["preset"], j["placement"], j["sram_gib"], j["kv"], j.get("stack", mh.STACK))


def label(j: dict) -> str:
    sz = f" {j['sram_gib']:g} GiB" if j["sram_gib"] else ""
    st = " +spec" if j.get("stack") == mh.STACK_SPEC else ""
    return f"{j['placement']}{sz}, KV {j['kv']}{st}"


def gather(cache: dict, stage: int, wait_scale: float = 1.0) -> dict:
    out = defaultdict(list)
    for r in cache.values():
        j = r["job"]
        if j.get("stage") == stage and j.get("wait_scale", 1.0) == wait_scale:
            out[ckey(j)].append(r)
    return out


def overlap_of(rec: dict, ideal: bool) -> float:
    return float(rec["pp"]) if ideal and rec["job"]["placement"] not in mh.BASELINES else 1.0


def scored(probes: dict, ideal: bool = False, **kw) -> dict:
    """config key -> (record, score): of the probes of each configuration (stage 4, and stage 5 where the full probe missed the target),
    the one with the most sessions in progress that meets the latency target; the full probe when none does."""
    out = {}
    for k, recs in probes.items():
        recs = [r for r in recs if "error" not in r]
        if not recs:
            continue
        sc = [(r, mh.score(r, overlap=overlap_of(r, ideal), **kw)) for r in recs]
        ok = [x for x in sc if x[1]["meets_slo"] and x[1].get("sessions_per_chip", 0) > 0]
        out[k] = max(ok, key=lambda x: x[0]["concurrent_sessions"]) if ok else max(sc, key=lambda x: x[0]["job"]["n"])
    return out


def best_per_placement(probes: dict, model: str, preset: str, **kw) -> dict:
    """placement (with ``+spec`` for the speculative baselines) -> (cost, key, rec, score) of its cheapest configuration that meets the target."""
    out = {}
    for k, (r, s) in scored(probes, **kw).items():
        if k[0] != model or k[1] != preset or math.isnan(s["usd_total"]):
            continue
        name = k[2] if k[5] == mh.STACK else k[2] + "+spec"
        if name not in out or s["usd_total"] < out[name][0]:
            out[name] = (s["usd_total"], k, r, s)
    return out


def winner(probes: dict, model: str, preset: str, **kw):
    cand = {n: v for n, v in best_per_placement(probes, model, preset, **kw).items() if not n.endswith("+spec")}
    if not cand:
        return None
    n = min(cand, key=lambda x: cand[x][0])
    return n, cand[n]


CASES = [  # name -> kwargs of the scoring
    ("reference", {}),
    ("SRAM free", dict(sram_cost_scale=0.0)), ("SRAM cost x0.5", dict(sram_cost_scale=0.5)), ("SRAM cost x2", dict(sram_cost_scale=2.0)), ("SRAM cost x4", dict(sram_cost_scale=4.0)),
    ("static power x0.25", dict(static_scale=0.25)), ("static power x4", dict(static_scale=4.0)),
    ("5 nm cost and area", dict(node=5)),
    ("logic area x2 (700 mm2)", dict(logic_scale=2.0)), ("DRAM cost x2", dict(dram_scale=2.0)),
    ("generic chips priced as an H100 ($3.00/h)", dict(flat_price=3.0)),
    ("electricity $0.15/kWh", dict(usd_kwh=0.15)),
    ("busy limit 50%", dict(u_max=0.5)), ("busy limit 90%", dict(u_max=0.9)),
    ("ideal pipeline overlap (bound)", dict(ideal=True)),
]


def row_of(k, r, s) -> dict:
    return {"model": k[0], "preset": k[1], "placement": k[2], "sram_gib": k[3], "kv": k[4], "stack": k[5],
            "chips_per_model": r["chips_per_instance"], "tp": r["tp"], "pp": r["pp"], "devices": r["devices"],
            "die_mm2": mh.area_mm2(k[2], k[3]) if k[2] not in mh.BASELINES else None, "usd_per_chip_hour": s["price_per_hour"],
            "meets_latency_target": s["meets_slo"], "probe_sessions": r["concurrent_sessions"], "probe_slo": r["slo_attainment"],
            "probe_busy_frac": r["busy_frac"], "probe_kv_peak_frac": r["kv_peak_frac"], "capacity_scale": s.get("scale"),
            "capacity_limit": s.get("limit"), "sessions_per_chip": s.get("sessions_per_chip"), "usd_busy_per_task": s["usd_busy"],
            "usd_capital_per_task": s.get("usd_capital"), "usd_energy_per_task": s.get("usd_energy"), "usd_per_task": s.get("usd_total"),
            "energy_kj_at_capacity": (s["energy_j"] / 1e3) if s.get("energy_j") == s.get("energy_j") and s.get("energy_j") is not None else None,
            "latency_p50_s": r["latency_p50"], "latency_p95_s": r["latency_p95"], "tok_s_user": r["tok_s_user_p50"],
            "tok_s_device_at_probe": r["tok_s_device"], "tok_s_device_at_capacity": s.get("tok_s_device"), "success_rate": r["success_rate"]}


def build(cache: dict, j1: list[dict], quick: bool = False) -> dict:
    s1, s2, s4 = gather(cache, 1), gather(cache, 2), gather(cache, 4)
    for k, v in gather(cache, 5).items():
        s4.setdefault(k, []).extend(v)
    s3 = {ws: gather(cache, 3, ws) for ws in (0.25, 4.0)}
    # ── stage 1: every configuration at the reference load
    stage1 = []
    errors = defaultdict(int)
    for k, recs in s1.items():
        r = recs[0]
        base = {"model": k[0], "preset": k[1], "placement": k[2], "sram_gib": k[3], "kv": k[4], "stack": k[5]}
        if "error" in r:
            errors[r["error"][:60]] += 1
            stage1.append({**base, "error": r["error"]})
            continue
        s = mh.score(r)
        stage1.append({**base, "chips_per_model": r["chips_per_instance"], "tp": r["tp"], "pp": r["pp"], "devices": r["devices"],
                       "usd_per_chip_hour": s["price_per_hour"], "usd_busy_per_task": s["usd_busy"],
                       "energy_kj": (r["dyn_j_ok"] + r["static_j_ok"]) / max(r["n_ok"], 1) / 1e3,
                       "latency_p50_s": r["latency_p50"], "latency_p95_s": r["latency_p95"], "tok_s_user": r["tok_s_user_p50"],
                       "tok_s_device": r["tok_s_device"], "slo": r["slo_attainment"], "success_rate": r["success_rate"]})
    # ── stage 4: the capacity probes, scored; stage 2: the load ladder (Pareto)
    sustained = [row_of(k, *v) for k, v in sorted(scored(s4).items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2:])))]
    pareto = defaultdict(list)
    for k, recs in sorted(s2.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2:]))):
        ladder = [{"rate": r["job"]["rate"], "slo": r["slo_attainment"], "tok_s_user": r["tok_s_user_p50"],
                   "tok_s_device": r["tok_s_device"], "conc": r["concurrent_sessions"], "devices": r["devices"]} for r in sorted(
                       (x for x in recs if "error" not in x), key=lambda x: x["job"]["rate"])]
        pareto[f"{k[0]}|{k[1]}"].append({"name": label({"placement": k[2], "sram_gib": k[3], "kv": k[4], "stack": k[5]}),
                                         "placement": k[2], "stack": k[5], "ladder": ladder})
    # ── winners and sensitivity
    wins, sens = {}, []
    for model in MODELS:
        for preset in PRESETS:
            w = winner(s4, model, preset)
            if w is None:
                continue
            allp = best_per_placement(s4, model, preset)
            wins[f"{model}|{preset}"] = {"placement": w[0], "config": label(dict(placement=w[1][1][2], sram_gib=w[1][1][3], kv=w[1][1][4])),
                                          "usd_per_task": w[1][0], "per_placement": {n: v[0] for n, v in allp.items()},
                                          "baselines": {b: v[0] for b, v in allp.items() if b in mh.BASELINES},
                                          "with_spec": {b: v[0] for b, v in allp.items() if b.endswith("+spec")}}
            for name, kw in CASES:
                ww = winner(s4, model, preset, **kw)
                allk = best_per_placement(s4, model, preset, **kw)
                bb = {n: v[0] for n, v in allk.items() if n in mh.BASELINES}
                gen = {n: v[0] for n, v in allk.items() if n not in mh.BASELINES and not n.endswith("+spec")}
                srm = {n: v for n, v in gen.items() if n.startswith("sram")}
                sens.append({"case": name, "best_sram": min(srm, key=srm.get) if srm else None,
                             "sram_to_baseline": min(srm.values()) / min(bb.values()) if srm and bb else None, "model": model, "preset": preset, "winner": ww[0] if ww else None,
                             "usd_per_task": ww[1][0] if ww else None, "baseline_best_usd": min(bb.values()) if bb else None,
                             "best_generic": min(gen, key=gen.get) if gen else None, "best_generic_usd": min(gen.values()) if gen else None,
                             "ratio_to_best_baseline": ww[1][0] / min(bb.values()) if ww and bb else None,
                             "generic_to_baseline": min(gen.values()) / min(bb.values()) if gen and bb else None})
            for ws, s3w in s3.items():
                if preset != "agent" or not s3w:
                    continue
                allk = best_per_placement(s3w, model, preset)
                if allk:
                    bb = {n: v[0] for n, v in allk.items() if n in mh.BASELINES}
                    gen = {n: v[0] for n, v in allk.items() if n not in mh.BASELINES and not n.endswith("+spec")}
                    ww = min((n for n in allk if not n.endswith("+spec")), key=lambda x: allk[x][0])
                    srm = {n: v for n, v in gen.items() if n.startswith("sram")}
                    sens.append({"case": f"tool waits x{ws:g}", "model": model, "preset": preset, "winner": ww,
                                 "best_sram": min(srm, key=srm.get) if srm else None,
                                 "sram_to_baseline": min(srm.values()) / min(bb.values()) if srm and bb else None,
                                 "usd_per_task": allk[ww][0], "baseline_best_usd": min(bb.values()) if bb else None,
                                 "best_generic": min(gen, key=gen.get) if gen else None,
                                 "best_generic_usd": min(gen.values()) if gen else None,
                                 "ratio_to_best_baseline": allk[ww][0] / min(bb.values()) if bb else None,
                                 "generic_to_baseline": min(gen.values()) / min(bb.values()) if gen and bb else None})
    area = [{"placement": p, "sram_gib": sz, "node_nm": n, "die_mm2": mh.area_mm2(p, sz, n), "relative_cost": mh.relative_cost(p, sz, n),
             "usd_per_hour": mh.usd_per_hour(p, sz, n)}
            for p in mh.PLACEMENTS for sz in ([0.0] if p.startswith("hbm") else mh.SRAM_SIZES) for n in (7, 5)]
    chips = [{"model": m, "placement": p, "sram_gib": sz, "tp_pp": mh.choose_chips(mh.MODELS[m], p, sz)}
             for m in MODELS for p in mh.PLACEMENTS for sz in ([0.0] if p.startswith("hbm") else mh.SRAM_SIZES)]
    meta = {"generated": str(date.today()), "rung": "R4 (system-level simulation; no hardware measured)", "seed": mh.SEED,
            "placements": mh.PLACEMENTS, "baselines": mh.BASELINES, "models": MODELS, "presets": PRESETS, "params_b": mh.PARAMS_B,
            "design": "a screen, not a factorial: stage 1 = every device configuration at 0.1 sessions/s (2 presets x 3 models); stage 2 = "
                      "the best configuration of every weight placement per cell and the baselines at 5 offered loads (the Pareto chart; "
                      "in-progress sessions saturate near 35 with 40 or 60 sessions per run, so these are not capacity runs); stage 4 = the "
                      "capacity probe, the best two configurations of every placement and the baselines, one run each at 3 sessions/s, "
                      "extrapolated to capacity by the utilisation law (an extrapolation, not a simulated saturation); stage 3 = probes with "
                      "tool waits x0.25 and x4 (agent preset); every other sensitivity is an exact re-scoring",
            "runs": {"stage1": len(s1), "stage2": sum(len(v) for v in s2.values()), "stage4_and_5": sum(len(v) for v in s4.values()),
                     "stage3": sum(len(v) for g in s3.values() for v in g.values())},
            "software_stack": mh.STACK, "slo_target": mh.SLO_TARGET, "rates": mh.RATES, "capacity": {
                "busy_limit": mh.U_MAX, "kv_limit": mh.KV_MAX, "scale_cap": mh.SCALE_CAP, "probe_rate": 3.0},
            "assumptions": ASSUMPTIONS, "inv05_keys": mh.INV05_PJ_PER_BIT, "inv05_ranges": mh.INV05_RANGE,
            "infeasible_configurations": dict(errors)}
    data = {"meta": meta, "stage1": stage1, "capacity": sustained, "winners": wins, "sensitivity": sens, "pareto": pareto,
            "area_cost": area, "chips_per_model": chips}
    if not quick:
        OUT.write_text(json.dumps(clean(data), indent=1) + "\n")
    return data


ASSUMPTIONS = [
    {"name": "SRAM 6T bit cell", "value": "0.027 um2 at 7 nm, 0.021 um2 at 5 nm; 50% array efficiency", "label": "7 nm: INV-02's rule; 5 nm and the 50%: assumption (range 40 to 60%)"},
    {"name": "logic allowance", "value": "350 mm2 at 7 nm (0.7x at 5 nm), the same compute for every placement", "label": "assumption, range 250 to 450 mm2"},
    {"name": "relative cost", "value": "100 mm2 of 7 nm die = 1 unit; 5 nm 1.4x, 4N 1.5x per mm2; HBM3e stack (24 GB) 3 units (4 stacks: 12); LPDDR5X pool (64 GB) 2; package 1", "label": "assumption; no source for any of them"},
    {"name": "price per device-hour", "value": f"${mh.USD_PER_RC_HOUR:.4f} per relative-cost unit, set so an H100 (814 mm2, 80 GB HBM3) is $3.00; H100 $3 and B200 $5 as in the earlier sweeps", "label": "assumption (a stated rule, not a quote)"},
    {"name": "electricity", "value": f"${mh.USD_PER_KWH}/kWh, PUE {mh.PUE}", "label": "assumption, ranges $0.05 to 0.15 and 1.1 to 1.5"},
    {"name": "static power", "value": f"{mh.LOGIC_IDLE_W:g} W logic + {mh.SRAM_STATIC_W_PER_GIB:g} W per GiB SRAM + 8 W per HBM stack + 4 W per LPDDR pool", "label": "assumption; CACTI 22 nm leakage spans 0.26 to 303 W per GiB (INV-02)"},
    {"name": "board power limit", "value": "static + 300 W compute budget + memory at full bandwidth", "label": "rule"},
    {"name": "SRAM bandwidth", "value": "40 TB/s per GiB", "label": "INV-02's CACTI-based rule"},
    {"name": "HBM3e and LPDDR5X energy", "value": "4.2 and 5 pJ/bit (INV-05 hbm3_hbm3e_bit, lpddr5_bit; ranges 3.0 to 5.74 and 5 to 6.6)", "label": "INV-05, illustrative"},
    {"name": "SRAM read energy", "value": "0.273 pJ/bit (INV-05 sram_large_read_bit; range 0.146 to 0.495); INV-05 has no 5 nm cell, so the 7 nm figure is used at both nodes", "label": "INV-05, illustrative"},
    {"name": "capacity rule", "value": "weights at most 65% of SRAM where the SRAM also holds KV, 90% where KV is elsewhere, 65% of SRAM+DRAM where weights spill; heaviest stage (embedding or LM head) sets the split", "label": "assumption"},
    {"name": "chip-to-chip link", "value": "NVLink 5 preset (900 GB/s one way, 5 pJ/bit, 5 us)", "label": "illustrative preset; not varied in this screen"},
    {"name": "KV parking", "value": "PCIe Gen5 x16 host link (64 GB/s) or a LPDDR5X pool (0.6 TB/s) per chip, KV sharded over the chips; host memory unlimited", "label": "assumption"},
    {"name": "latency target", "value": "90% of model calls meet the preset's TTFT and TPOT SLOs", "label": "assumption"},
    {"name": "capacity estimate", "value": "the probe's concurrent sessions x min(0.70 / busy fraction, 0.90 / KV occupancy), at most 30x; Little's law for tasks per second", "label": "assumption (utilisation limits 0.5 to 0.9 re-scored); an extrapolation from one probe run, the latency target is NOT re-checked at the extrapolated load"},
    {"name": "expert imbalance (Mixtral-8x7B)", "value": "busiest chip carries 1.2x the mean expert load, expert parallelism over the tensor group (ep = tp)", "label": "assumption, range 1.0 to 1.6; not varied"},
    {"name": "pipeline overlap", "value": "the simulator runs one step at a time per instance (no overlap across pipeline stages); the ideal case divides busy device-seconds by pp", "label": "bound, not a model"},
    {"name": "retry model", "value": "parse-failure probability 0.05, 3 retries (agent_metrics.py)", "label": "assumption"},
    {"name": "workloads", "value": "`agent` INV-01's assumed trace; `agent-measured` one author's sessions on one provider", "label": "as in INV-02"},
    {"name": "model configurations", "value": "Llama-3-8B and 70B (Hugging Face config.json), Mixtral-8x7B (8 experts, top-2, d_ff 14,336; arXiv:2401.04088)", "label": "published"},
]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", action="store_true")
    args = ap.parse_args()
    d = json.loads(OUT.read_text())
    print(section(d))


def section(d: dict) -> str:
    """The results.md section: written by hand-edit after the sweep (see results.md); this prints the winner table."""
    lines = ["| Model | Workload | Winner (best configuration) | Cost per successful task | H100 | B200 |", "|---|---|---|---|---|---|"]
    for k, w in d["winners"].items():
        m, p = k.split("|")
        b = w["baselines"]
        lines.append(f"| {m} | {p} | {w['config']} | ${w['usd_per_task']:.3f} | ${b.get('h100', float('nan')):.3f} | ${b.get('b200', float('nan')):.3f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
