"""Render examples/agentic.json as markdown: results.md section 29, and the lever-table document of the investigation.

    python examples/agentic_report.py --section            # print section 29 (results.py splices it into results.md)
    python examples/agentic_report.py --investigation OUT  # write the investigation repo's inv02_system_levers.md body

No simulation runs here: every number is read from the sweep's JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "examples" / "agentic.json"

MODELS = ["llama3-8b", "llama3-70b"]
SYSTEMS = ["h100", "b200", "sram-asic"]
PRESETS = ["agent", "agent-measured"]


def pct(x, signed=True):
    if x is None:
        return "n/a"
    return f"{x * 100:+.0f}%" if signed else f"{x * 100:.0f}%"


def num(x, f="{:.0f}"):
    return "n/a" if x is None else f.format(x)


def find(d, model, system, preset, lever):
    return next((r for r in d["lever_table"] if (r["model"], r["system"], r["preset"], r["lever"]) ==
                 (model, system, preset, lever) and "error" not in r), None)


def lever_tables(d: dict, model: str, preset: str, level: int = 4) -> str:
    """One table per system: every lever's per-task metrics at p50 / p95 / p99 and the change from the baseline."""
    out = []
    for system in SYSTEMS:
        base = find(d, model, system, preset, "base")
        if base is None:
            continue
        out.append(f"{'#' * level} {model} on {d['systems'][system]['name']} "
                   f"({d['meta']['devices_per_instance'][model + '|' + system]} per instance), preset `{preset}`\n")
        out.append("| Lever | Task latency p50 / p95 / p99 (s) | of p50: model / queue / tool (s) | Steps, output tokens per task (p50) | "
                   "Energy per task p50 (kJ) | Cost per successful task ($) | tok/s/user | tok/s/device | Steps within SLO |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for lever, meta in d["levers"].items():
            r = find(d, model, system, preset, lever)
            if r is None:
                out.append(f"| {meta['label']} | not modelled on this system | | | | | | | |")
                continue
            t, b = r["trace"], base["trace"]
            def dl(a, b_):
                return "" if lever == "base" or a is None or not b_ else f" ({(a - b_) / b_ * 100:+.0f}%)"
            out.append(
                f"| {meta['label']} | {t['latency_s']['p50']:.0f}{dl(t['latency_s']['p50'], b['latency_s']['p50'])} / "
                f"{t['latency_s']['p95']:.0f} / {t['latency_s']['p99']:.0f} | "
                f"{t['model_s']['p50']:.0f} / {t['queue_s']['p50']:.1f} / {t['tool_s']['p50']:.0f} | "
                f"{t['steps']['p50']:.0f}, {t['tokens_out']['p50']:,.0f} | "
                f"{t['energy_j']['p50'] / 1e3:.1f}{dl(t['energy_j']['p50'], b['energy_j']['p50'])} | "
                f"{t['usd_per_successful_task']:.3f}{dl(t['usd_per_successful_task'], b['usd_per_successful_task'])} | "
                f"{r['tok_s_user_p50']:.0f} | {r['tok_s_device']:.0f} | {100 * r['slo_attainment']:.0f}% |")
        out.append("")
    return "\n".join(out)


def structured_table(d: dict, preset: str) -> str:
    out = ["| Model | System | Structured output off: cost per successful task | on (every step masked) | Change | "
           "Success rate off -> on | Latency p50 off -> on |", "|---|---|---|---|---|---|---|"]
    for model in MODELS:
        for system in SYSTEMS:
            r = find(d, model, system, preset, "all")
            if r is None:
                continue
            a, b = r["trace"], r["structured"]
            out.append(f"| {model} | {d['systems'][system]['name']} | ${a['usd_per_successful_task']:.3f} | "
                       f"${b['usd_per_successful_task']:.3f} | {pct((b['usd_per_successful_task'] - a['usd_per_successful_task']) / a['usd_per_successful_task'])} | "
                       f"{a['success_rate'] * 100:.0f}% -> {b['success_rate'] * 100:.0f}% | "
                       f"{a['latency_s']['p50']:.0f} -> {b['latency_s']['p50']:.0f} s |")
    return "\n".join(out)


def delta_matrix(d: dict, preset: str, metric: str, label: str) -> str:
    head = ["| Lever |"] + [f" {m} {d['systems'][s]['name']} |" for m in MODELS for s in SYSTEMS]
    out = ["".join(head), "|---|" + "---|" * (len(MODELS) * len(SYSTEMS))]
    for lever, meta in d["levers"].items():
        if lever == "base":
            continue
        cells = []
        for m in MODELS:
            for s in SYSTEMS:
                e = d["effects"].get(f"{m}|{s}|{preset}", {}).get(lever, {})
                cells.append(pct(e.get(metric)))
        out.append(f"| {meta['label']} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def preset_comparison(d: dict) -> str:
    """The same lever's effect under the assumed and the measured preset: how much the conclusion depends on the numbers."""
    out = ["| Lever (model, system) | Change in task latency p50: assumed trace | measured trace | Change in cost per successful task: assumed | measured |",
           "|---|---|---|---|---|"]
    for lever in ("prefix", "keep", "swap", "adaptive", "prefix+adaptive", "chunked", "spec", "kv-fp8", "disagg", "all"):
        for model, system in (("llama3-8b", "h100"), ("llama3-8b", "sram-asic"), ("llama3-70b", "h100")):
            ea = d["effects"].get(f"{model}|{system}|agent", {}).get(lever, {})
            em = d["effects"].get(f"{model}|{system}|agent-measured", {}).get(lever, {})
            out.append(f"| {d['levers'][lever]['label']} ({model}, {system}) | {pct(ea.get('trace.latency_p50'))} | "
                       f"{pct(em.get('trace.latency_p50'))} | {pct(ea.get('trace.usd_per_success'))} | "
                       f"{pct(em.get('trace.usd_per_success'))} |")
    return "\n".join(out)


def pareto_summary(d: dict) -> str:
    out = ["| Model | Preset | System | Frontier points (lever @ sessions/s -> tokens/s/user, tokens/s/device) |", "|---|---|---|---|"]
    for model in MODELS:
        for preset in PRESETS:
            for system in SYSTEMS:
                pts = d["pareto"].get(f"{model}|{system}|{preset}", [])
                fr = sorted((p for p in pts if p["pareto"]), key=lambda p: -p["tok_s_user_p50"])
                if not fr:
                    continue
                out.append(f"| {model} | {preset} | {d['systems'][system]['name']} | " + "; ".join(
                    f"{p['lever']} @ {p['rate']:g} -> {p['tok_s_user_p50']:.0f}, {p['tok_s_device']:.0f}" for p in fr) + " |")
    return "\n".join(out)


def trend_table(d: dict, key: str, xname: str) -> str:
    out = [f"| Model | System | Lever | {xname} | Tool-wait share of task time | Task latency p50 (s) | Cost per successful task ($) | tok/s/device |",
           "|---|---|---|---|---|---|---|---|"]
    for p in sorted(d["trends"][key], key=lambda p: (p["model"], p["system"], p["lever"], p.get("wait_scale", p.get("shared_prefix_tokens")))):
        out.append(f"| {p['model']} | {d['systems'][p['system']]['name']} | {p['lever']} | "
                   f"{p.get('wait_scale', p.get('shared_prefix_tokens'))} | {100 * p['tool_wait_frac']:.0f}% | "
                   f"{p['trace']['latency_s']['p50']:.0f} | {p['trace']['usd_per_successful_task']:.3f} | {p['tok_s_device']:.0f} |")
    return "\n".join(out)


def method_text(d: dict) -> str:
    m = d["meta"]
    return (f"Simulator commit `{m['simulator_commit']}`, {m['generated']}, seed {m['seed']}. Two colocated instances (or one prefill and one "
            f"decode instance for the disaggregated rows) of one model on one system; devices per instance "
            + ", ".join(f"{k.replace('|', ' on ')}: {v}" for k, v in m["devices_per_instance"].items())
            + f". Offered load for the lever tables: {m['reference_rate_sessions_per_s']} sessions per second, "
              f"{m['sessions_per_run']['agent']} sessions of the `agent` preset and {m['sessions_per_run']['agent-measured']} of "
              f"`agent-measured` per run. Every number is one simulated run (one seed), so differences of a few percent are noise. "
              f"Illustrative: the SRAM-heavy ASIC and every price (per device-hour: "
              + ", ".join(f"{k} ${v:.2f}" for k, v in m["usd_per_device_hour"].items())
              + f"); an assumption: the parse-failure probability ({m['parse_failure_probability_assumption']}, retries up to "
                f"{m['max_retries_assumption']}) and the speculative acceptance rate ({m['speculative_alpha_assumption']}).")
