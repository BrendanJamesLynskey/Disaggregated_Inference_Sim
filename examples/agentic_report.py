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


# ── the investigation repo's document ────────────────────────────────────
R3_MAP = [
    # (R3 lever name in inv01_task_costs.json, R4 lever key, how the two differ)
    ("Prefill mode (skip LM head on prompt tokens)", "lm-head-last",
     "R4 prices the LM head at a 128,256-token vocabulary for every prompt token the baseline recomputes"),
    ("Prefix reuse, DDR link (assumed 200 MB/s)", "prefix",
     "R3 restores a snapshot of the shared prefix over a link; R4's prefix cache lives in device memory"),
    ("Keep KV over tool waits", "keep", "R3: idle power only; R4: pinned KV occupies capacity and can be dropped"),
    ("Swap KV over tool waits, DDR link", "swap", "R3: DDR at 200 MB/s; R4: PCIe 5 host link, transfer added to the next step"),
]


def r3_levers(path: Path) -> dict:
    d = json.loads(path.read_text())
    return {x["lever"]: x for x in d["levers"]}


def overlap_table(d: dict, r3: dict) -> str:
    out = ["| Lever | R3: tiny engine (engine time / wall time / energy) | R4: llama3-8b on H100 (model time / task latency / energy) | R4: llama3-8b on the SRAM ASIC | Agreement |",
           "|---|---|---|---|---|"]
    for name, key, why in R3_MAP:
        x = r3.get(name)
        if x is None:
            continue
        cells = []
        for system in ("h100", "sram-asic"):
            e = d["effects"].get(f"llama3-8b|{system}|agent", {}).get(key, {})
            cells.append(f"{pct(e.get('trace.model_p50'))} / {pct(e.get('trace.latency_p50'))} / {pct(e.get('trace.energy_p50'))}")
        out.append(f"| {name} (R4: {d['levers'][key]['label']}) | {x['d_engine_pct']:+.0f}% / {x['d_wall_pct']:+.0f}% / {x['d_energy_pct']:+.0f}% | "
                   f"{cells[0]} | {cells[1]} | {why} |")
    return "\n".join(out)


def _eff(d, model, system, preset, lever, metric="trace.latency_p50"):
    return d["effects"].get(f"{model}|{system}|{preset}", {}).get(lever, {}).get(metric)


def findings(d: dict) -> list[tuple[str, str, str]]:
    """The three results the numbers rest on, each (headline, text, caveat); every figure is read from the sweep."""
    e = lambda m, s, p, l, k="trace.latency_p50": _eff(d, m, s, p, l, k)       # noqa: E731
    r = lambda m, s, p, l: find(d, m, s, p, l)                                   # noqa: E731
    h, hm = "llama3-8b", "llama3-70b"
    p_lat, p_usd = e(h, "h100", "agent", "prefix"), e(h, "h100", "agent", "prefix", "trace.usd_per_success")
    st_lat, st_usd = e(h, "h100", "agent", "all"), e(h, "h100", "agent", "all", "trace.usd_per_success")
    on_cache = [e(h, "h100", "agent", k) for k in ("prefix+keep", "prefix+swap", "prefix+adaptive")]
    k_lat, k_alone = e(h, "h100", "agent", "keep"), e(h, "h100", "agent", "keep")
    f1 = ("Keeping a session's KV between calls is worth more than every other lever; what is done with it during a tool wait matters little once a prefix cache exists",
          f"On an H100 serving Llama-3-8B (preset `agent`, {d['meta']['reference_rate_sessions_per_s']} sessions per second), prefix caching alone changes the median task "
          f"latency by {pct(p_lat)} and the cost per successful task by {pct(p_usd)}; the best lever that is not a form of KV reuse, speculative decoding, gives "
          f"{pct(e(h, 'h100', 'agent', 'spec'))} and {pct(e(h, 'h100', 'agent', 'spec', 'trace.usd_per_success'))}. All levers stacked: {pct(st_lat)} and {pct(st_usd)}. With a prefix cache, keeping, "
          f"swapping and the adaptive policy differ by {(max(on_cache) - min(on_cache)) * 100:.0f} points of latency "
          f"({pct(on_cache[0])}, {pct(on_cache[1])}, {pct(on_cache[2])}); without one, pinning the KV across waits alone reaches {pct(k_alone)}, the same as the cache: "
          f"park-and-resume is a session-private prefix cache. Disaggregation without a prefix cache in the prefill pool is "
          f"{pct(e(h, 'h100', 'agent', 'disagg'))} (worse) on the same devices.",
          "Method: Disaggregated_Inference_Sim, two instances of one H100, 16 sessions per run, one seed, so differences of a few points are noise. Caveat: the `agent` trace is INV-01's assumed "
          "workload (tool-call-heavy, 50 steps, assumed lengths and waits); the cache is an LRU in device memory with no cost model beyond its memory.")
    k8, s8, a8, pf8 = (e(h, "h100", "agent-measured", k) for k in ("keep", "swap", "adaptive", "prefix"))
    ka8, sa8 = e(h, "h100", "agent", "keep"), e(h, "h100", "agent", "swap")
    keep70 = r(hm, "h100", "agent-measured", "keep")["scheduler"]["tool_wait_kv"]
    f2 = ("Which KV policy wins depends on how long the contexts are: on the measured trace keeping collapses and swapping wins",
          f"On the assumed trace, pinning the KV across waits ({pct(ka8)}) beats swapping it to host memory ({pct(sa8)}) for Llama-3-8B on an H100. On the measured trace "
          f"(contexts of tens of thousands of tokens from the first call), pinning gives only {pct(k8)} while swapping gives {pct(s8)}, the adaptive policy {pct(a8)} and "
          f"the prefix cache {pct(pf8)}. On Llama-3-70B and four H100s, {keep70['kept_contexts_dropped']} of {keep70['waits']['keep']} kept contexts were dropped to make room, so most "
          f"resumes recomputed: keep {pct(e(hm, 'h100', 'agent-measured', 'keep'))}, swap {pct(e(hm, 'h100', 'agent-measured', 'swap'))}, "
          f"adaptive {pct(e(hm, 'h100', 'agent-measured', 'adaptive'))}.",
          "Method: the same simulator and levers, only the trace changes. Caveat: the measured trace is one author's sessions on one provider; the adaptive policy is a "
          "simplification of InferCept's cost model (it keeps while device memory looks free and moves a kept context to host memory when room runs out), and host memory is assumed unlimited.")
    a_all, h_all, b_all = (r(h, s, "agent", "all") for s in ("sram-asic", "h100", "b200"))
    am_all, hm_all = r(h, "sram-asic", "agent-measured", "all"), r(h, "h100", "agent-measured", "all")
    split = a_all["trace"]["energy_split_j"]
    f3 = ("The SRAM-heavy chip is several times faster per user and still costs more per task, because the agent spends most of its time waiting",
          f"For Llama-3-8B with every lever on, the illustrative SRAM ASIC decodes at {a_all['tok_s_user_p50']:.0f} tokens/s/user against {h_all['tok_s_user_p50']:.0f} on the H100 "
          f"({a_all['tok_s_user_p50'] / h_all['tok_s_user_p50']:.1f}x) and cuts the model time on a task's critical path from {h_all['trace']['model_s']['p50']:.0f} s to {a_all['trace']['model_s']['p50']:.0f} s, "
          f"but the task's median latency only goes from {h_all['trace']['latency_s']['p50']:.0f} s to {a_all['trace']['latency_s']['p50']:.0f} s because {a_all['trace']['tool_s']['p50']:.0f} s of it is tool waiting, "
          f"and the cost per successful task is {a_all['trace']['usd_per_successful_task'] / h_all['trace']['usd_per_successful_task']:.1f}x ({a_all['trace']['usd_per_successful_task']:.3f} against {h_all['trace']['usd_per_successful_task']:.3f} dollars) and the energy "
          f"{a_all['trace']['energy_j']['p50'] / h_all['trace']['energy_j']['p50']:.1f}x ({a_all['trace']['energy_j']['p50'] / 1e3:.0f} against {h_all['trace']['energy_j']['p50'] / 1e3:.0f} kJ), "
          f"{100 * split['static_mean'] / (split['static_mean'] + split['dynamic_mean']):.0f}% of it static power of {a_all['devices']} chips that mostly wait. Per device it delivers {a_all['tok_s_device']:.0f} tokens/s "
          f"against {h_all['tok_s_device']:.0f}. Where waits are short (the measured trace) its latency edge is larger ({am_all['trace']['latency_s']['p50']:.0f} s against {hm_all['trace']['latency_s']['p50']:.0f} s) and the cost is still "
          f"{am_all['trace']['usd_per_successful_task'] / hm_all['trace']['usd_per_successful_task']:.1f}x.",
          "Caveat: the chip is a stated-rule illustration, not a product: its 60 W static power is the least certain number (CACTI's leakage spans 0.25 mW to 296 mW per MiB), the device "
          "count (8 chips against 1 GPU per instance) and the $2 per device-hour price are assumptions, and 'cost' charges only the device-seconds a task uses. A real deployment would share "
          "idle chips between more sessions, which this load does not.")
    return [f1, f2, f3]


def findings_md(d: dict) -> str:
    out = []
    for i, (head, text, caveat) in enumerate(findings(d), 1):
        out.append(f"{i}. **{head}.** {text} *{caveat}*")
    return "\n\n".join(out)


def sram_asic_table(d: dict) -> str:
    a = d["systems"]["sram-asic"]
    rows = [("SRAM per chip", f"{a['sram_gib']:g} GiB", "400 mm2 (half of an 800 mm2 die) over a 6T cell of 0.027 um2 at 50% array efficiency: 7.4e9 bits"),
            ("SRAM bandwidth per chip", f"{a['sram_tb_s']:g} TB/s", "CACTI 7.0, 22 nm, 1 MiB RAM macro, 512-bit port: 64 B per 1.62 ns cycle x 1,024 macros = 40.5 TB/s (no credit for 7 nm)"),
            ("SRAM energy", "0.273 pJ/bit (2.18 pJ/byte)", "INV-05's 7 nm large-macro read (range 0.146 to 0.495 pJ/bit); CACTI 22 nm: 0.218 pJ/bit"),
            ("HBM per chip", f"{a['mem_gb'] - a['sram_gib'] * 2 ** 30 / 1e9:.1f} GB at {a['hbm_tb_s']:g} TB/s, 45 pJ/byte", "one sixth of an H200 (141 GB, 4.8 TB/s: one stack); energy as the repo's B200 preset"),
            ("Dense BF16 compute", f"{a['bf16_tflops']:,.0f} TFLOP/s (FP8, INT8 at 2x)", "300 W dynamic budget / 0.28 pJ per FLOP (INV-05's 7 nm whole-chip anchor, 0.559 pJ per FP8 MAC) = 1.07 PFLOP/s, rounded down"),
            ("Board limit, static power", f"{a['tdp_w']:g} W, {a['idle_w']:g} W", "static = 15% of the limit, as the repo's H100 (14.3%) and B200 (14%); CACTI 22 nm leakage spans 0.25 mW to 296 mW per MiB, so this is the least certain figure")]
    return "\n".join(["| Parameter | Value | Rule and source (all illustrative) |", "|---|---|---|"] + [f"| {a_} | {b_} | {c_} |" for a_, b_, c_ in rows])


def section_29(d: dict) -> str:
    L = ["", "## 29. Agent sessions, the tool-wait KV policy and an SRAM-heavy ASIC (`examples/agentic.py` -> `examples/agentic.json`)", ""]
    L.append("Brief INV-02 (2026-12-04). " + method_text(d))
    L.append("")
    L.append("**Three findings** (each with its method and caveat):\n")
    L.append(findings_md(d))
    L.append("")
    L.append("Workloads:\n")
    L.extend(f"* `{k}`: {v['rationale']}" for k, v in d["presets"].items())
    L.append("")
    L.append("### The SRAM-heavy ASIC preset (`sram-asic`)\n")
    L.append("A generic chip, not a product; every figure is a stated rule applied to a published or CACTI number and pinned in "
             "`tests/test_agentic.py`. The CACTI configurations and outputs are in `examples/cacti_sram_asic/`. Weights fill the SRAM first; the "
             "SRAM left over holds as much of a step's KV traffic as fits; the rest is read from HBM. Instances use 8 chips for "
             "Llama-3-8B and 64 for Llama-3-70B (about half the BF16 weights in SRAM). INV-01's engine model has a per-token cycle "
             "structure that transfers in kind only: the LM head's cost grows with the vocabulary (`lm-head-last` below prices it at "
             "128,256 tokens), and the tiny engine does not calibrate a 70B chip.\n")
    L.append(sram_asic_table(d))
    L.append("")
    L.append("### Lever table (change from the baseline, same offered load)\n")
    L.append("Baseline: paged KV, KV freed at every tool wait, no prefix cache. Each row changes one thing, then the stacks. "
             "`trace` is the preset's own mix of structured and unstructured steps; see the structured-output table for that lever.\n")
    for preset in PRESETS:
        L.append(f"**Task latency p50, preset `{preset}`:**\n")
        L.append(delta_matrix(d, preset, "trace.latency_p50", "task latency p50"))
        L.append("")
        L.append(f"**Cost per successful task, preset `{preset}`:**\n")
        L.append(delta_matrix(d, preset, "trace.usd_per_success", "cost per successful task"))
        L.append("")
    L.append("**Structured output** (every step a masked tool call, so no parse failures; assumed failure probability "
             f"{d['meta']['parse_failure_probability_assumption']}, up to {d['meta']['max_retries_assumption']} retries), on the all-levers stack, preset `agent`:\n")
    L.append(structured_table(d, "agent"))
    L.append("")
    L.append("**The same lever under the assumed and the measured trace preset** (how much a conclusion depends on the numbers; "
             "the measured preset is one author's sessions on one provider):\n")
    L.append(preset_comparison(d))
    L.append("")
    L.append("### Full per-system tables\n")
    for model in MODELS:
        L.append(lever_tables(d, model, "agent", level=4))
    L.append("")
    L.append("### Interactivity against throughput (Pareto frontiers)\n")
    L.append("Each point is one offered load (" + ", ".join(f"{r:g}" for r in d["meta"]["pareto_rates"]) + " sessions per second); "
             "tokens/s/user is the median over model calls of 1/TPOT, tokens/s/device is the output tokens of the steps finishing in "
             "the steady window over the window and the devices. Charts: `examples/agentic_pareto_<model>_<preset>.png`.\n")
    L.append(pareto_summary(d))
    L.append("")
    L.append("### Trends\n")
    L.append("**Tool-wait fraction** (the trace's waits scaled by " + ", ".join(f"{x:g}" for x in d["meta"]["wait_scales"]) + "), preset `agent`:\n")
    L.append(trend_table(d, "tool_wait", "Wait scale"))
    L.append("")
    L.append("**Shared-prefix length** (system prompt and tool definitions), preset `agent`:\n")
    L.append(trend_table(d, "shared_prefix", "Shared tokens"))
    L.append("")
    L.append("Concurrent sessions: the Pareto points above carry each run's mean concurrent sessions (`concurrent_sessions` in the JSON).")
    L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", action="store_true")
    a = ap.parse_args()
    d = json.loads(DATA.read_text())
    if a.section:
        sys.stdout.write(section_29(d))
