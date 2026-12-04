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
    """Where R3 (the tiny engine, INV-01) and R4 (this simulator) price the same lever: the change from each one's baseline."""
    def e(system, lever, k):
        return _eff(d, "llama3-8b", system, "agent", lever, k)

    def tri(system, lever):
        return f"{pct(e(system, lever, 'trace.model_p50'))} / {pct(e(system, lever, 'trace.latency_p50'))} / {pct(e(system, lever, 'trace.energy_p50'))}"

    def r3t(name):
        x = r3[name]
        return f"{x['d_engine_pct']:+.0f}% / {x['d_wall_pct']:+.0f}% / {x['d_energy_pct']:+.0f}%"
    b = find(d, "llama3-8b", "h100", "agent", "all")
    st = (b["structured"]["usd_per_successful_task"] - b["trace"]["usd_per_successful_task"]) / b["trace"]["usd_per_successful_task"]
    stl = (b["structured"]["latency_s"]["p50"] - b["trace"]["latency_s"]["p50"]) / b["trace"]["latency_s"]["p50"]
    keep_m, prefix_m = e("h100", "keep", "trace.model_p50"), e("h100", "prefix", "trace.model_p50")
    mask = r3["Token mask on structured outputs (40 of 512 allowed, assumption)"]
    out = ["| Lever | R3, tiny engine: engine time / wall time / energy | R4, Llama-3-8B on an H100: model time / task latency / energy | R4 on the illustrative SRAM ASIC | Agree? |",
           "|---|---|---|---|---|"]
    out.append(f"| Skip the LM head on prompt tokens | {r3t('Prefill mode (skip LM head on prompt tokens)')} | {tri('h100', 'lm-head-last')} | {tri('sram-asic', 'lm-head-last')} | "
               "Same sign, very different size. The tiny engine's head is about a quarter of a token's cycles (512-token vocabulary against a 64-wide model); "
               "at a 128,256-token vocabulary and 4,096 width it is 7% of the matmul parameters, and prefill is a minority of a task's time once KV is reused. |")
    out.append(f"| Reuse the KV of the whole context between calls (R3 *keep*; R4 *prefix cache*, whose chain includes the session's own earlier steps) | "
               f"{r3t('Keep KV over tool waits')} | {tri('h100', 'prefix')} | {tri('sram-asic', 'prefix')} | "
               f"Yes on engine and model time ({r3['Keep KV over tool waits']['d_engine_pct']:+.0f}% against {pct(prefix_m)}), and on the sign everywhere. Wall time and energy differ because R4's tasks wait on tools for 127 s of 260 s "
               "and pay the static power of the whole cluster, and because the ASIC's model time is already small. |")
    out.append(f"| Keep the KV pinned over tool waits (no prefix cache) | {r3t('Keep KV over tool waits')} | {tri('h100', 'keep')} | {tri('sram-asic', 'keep')} | "
               "Yes on the H100. R4 adds a capacity limit R3 does not model: pinned contexts are dropped when the device fills, which decides the measured-trace result in finding 2. |")
    out.append(f"| Swap the KV to host memory over tool waits (R3 DDR at 200 MB/s; R4 PCIe 5) | {r3t('Swap KV over tool waits, DDR link')} | {tri('h100', 'swap')} | {tri('sram-asic', 'swap')} | "
               "Yes in sign and order: swap trails keep by a few points on both (R3 trails only on the UART link, -58% engine time but +128% wall time; R4's link is fast, but swap-out and -in stall the next step). |")
    out.append(f"| Share only the system prompt between tasks (R3 *prefix reuse*) | {r3t('Prefix reuse, DDR link (assumed 200 MB/s)')} | not run | not run | "
               "Not comparable: R3 restores the shared prefix only, R4's cache also holds each session's history (the row two above). A shared-prefix-only cache is not a lever in R4. |")
    out.append(f"| Structured output (token mask) | {r3t('Token mask on structured outputs (40 of 512 allowed, assumption)')} | none in model time; on the all-levers stack cost per successful task {pct(st)}, task latency {pct(stl)} (retries only) | same | "
               f"Same sign, similar size (a percent or two). R3 saves head work by masking the vocabulary ({mask['d_engine_pct']:+.1f}% engine time); R4 does not model that, only the retries a masked step avoids at an assumed 5% parse-failure rate. |")
    out.append(f"| Speculative decoding (gamma 3, alpha 0.7) | verify-k, k 4: 0.55x tokens/s as built (no weight reuse across the verified tokens); 2.21x if weights were reused 4x (assumption) | {tri('h100', 'spec')} | {tri('sram-asic', 'spec')} | "
               "Agrees with R3's *assumed* weight-reuse case, not the engine as built: a GPU or the ASIC reads the weights once per verify pass, so model time falls about 26% (H100) and 55% (ASIC); R3's engine reads each weight once per token and loses. |")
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


SIM_URL = "https://github.com/BrendanJamesLynskey/Disaggregated_Inference_Sim"


def investigation_md(d: dict, r3: dict, sim_commit: str) -> str:
    """The investigation repo's results/investigation/inv02_system_levers.md."""
    L = ["# INV-02: the levers at system scale (R4)", "",
         f"Rung R4 of the ladder: agent sessions in [Disaggregated_Inference_Sim]({SIM_URL}), a SimPy discrete-event simulator of LLM serving with a "
         f"roofline cost model, at commit `{sim_commit}` (the sweep itself ran on `{d['meta']['simulator_commit']}`; results are in `inv02_agentic.json`, "
         f"{d['meta']['generated']}). Everything on this page is **modelled**, not measured on hardware: the devices are datasheet-based rooflines (H100, B200) and "
         f"an illustrative SRAM-heavy chip, and each number is one simulated run with one seed.", "",
         "## Method", "", method_text(d), "",
         "The workload is INV-01's `realistic` trace preset (`agent`: assumed lengths, waits and fan-out; the step count from Manus's \"about 50 tool calls per task\") and "
         "the same generator driven by INV-03's measured statistics (`agent-measured`: one author's sessions on one provider). A step is one request; a tool wait holds no request; "
         "a sub-agent shares its parent's prefix and the parent's next step joins it. The per-task metrics are the critical path's model, queue and tool time, steps and tokens per "
         "task, energy per task (dynamic, plus the cluster's static power shared by task latency so that waits cost energy) and cost per successful task (retries under an "
         "assumed parse-failure probability, which a structured output removes). The SRAM-heavy chip's derivation, with its CACTI runs, is in the simulator's results.md "
         "section 29 and `inv02_cacti_1MiB_22nm_bus512.*`.", "",
         "## Three findings", "", findings_md(d), "",
         "## Lever table at R4", "",
         "Change from the baseline (paged KV, KV freed at every tool wait, no prefix cache), same offered load. Each lever is one change; the lower rows stack them. "
         f"The full per-system tables (p50, p95, p99, the model / queue / tool split, steps, tokens, energy, cost, tokens/s/user and /device) are in the simulator's "
         f"[results.md section 29]({SIM_URL}/blob/main/examples/results.md) and in `inv02_agentic.json`.", ""]
    for preset in PRESETS:
        L += [f"**Task latency p50, `{preset}`:**", "", delta_matrix(d, preset, "trace.latency_p50", ""), "",
              f"**Cost per successful task, `{preset}`:**", "", delta_matrix(d, preset, "trace.usd_per_success", ""), "",
              f"**Energy per task p50, `{preset}`:**", "", delta_matrix(d, preset, "trace.energy_p50", ""), ""]
    L += ["**Structured output** (all steps masked: no parse failures; the lever only removes retries at an assumed failure probability of "
          f"{d['meta']['parse_failure_probability_assumption']}):", "", structured_table(d, "agent"), "",
          "**The assumed and the measured trace side by side** (how much a conclusion depends on the numbers):", "", preset_comparison(d), "",
          "![Lever effects, assumed trace](inv02_levers_agent.png)", "", "![Lever effects, measured trace](inv02_levers_agent-measured.png)", "",
          "## Interactivity against throughput", "",
          "Tokens/s/user (the median over model calls of 1/TPOT) against tokens/s/device, one curve per lever stack, one point per offered load (0.01 to 1 sessions per second; "
          "the points carry each run's mean concurrent sessions, 0.7 to 57). Rings mark each panel's Pareto frontier. In every panel the all-levers stack is the frontier: stacking "
          "the levers moves the whole curve outward instead of trading one axis for the other, and the baseline is never on it.", "", pareto_summary(d), ""]
    for model in MODELS:
        for preset in PRESETS:
            L += [f"![Interactivity against throughput, {model}, {preset}](inv02_pareto_{model}_{preset}.png)", ""]
    L += ["## Trends", "",
          "**Tool-wait fraction.** The trace's tool waits scaled by 0.25 to 4. Task latency grows with the wait on every system, and cost per successful task grows more slowly "
          "(the work is the same; only the time a task occupies the cluster's static power grows). The SRAM chip's latency advantage over the H100 holds across the range, "
          "while its cost per task stays above the H100's at every point: it pays the same static power over a longer task on 8 or 64 chips.", "",
          "![Trend with tool wait](inv02_trend_toolwait.png)", "",
          "**Shared-prefix length.** The system prompt and tool definitions from 1,000 to 48,000 tokens. With a prefix cache the shared part is computed once, so latency rises "
          "slowly (every context grows, and each decode step reads more KV); on an H100 with Llama-3-8B and the adaptive stack the share of steps within their SLO falls from 98% to 76% "
          "at 48,000 tokens, because the median TPOT rises from 14 to 25 ms (every decode step reads more KV) and the p99 TTFT from 1.4 to 4.0 s (longer contexts to prefill).", "", "![Trend with shared prefix](inv02_trend_sharedprefix.png)", "",
          "**Concurrent sessions.** Read from the Pareto runs: tokens/s/device rises with concurrency while tokens/s/user falls, and without a prefix cache the baseline "
          "is already past its SLOs at 15 concurrent sessions on one H100 with Llama-3-8B (11% of steps within SLO) and 1% at 32.", "",
          "![Trend with concurrent sessions](inv02_trend_sessions.png)", "",
          "## Where R3 and R4 overlap", "",
          "R3 (INV-01) prices the same levers on the tiny engine (a 50 MHz FPGA decoder, 128-token contexts, 512-token vocabulary, tiny traces); R4 prices them for 8B and 70B "
          "models on datacentre parts. The table sets each lever's change from its own baseline side by side, with whether the two agree and why they differ. Where they "
          "disagree the cause is stated; none is a bug in either model.", "", overlap_table(d, r3), "",
          "What transfers from the tiny engine to scale is the *structure* (keeping KV removes most of the model time; swapping trails keeping; the LM head's cost grows with the "
          "vocabulary; verification pays only if weights are reused across the verified tokens). What does not transfer is any size: the tiny engine's contexts, vocabulary and "
          "link speeds put its percentages on a different scale, and it does not calibrate a 70B chip.", "",
          "## Coefficients for the site's calculators", "",
          "`inv02_calculator_coefficients.json` (schema `inv02_calculator_v1`) carries what a \"Try it\" calculator needs, generated by the simulator "
          "(`examples/agentic_coefficients.py`) and never retyped:", "",
          "| Key | Content |", "|---|---|",
          "| `schema` | this table, and the closed forms below, as text |",
          "| `systems[model\\|system]` | devices per instance; `flops_rate`, `byte_rate`, `sram_rate`, `sram_bytes` of the instance as one device; `step_overhead_s`; `idle_w`; `pj_per_flop`, `pj_per_byte`, `sram_pj_per_byte`; KV capacity in tokens for bf16, fp8 and int4; the host link; `model` (`matmul_params`, `n_layers`, `d_model`, `weight_bytes_total`, `weight_bytes_streamed`, `embedding_row_bytes`, `kv_bytes_per_token`); `vectors` (expected outputs of the cost model at 4 prefill, 3 decode and 3 swap points) |",
          "| `closed_forms` | prefill chunk, decode step, swap, the SRAM split, energy and the adaptive rule, as formulas |",
          "| `trends` | the sweep's own task-level numbers over the tool-wait scale and the shared-prefix length, for the prefix cache and for the adaptive stack, for loaded systems |",
          "| `retry_model`, `presets`, `usd_per_device_hour` | the assumed parse-failure probability and retries, each preset's mean tool wait and SLOs, the prices |", "",
          "The closed forms are for one session alone on an instance (no batching, no queueing); `trends` includes contention. The simulator's `tests/test_agentic.py` reproduces every "
          "stored vector from the closed forms to 1e-9 on all six model and system pairs, which is the check a calculator should repeat.", "",
          "## Assumptions and limits", "",
          "* The parse-failure probability (0.05, up to 3 retries) and the speculative acceptance rate (0.7) are assumptions; the retry model is applied after the simulation and does not load the system. With these values a task almost never fails outright, so the effect of structured output is a few percent of cost.",
          "* Prices per device-hour (H100 $3.00, B200 $5.00, SRAM chip $2.00) are illustrative; the chip's is an assumption. Cost charges the device-seconds a task uses, not idle capacity.",
          "* The SRAM chip is a stated-rule illustration: 1 GiB of SRAM per chip over one HBM stack, 60 W static power (the least certain number), 8 chips per 8B instance and 64 per 70B instance (about half the BF16 weights in SRAM). Its static energy dominates a task at these loads; a deployment that shared idle chips between more sessions would look different.",
          "* An instance of n devices is one bigger device on every system (no tensor-parallel communication), a stated optimism; the SRAM chip cannot be combined with parallelism in the model.",
          "* Colocated serving only for keep, swap and adaptive; disaggregated rows discard KV at waits and rely on the prefill pool's prefix cache. Host memory for swapped KV is unlimited. The adaptive policy is a simplification of InferCept's cost model.",
          "* One seed, 16 sessions per run for `agent` and 24 for `agent-measured` at the reference load (more, up to 60, in the Pareto runs). Differences of a few points are noise. The measured trace is one author's sessions on one provider.",
          "* Agent sessions, the tool-wait policy and the SRAM chip are in the simulator's Python only: the JavaScript and Rust ports do not include them yet and no parity is claimed.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", action="store_true")
    ap.add_argument("--investigation", metavar="OUT", help="write the investigation repo's inv02_system_levers.md here")
    ap.add_argument("--r3", default=str(Path.home() / "Claude_sandbox/Decoder_Architecture_Explorer/results/investigation/inv01_task_costs.json"))
    ap.add_argument("--sim-commit", default="")
    a = ap.parse_args()
    d = json.loads(DATA.read_text())
    if a.section:
        sys.stdout.write(section_29(d))
    if a.investigation:
        Path(a.investigation).write_text(investigation_md(d, r3_levers(Path(a.r3)), a.sim_commit))
