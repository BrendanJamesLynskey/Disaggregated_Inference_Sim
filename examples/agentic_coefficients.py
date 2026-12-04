"""Coefficients for the "Try it" calculators of the investigation site (brief INV-02) -> examples/agentic_coefficients.json.

    python examples/agentic_coefficients.py            # reads examples/agentic.json, writes examples/agentic_coefficients.json

Nothing here is retyped by hand: the roofline parameters come from ``CostModel``, the test vectors from calling it, the
trend tables from the sweep. A calculator written against this file reproduces ``CostModel`` at the stored vectors (the
site's check does this at three or more points per system and model) and shows the sweep's own numbers for loaded systems.
The closed forms are those of hardware.py (``prefill`` / ``step_mixed`` / ``decode_sum``); the schema is documented in
``SCHEMA`` below and copied into the output.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

import agentic as A  # noqa: E402
from disagg_sim.hardware import DEVICE_PRESETS, LINKS, CostModel, QUANT_FORMATS  # noqa: E402

SCHEMA = {
    "version": "inv02_calculator_v1",
    "systems[model|system]": "one instance of the sweep: devices (per instance), the roofline rates of the instance as one "
                             "bigger device, the SRAM level (zero on the GPUs), power coefficients, KV capacity",
    "closed_forms": {
        "weight_bytes_read(t)": "weight_bytes_streamed + t x embedding_row_bytes (the layers and the LM head are read in full, "
                                "the input embedding is a row lookup per token); weight_bytes_total is what the weights occupy",
        "step": "time = max(flops / flops_rate, mem_time) + step_overhead_s; mem_time = bytes / byte_rate for a one-level "
                "device, max(bytes_sram / sram_rate, bytes_dram / byte_rate) with the split below for sram-asic",
        "prefill_chunk(p0, c)": "flops = 2 matmul_params c + 2 n_layers d_model c (2 p0 + c + 1) [prefill_lm_head='all']; "
                                "bytes = weight_bytes_read + (p0 + c) kv_bytes_per_token; a prefill of a context of n tokens "
                                "is prefill_chunk(0, n); the new tokens after a cached prefix of p0 tokens are prefill_chunk(p0, c)",
        "decode_step(ctx, batch)": "flops = 2 matmul_params batch + 4 n_layers d_model (ctx + batch); "
                                   "bytes = weight_bytes_read + (ctx + batch) kv_bytes_per_token; ctx is the total cached "
                                   "context of the batch",
        "swap(tokens)": "seconds = blocks x host_latency_s + bytes / host_bandwidth_Bps, bytes = tokens kv_bytes_per_token, "
                        "blocks = ceil(tokens / 16); out and back are each this; added to the next step of the instance",
        "sram_split": "weights fill the SRAM first: from_sram = weight_bytes_read x min(1, sram_bytes / weight_bytes_total) + "
                      "min(kv_bytes, max(0, sram_bytes - weight_bytes_total)); the rest from the DRAM",
        "energy": "dynamic J = flops x pj_per_flop + bytes x pj_per_byte (sram-asic: + bytes_sram x sram_pj_per_byte for the "
                  "SRAM share); static J = idle_w x seconds",
        "adaptive_waste": "keep = priv x expected_wait; swap = 2 swap(priv_units) x (others + priv); discard = "
                          "prefill_chunk(covered, priv).time x (others + priv); priv = context tokens beyond the cached "
                          "prefix, others = tokens resident in the other running requests; the smallest wins (ties: keep, "
                          "swap, discard)",
    },
    "vectors": "expected outputs of CostModel for the calculators to reproduce: prefill_chunk, decode_step, swap",
    "trends": "the sweep's own task-level numbers at the reference load (sessions/s) over the tool-wait scale and the shared "
              "prefix length, for the baseline-with-prefix-cache and the adaptive stack; use these for a loaded system, the "
              "closed forms are for one session alone",
    "limits": "closed forms are one session alone on an instance (no batching, no queueing); the trends include contention",
}


def system_block(model: str, system: str) -> dict:
    cfg = A.make_cfg(model, system, "base", "agent")
    n = cfg.devices_per_instance
    cm = CostModel(cfg.model, cfg.device, n, cfg.step_overhead)
    m, d = cfg.model, cfg.device
    host = LINKS["pcie5"]
    out = {"devices_per_instance": n, "system": d.name, "flops_rate": cm.flops_rate, "byte_rate": cm.byte_rate,
           "step_overhead_s": cm.step_overhead, "idle_w": cm.idle_w, "pj_per_flop": d.pj_per_flop,
           "pj_per_byte": d.pj_per_byte, "sram_bytes": d.sram_bytes * n, "sram_rate": cm.sram_rate if cm.tiered else 0.0,
           "sram_pj_per_byte": d.sram_pj_per_byte, "mem_capacity_bytes": d.mem_capacity * n,
           "kv_capacity_tokens": {fmt: CostModel(replace(m, kv_bytes=QUANT_FORMATS[fmt]), d, n).kv_capacity_tokens
                                  for fmt in ("bf16", "fp8", "int4")},
           "host_link": {"name": host.name, "bandwidth_Bps": host.bandwidth, "latency_s": host.latency,
                         "block_tokens": 16, "pj_per_bit": host.pj_per_bit}}
    pf = [(0, 4096), (0, 32768), (30000, 1500), (100000, 800)]
    dc = [(8 * 20000, 8), (1 * 60000, 1), (32 * 8000, 32)]
    vec = {"prefill_chunk": [], "decode_step": [], "swap": []}
    for p0, c in pf:
        s = cm.step_mixed(0, 0, [(p0, c, True)]) if p0 else cm.prefill([c])
        s2 = cm.step_mixed(0, 0, [(p0, c, True)])
        vec["prefill_chunk"].append({"p0": p0, "c": c, "time_s": s2.time, "flops": s2.flops, "bytes": s2.bytes,
                                     "dynamic_j": s2.energy, "bound": s2.bound})
    for ctx, b in dc:
        s = cm.decode_sum(ctx, b)
        vec["decode_step"].append({"ctx": ctx, "batch": b, "time_s": s.time, "flops": s.flops, "bytes": s.bytes,
                                   "dynamic_j": s.energy, "bound": s.bound})
    for toks in (1000, 20000, 100000):
        nbytes = toks * m.kv_bytes_per_token
        blocks = -(-toks // 16)
        vec["swap"].append({"tokens": toks, "seconds": blocks * host.latency + nbytes / host.bandwidth})
    out["vectors"] = vec
    out["model"] = {"name": m.name, "matmul_params": m.matmul_params, "layer_params": m.layer_params,
                    "n_layers": m.n_layers, "d_model": m.d_model, "vocab": m.vocab,
                    "weight_bytes_total": m.weight_bytes_total, "weight_bytes_streamed": m.weight_bytes_streamed,
                    "embedding_row_bytes": m.embedding_row_bytes,
                    "kv_bytes_per_token": {fmt: m.kv_bytes_per_token / m.kv_bytes * QUANT_FORMATS[fmt]
                                           for fmt in ("bf16", "fp8", "int4")}}
    return out


def main():
    src = ROOT / "examples" / "agentic.json"
    data = json.loads(src.read_text())
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = {"schema": SCHEMA, "meta": {"generated": str(date.today()), "simulator_commit": commit,
                                       "sweep_commit": data["meta"]["simulator_commit"], "source": "examples/agentic.json",
                                       "illustrative": "sram-asic and every price are illustrative; see the simulator README"},
           "systems": {f"{m}|{s}": system_block(m, s) for m in A.MODELS for s in A.SYSTEMS},
           "presets": {k: {"mean_tool_wait_s": v["mean_tool_wait_s"], "ttft_slo": v["ttft_slo"], "tpot_slo": v["tpot_slo"]}
                       for k, v in data["presets"].items()},
           "retry_model": {"p_parse_assumption": data["meta"]["parse_failure_probability_assumption"],
                           "max_retries_assumption": data["meta"]["max_retries_assumption"],
                           "rule": "an unstructured step fails to parse with probability p and is retried; a structured "
                                   "(masked) step never fails; expected attempts of an unstructured step "
                                   "(1 - p^(R+1)) / (1 - p), cost per successful task = total cost / successes"},
           "reference_rate_sessions_per_s": data["meta"]["reference_rate_sessions_per_s"],
           "usd_per_device_hour": data["meta"]["usd_per_device_hour"],
           "trends": {"tool_wait": [], "shared_prefix": []}}
    for key in ("tool_wait", "shared_prefix"):
        for p in data["trends"][key]:
            out["trends"][key].append({"model": p["model"], "system": p["system"], "lever": p["lever"],
                                       "x": p.get("wait_scale", p.get("shared_prefix_tokens")),
                                       "tool_wait_frac": p["tool_wait_frac"],
                                       "latency_s": p["trace"]["latency_s"], "usd_per_successful_task": p["trace"]["usd_per_successful_task"],
                                       "energy_j_p50": p["trace"]["energy_j"]["p50"], "tok_s_user_p50": p["tok_s_user_p50"],
                                       "tok_s_device": p["tok_s_device"]})
    dest = ROOT / "examples" / "agentic_coefficients.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
