"""Where one session's time per token goes (brief INV-47b): the decode step of one session on each design point, split into its terms.

    python examples/inv47b_step_trace.py            # table of terms, 8B and 70B, capacity-first, speed-first, B200 -> inv47b_step_trace.json
    python examples/inv47b_step_trace.py --sweep    # speed-first and B200 single-session speed against the per-step link latency

Method. The job is INV-47's single-session job (``latency_at_concurrency.job_of(size, design, "AGS-1I", 1, 1)``). The run is real; the decode steps
it takes are read from ``CostModel.step_mixed`` (context, batch, seconds) and the terms are re-computed from the same arithmetic as
``CostModel._parallel`` / ``_parallel_overlap`` (hardware.py) and must add up to the step's seconds (``terms`` raises if not).
Terms of one step of one row (batch 1), per pipeline stage s of pp:

    roofline_s  = max(flops_s / flops_rate, weight+KV bytes read per tier / its rate)      the chip's compute and memory, ``step_time_raw``
    ar_lat      = n_ar x 2 (tp - 1) x link.latency          n_ar = 2 x layers per stage (Megatron tensor parallel: two all-reduces a layer)
    ar_bw       = n_ar x 2 (tp - 1) / tp x act / link.bandwidth         act = d_model x 2 bytes for one token
    hop         = act / bandwidth + latency, after every stage but the last          (zero with one stage)
    overhead    = ``step_overhead`` once per step (0.5 ms: scheduler and kernel launch)
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import latency_at_concurrency as L  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import disagg_sim.hardware as hw  # noqa: E402
import disagg_sim.sim as S  # noqa: E402

OUT = HERE / "inv47b_step_trace.json"
DESIGNS = ("capacity", "speed", "b200")
LAT_US = (5.0, 2.0, 1.0, 0.5, 0.2)          # per-step link latency of the sweep; 5 us is the simulator's default for every NVLink preset


def link_name(base: str, lat_us: float) -> str:
    """The base link with another per-step latency, registered in ``hardware.LINKS`` (the simulator's default entries are untouched)."""
    if lat_us == hw.LINKS[base].latency * 1e6:
        return base
    key = f"{base}@{lat_us:g}us"
    hw.LINKS.setdefault(key, replace(hw.LINKS[base], name=f"{hw.LINKS[base].name}, {lat_us:g} us per step", latency=lat_us * 1e-6))
    return key


def terms(cm: "hw.CostModel", ctx: int) -> dict:
    """The terms of one decode step (batch 1, ``ctx`` cached positions) in seconds; raises if they do not add up to ``step_mixed``."""
    m, p, d = cm.model, cm.parallel, cm.device
    tp, pp = p.tp, p.pp
    cost = cm.step_mixed(ctx, 1, [])
    flops = 2 * m.matmul_params + 4 * m.n_layers * m.d_model * (ctx + 1)
    wbytes = m.weight_bytes_read(1)
    obytes = (ctx + 1) * m.kv_bytes_per_token
    head_b = m.vocab * m.d_model * m.weight_bytes
    emb_b = m.embedding_row_bytes
    layer_b = max(0.0, wbytes - head_b - emb_b)
    head_f = min(flops, 2.0 * m.vocab * m.d_model)
    link = cm.scale_up_link
    act = m.d_model * 2.0
    layers = m.n_layers // pp
    n_ar = 2 * layers if tp > 1 else 0
    ar_lat = n_ar * 2 * (tp - 1) * link.latency
    ar_bw = n_ar * 2 * (tp - 1) / tp * act / link.bandwidth if tp > 1 else 0.0
    hop = (act / link.bandwidth + link.latency) if pp > 1 else 0.0
    fw = fo = 0.0
    if cm.tiered:
        sw = cm._split(wbytes, wbytes)[0]
        so = cm._split(wbytes, wbytes + obytes)[0] - sw
        fw, fo = sw / wbytes, (so / obytes if obytes else 0.0)
    roof = {}
    tc_s = tm_s = 0.0
    for kind, count in ((("first", 1), ("mid", pp - 2), ("last", 1)) if pp > 1 else (("first", 1),)):
        if count <= 0:
            continue
        wb_s = layer_b / pp + (emb_b if kind == "first" else 0.0) + (head_b if kind == "last" else 0.0)
        ob_s = obytes / pp
        fl_s = (flops - head_f) / pp + (head_f if kind == "last" else 0.0)
        if pp == 1:                                    # the non-pipelined path of ``_parallel`` (one slot: the whole pass on tp chips)
            wb_s, ob_s, fl_s = wbytes, obytes, flops
        tiers = (wb_s * fw + ob_s * fo, wb_s * (1 - fw) + ob_s * (1 - fo)) if cm.tiered else None
        t = cm.stage.step_time_raw(fl_s, wb_s + ob_s, tiers)[0]
        tc = fl_s / cm.stage.flops_rate
        tm = (max(tiers[0] / cm.stage.sram_rate, tiers[1] / cm.stage.byte_rate) if tiers else (wb_s + ob_s) / cm.stage.byte_rate)
        roof[kind] = (t, tc, tm, count)
    roofline = sum(t * c for t, _, _, c in roof.values())
    compute = sum(tc * c for _, tc, _, c in roof.values())
    memory = sum(tm * c for _, _, tm, c in roof.values())
    out = {"ctx": ctx, "tp": tp, "pp": pp, "chips": tp * pp, "layers_per_stage": layers, "n_allreduce_per_stage": n_ar,
           "link": link.name, "link_latency_us": link.latency * 1e6,
           "roofline_ms": roofline * 1e3, "of_which_compute_ms": compute * 1e3, "of_which_memory_ms": memory * 1e3,
           "allreduce_latency_ms": pp * ar_lat * 1e3, "allreduce_bandwidth_ms": pp * ar_bw * 1e3,
           "hops_ms": (pp - 1) * hop * 1e3, "step_overhead_ms": cm.step_overhead * 1e3}
    out["allreduces_per_token"] = n_ar * pp
    out["allreduce_us_each"] = 2 * (tp - 1) * link.latency * 1e6 + (ar_bw / n_ar * 1e6 if n_ar else 0.0)
    out["device"] = {"name": d.name, "peak_pflops_bf16": d.peak_flops / 1e15, "flops_eff": d.flops_eff, "compute_speedup": cm.compute_speedup, "mem_bw_tb_s": d.mem_bw / 1e12,
                     "sram_bw_tb_s": d.sram_bw / 1e12, "bw_eff": d.bw_eff, "sram_gib": d.sram_bytes / 2**30}
    out["weights_gb_total"] = wbytes / 1e9
    out["weights_gb_per_chip"] = wbytes / (tp * pp) / 1e9
    out["kv_gb_read_per_token"] = obytes / 1e9
    out["flops_per_token_g"] = flops / 1e9
    out["sum_of_terms_ms"] = sum(out[k] for k in ("roofline_ms", "allreduce_latency_ms", "allreduce_bandwidth_ms", "hops_ms", "step_overhead_ms"))
    out["step_mixed_ms"] = cost.time * 1e3
    if abs(out["sum_of_terms_ms"] - out["step_mixed_ms"]) > 1e-6 * max(1.0, out["step_mixed_ms"]):
        raise AssertionError(f"terms {out['sum_of_terms_ms']:.6f} ms != step {out['step_mixed_ms']:.6f} ms")
    return out


def run_one(size: str, design: str, extra: dict | None = None) -> dict:
    """One session alone on the design: the run's own tokens per second and time per token, and the terms at the context of its decode steps."""
    job = dict(L.job_of(size, design, "AGS-1I", 1, 1), **(extra or {}))
    steps, cap = [], {}
    orig_mixed, orig_sim = hw.CostModel.step_mixed, mh.simulate

    def mixed(self, ctx, batch, chunks):
        if batch == 1 and not chunks:
            steps.append(ctx)
        return orig_mixed(self, ctx, batch, chunks)

    def sim(cfg, reqs):
        cap["cfg"], cap["reqs"] = cfg, reqs
        return orig_sim(cfg, reqs)

    hw.CostModel.step_mixed, mh.simulate = mixed, sim
    try:
        rec = L.measure(job)
    finally:
        hw.CostModel.step_mixed, mh.simulate = orig_mixed, orig_sim
    ctxs = sorted(steps)
    ctx = ctxs[len(ctxs) // 2]
    cm = S.Simulation(cap["cfg"], cap["reqs"][:1]).cost_for("colocated")
    t = terms(cm, ctx)
    t.update(tok_s_user_p50=rec["tok_s_user_p50"], tpot_ms_p50=rec["lat"]["tpot_ms_p50"], decode_steps=len(ctxs), job=job)
    t["run_minus_step_ms"] = t["tpot_ms_p50"] - t["step_mixed_ms"]
    return t


def main() -> None:
    sweep = "--sweep" in sys.argv
    res = {}
    for size in L.SIZES:
        for design in (DESIGNS if not sweep else ("speed", "b200", "capacity")):
            if not sweep:
                res[f"{size}/{design}"] = run_one(size, design)
                continue
            for lat in LAT_US:
                base = {"speed": "nvlink5", "b200": "nvlink5", "capacity": "nvlink5"}[design]
                res[f"{size}/{design}/{lat:g}us"] = run_one(size, design, {"link": link_name(base, lat)})
    for k, v in res.items():
        print(f"{k:22s} tok/s {v['tok_s_user_p50']:7.1f} tpot {v['tpot_ms_p50']:6.2f} ms | step {v['step_mixed_ms']:6.3f} = roof {v['roofline_ms']:.3f} "
              f"(mem {v['of_which_memory_ms']:.3f}, cmp {v['of_which_compute_ms']:.3f}) + AR lat {v['allreduce_latency_ms']:.3f} + AR bw {v['allreduce_bandwidth_ms']:.3f} "
              f"+ hops {v['hops_ms']:.3f} + ovh {v['step_overhead_ms']:.3f}  (tp {v['tp']} pp {v['pp']} ctx {v['ctx']}, run-step {v['run_minus_step_ms']:+.3f})")
    out = OUT if not sweep else HERE / "inv47b_step_trace_sweep.json"
    out.write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
