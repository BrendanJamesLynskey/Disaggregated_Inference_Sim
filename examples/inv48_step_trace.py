"""Where one session's time per token goes on the hybrid (brief INV-48, after INV-47b): the decode step of one session on the speed-first and hybrid chips, split into its terms.

    python examples/inv48_step_trace.py        # 70B and 8B, speed-first (INV-20's BF16 sizing), hybrid with one HBM stack and with the LPDDR5X pool, at 5, 2, 1 and 0.5 us per ring step -> inv48_step_trace.json

The same arithmetic as ``inv47b_step_trace.terms`` (which raises if the terms do not add up to ``step_mixed``); the job is the light-load run of INV-20's
cell (shape t = 0, 2% tool share, seed 1), the link latency per step the only thing that changes between rows.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import corrected_map as cm  # noqa: E402
import disagg_sim.hardware as hw  # noqa: E402
import disagg_sim.sim as S  # noqa: E402
import inv47b_step_trace as T  # noqa: E402
import inv48_hybrid as h  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import probe_audit as pa  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402

OUT = HERE / "inv48_step_trace.json"
LAT_US = (5.0, 2.0, 1.0, 0.5)


def run_one(size: str, design: str, lat_us: float) -> dict:
    cell = h.C70["70B shape t=0, 2% tool share"] if size == "70b" else h.C8["8B shape t=0, 2% tool share"]
    src = cm.src_of(cm.make_cache(), cell, 1)
    job = dict(pa.job_for(cell, design, src, "light", 1), link=T.link_name("nvlink5", lat_us))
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
        rec = sv.measure(job)
    finally:
        hw.CostModel.step_mixed, mh.simulate = orig_mixed, orig_sim
    ctxs = sorted(steps)
    ctx = ctxs[len(ctxs) // 2]
    cmod = S.Simulation(cap["cfg"], cap["reqs"][:1]).cost_for("colocated")
    t = T.terms(cmod, ctx)
    t.update(tok_s_user_p50=rec["tok_s_user_p50"], decode_steps=len(ctxs), job=job)
    return t


def main() -> None:
    res = {}
    for size in ("70b", "8b"):
        for design in ("speed", "hyb-hbm1", "hyb-lpddr"):
            for lat in LAT_US:
                r = run_one(size, design, lat)
                res[f"{size}/{design}/{lat:g}us"] = r
                print(f"{size}/{design}/{lat:g}us tok/s {r['tok_s_user_p50']:7.1f} step {r['step_mixed_ms']:.3f} ms = roof {r['roofline_ms']:.3f} + AR lat {r['allreduce_latency_ms']:.3f} + AR bw {r['allreduce_bandwidth_ms']:.3f} + hops {r['hops_ms']:.3f} + ovh {r['step_overhead_ms']:.3f} (tp {r['tp']} pp {r['pp']})")
    OUT.write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
