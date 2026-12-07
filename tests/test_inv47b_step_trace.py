"""Brief INV-47b (2026-12-07): `examples/inv47b_step_trace.py` splits one session's decode step into roofline, all-reduce latency, all-reduce bandwidth, stage hops
and the per-step overhead. The terms must add up to the simulator's own step seconds, the link latency must move only the latency terms, and the default
(INV47B_LINK_US unset) must leave every INV-47 job unchanged."""

import sys
from pathlib import Path

EX = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EX))
import inv47b_step_trace as tr  # noqa: E402
import latency_at_concurrency as lac  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import disagg_sim.sim as S  # noqa: E402


def cost_model(size, design, link=None):
    lac.um.register_mixes()
    job = dict(lac.job_of(size, design, "AGS-1I", 1, 1), **({"link": link} if link else {}))
    cfg, _ = mh.build_cfg(job)
    return S.Simulation(cfg, []).cost_for("colocated")


def test_terms_add_up_to_the_step_for_every_design_and_size():
    for size in ("8b", "70b"):
        for design in ("capacity", "speed", "b200"):
            for ctx in (1500, 27544):
                t = tr.terms(cost_model(size, design), ctx)            # raises when the sum differs from step_mixed
                assert abs(t["sum_of_terms_ms"] - t["step_mixed_ms"]) < 1e-6


def test_speed_first_70b_step_is_mostly_all_reduce_latency_at_the_default_link():
    t = tr.terms(cost_model("70b", "speed"), 27544)
    assert (t["tp"], t["pp"]) == (7, 16)
    assert t["allreduce_latency_ms"] > 0.85 * t["step_mixed_ms"]
    assert t["roofline_ms"] < 0.1 * t["step_mixed_ms"]


def test_link_latency_changes_only_the_latency_terms():
    a = tr.terms(cost_model("70b", "speed"), 27544)
    b = tr.terms(cost_model("70b", "speed", tr.link_name("nvlink5", 1.0)), 27544)
    assert b["roofline_ms"] == a["roofline_ms"] and b["step_overhead_ms"] == a["step_overhead_ms"]
    assert abs(b["allreduce_latency_ms"] - a["allreduce_latency_ms"] / 5) < 1e-9
    assert b["step_mixed_ms"] < a["step_mixed_ms"]


def test_the_default_leaves_jobs_unchanged():
    assert lac.LINK_US is None
    assert "link" not in lac.base_of("70b", "speed", "AGS-1I", 1)
