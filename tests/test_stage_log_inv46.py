"""Brief INV-46: the opt-in per-stage log of a pipeline-overlap instance (``Instance.stage_log_window``). Off by default and read-only; when on, each logged step carries
the micro-batch count, the period and the busy seconds of a first, a middle and a last stage, consistent with ``stage_busy_s``."""
import pytest

from disagg_sim.hardware import DEVICE_PRESETS, LLAMA3_8B, Parallel
from disagg_sim.sim import SimConfig, Simulation
from disagg_sim.workload import AGENT_WORKLOADS

PP = 4


def _run(window):
    w = AGENT_WORKLOADS["agent-measured"]
    cfg = SimConfig(model=LLAMA3_8B, device=DEVICE_PRESETS["h100"], devices_per_instance=PP, mode="colocated", n_colocated=1, kv_policy="paged",
                    ttft_slo=w.ttft_slo, tpot_slo=w.tpot_slo, parallel=Parallel(tp=1, pp=PP, pp_microbatches=PP))
    sim = Simulation(cfg, w.generate(0.1, 6, seed=1))
    inst = sim.colocated[0]
    inst.stage_log_window = window
    res = sim.run()
    return res, inst


def test_off_by_default_and_bit_identical_when_on():
    r0, i0 = _run(None)
    r1, i1 = _run((0.0, 1e9))
    assert i0.stage_log == [] and i1.stage_log
    assert [r.finish for r in r0.requests] == [r.finish for r in r1.requests]
    assert i0.stage_busy == i1.stage_busy and i0.compute_j == i1.compute_j


def test_logged_rows_match_the_instances_stage_busy_seconds():
    _, inst = _run((0.0, 1e9))
    assert len(inst.stage_log) == inst.steps
    busy = 0.0
    for start, step_s, mb, period, t_first, t_mid, t_last, dyn_w in inst.stage_log:
        assert 1 <= mb <= PP and 0 < period <= step_s + 1e-12 and dyn_w >= 0
        assert all(mb * t <= period * (1 + 1e-9) for t in (t_first, t_mid, t_last))       # a stage is never busy longer than the period
        busy += mb * (t_first + (PP - 2) * t_mid + t_last)
    assert busy == pytest.approx(inst.stage_busy, rel=1e-9)


def test_window_limits_the_rows():
    _, inst = _run((0.0, 0.0))
    assert inst.stage_log == []
    _, inst2 = _run((1.0, 2.0))
    assert all(1.0 <= row[0] < 2.0 for row in inst2.stage_log)
