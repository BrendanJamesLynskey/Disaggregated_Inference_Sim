"""Brief INV-10: ``Parallel.pp_microbatches`` (micro-batch pipelining across stages). See ``CostModel._parallel_overlap``."""

from dataclasses import replace

import pytest

from disagg_sim.hardware import (DEVICE_PRESETS, LINKS, LLAMA3_8B, LLAMA3_70B, Accelerator, CostModel, Link, LeverStepCost,
                                 Parallel)
from disagg_sim.sim import SimConfig, simulate
from disagg_sim.workload import AGENT_WORKLOADS

GB = 1e9
FREE = Link("free", bandwidth=1e30, latency=0.0, pj_per_bit=0.0)


@pytest.fixture(autouse=True)
def free_link(monkeypatch):
    monkeypatch.setitem(LINKS, "test-free", FREE)
    monkeypatch.setitem(LINKS, "test-slow", Link("slow", bandwidth=10 * GB, latency=20e-6, pj_per_bit=5.0))


DEV = Accelerator("t", peak_flops=1e15, mem_bw=2e12, mem_capacity=1e12, flops_eff=1.0, bw_eff=1.0, tdp_w=1e9, idle_w=10.0)
F, BW = DEV.peak_flops, DEV.mem_bw


def cost(model, pp, M, link="test-free", tp=1, overhead=0.0, **kw):
    par = Parallel(tp=tp, pp=pp, pp_microbatches=M, link=link, **kw)
    return CostModel(model, DEV, n_devices=tp * pp, parallel=par, step_overhead=overhead, enforce_tdp=False)


def hand_decode(m, pp, M, ctx, batch):
    """Independent hand computation of a decode step on tp=1, no link cost (the docstring's formula, written out)."""
    mb = min(M, batch)
    flops = 2 * m.matmul_params * batch + 4 * m.n_layers * m.d_model * (ctx + batch)
    head_f = 2 * m.vocab * m.d_model * batch
    kv = (ctx + batch) * m.kv_bytes_per_token
    layer_b = m.n_layers * m.params_per_layer * m.weight_bytes / pp
    head_b = m.vocab * m.d_model * m.weight_bytes
    emb_b = batch * m.d_model * m.weight_bytes / mb
    body_f = (flops - head_f) / (mb * pp)
    t_first = max(body_f / F, (layer_b + emb_b + kv / (mb * pp)) / BW)
    t_mid = max(body_f / F, (layer_b + kv / (mb * pp)) / BW)
    t_last = max((body_f + head_f / mb) / F, (layer_b + head_b + kv / (mb * pp)) / BW)
    ts = [t_first] + [t_mid] * (pp - 2) + [t_last]
    return max(sum(ts), mb * max(ts))


@pytest.mark.parametrize("pp,M,ctx,batch", [(4, 2, 40_000, 64), (4, 8, 200_000, 32), (8, 3, 5_000, 7)])
def test_hand_computed_step_time_at_three_points(pp, M, ctx, batch):
    c = cost(LLAMA3_8B, pp, M).decode_sum(ctx, batch)
    assert c.time == pytest.approx(hand_decode(LLAMA3_8B, pp, M, ctx, batch), rel=1e-9)
    assert isinstance(c, LeverStepCost) and c.comm_time < 1e-18


def test_hand_computed_with_link_cost():
    """One micro-batch trip with a real hop: pp=3, M=2 (below pp): time = sum of stage times + 2 hops per micro-batch trip."""
    m, pp, M, batch = LLAMA3_8B, 3, 2, 16
    with_link = cost(m, pp, M, link="test-slow").decode_sum(1000, batch)
    free = cost(m, pp, M).decode_sum(1000, batch)
    hop = (batch / 2 * m.d_model * 2.0) / (10 * GB) + 20e-6
    assert with_link.time - free.time == pytest.approx(2 * hop, rel=1e-9)     # M < pp: the trip L has pp - 1 = 2 hops
    assert with_link.comm_time > 0


def test_balanced_large_m_approaches_the_ideal_pipeline_bound():
    """Balanced stages (vocab 1), no link cost, compute-bound prefill, M = 64: the step takes the ideal pipeline's
    flops / (pp F) to within 1%, where the whole-batch M = 1 step takes flops / F."""
    m = replace(LLAMA3_8B, vocab=1)
    pp, tokens = 8, 65_536
    one = cost(m, pp, 1).prefill([tokens])     # M = 1 is the default (legacy) path
    big = cost(m, pp, 64).prefill([tokens])
    ideal = big.flops / (pp * F)
    assert big.time == pytest.approx(ideal, rel=0.01)
    # M = 1 (the default) is the GPipe path of ``Parallel.microbatches`` (default pp micro-batches): pp + pp - 1 slots against pp
    assert one.time == pytest.approx((2 * pp - 1) / pp * big.time, rel=0.01)


def test_fill_and_drain_small_batches_gain_less():
    """Gain of ``pp_microbatches`` = pp over the default GPipe path: (2 pp - 1) / pp for a large compute-bound step, less for a
    small memory-bound one (4 sequences: weights are re-read per micro-batch and the trip through the stages sets the step), and
    fewer micro-batches than stages (M = 2) gain less than M = pp on the large step."""
    m, pp = replace(LLAMA3_8B, vocab=1), 8
    gain = lambda step, M=pp: step(cost(m, pp, 1)).time / step(cost(m, pp, M)).time
    big = gain(lambda c: c.prefill([65_536]))
    small = gain(lambda c: c.decode_sum(2_000, 4))
    assert big == pytest.approx((2 * pp - 1) / pp, rel=0.01)
    assert 1.0 < small < big
    assert gain(lambda c: c.prefill([65_536]), M=2) < big


def test_stage_imbalance_from_the_lm_head():
    """With the real vocabulary the last stage is the slow one; a balanced model has no such gap."""
    pp = 4
    skew = cost(LLAMA3_8B, pp, 4).decode_sum(1000, 16).time
    flat = cost(replace(LLAMA3_8B, vocab=1), pp, 4).decode_sum(1000, 16).time
    assert skew > 1.05 * flat


def test_energy_and_stage_busy_accounting():
    m = replace(LLAMA3_8B, vocab=1)
    pp, M = 4, 8
    c = cost(m, pp, M).prefill([20_000])
    one = cost(m, pp, 1).prefill([20_000])
    assert c.compute_j == pytest.approx(one.compute_j, rel=1e-6)         # the same FLOPs are done, whatever the schedule
    assert c.stage_busy_s <= pp * c.time * (1 + 1e-9)                    # no stage is busy longer than the step
    assert c.stage_busy_s > 0.9 * pp * c.time                            # compute-bound, large M: nearly all stages busy
    small = cost(m, pp, 2).decode_sum(1000, 4)
    assert small.stage_busy_s < 0.8 * pp * small.time                    # few micro-batches: stages idle part of the step


def test_default_and_one_are_the_legacy_path():
    a = cost(LLAMA3_8B, 4, 1).decode_sum(1000, 16)
    b = CostModel(LLAMA3_8B, DEV, n_devices=4, parallel=Parallel(tp=1, pp=4, link="test-free"), step_overhead=0.0,
                  enforce_tdp=False).decode_sum(1000, 16)
    assert a == b and a.stage_busy_s == 0.0


def test_pp1_ignores_the_option():
    assert cost(LLAMA3_8B, 1, 8).decode_sum(100, 4) == CostModel(LLAMA3_8B, DEV, n_devices=1, parallel=Parallel(pp_microbatches=1,
        link="test-free"), step_overhead=0.0, enforce_tdp=False).decode_sum(100, 4)


def test_invalid_option_is_refused():
    with pytest.raises(ValueError):
        Parallel(pp=2, pp_microbatches=0).check(LLAMA3_8B, 2)


def test_memory_is_never_over_committed():
    """The option changes no memory term: the KV capacity of an instance equals the GPipe path's, and a run never holds more
    KV than the capacity."""
    w = AGENT_WORKLOADS["agent-measured"]
    base = dict(model=LLAMA3_8B, device=DEVICE_PRESETS["h100"], devices_per_instance=4, mode="colocated", n_colocated=2,
                kv_policy="paged", ttft_slo=w.ttft_slo, tpot_slo=w.tpot_slo, prefix_caching=True)
    cfg1 = SimConfig(parallel=Parallel(tp=1, pp=4), **base)
    cfgM = SimConfig(parallel=Parallel(tp=1, pp=4, pp_microbatches=4), **base)
    r1 = simulate(cfg1, w.generate(0.1, 6, seed=1))
    rM = simulate(cfgM, w.generate(0.1, 6, seed=1))
    assert [i.kv_cap for i in r1.instances] == [i.kv_cap for i in rM.instances]
    assert all(i.kv_used >= 0 and i.kv_used <= i.kv_cap for i in rM.instances)
    assert all(r.finish is not None for r in rM.requests)
    assert all(i.stage_busy > 0 for i in rM.instances if i.steps)


def test_a_run_gets_faster_and_reports_stage_utilisation():
    from disagg_sim.metrics import parallel_report, summarise
    w = AGENT_WORKLOADS["agent-measured"]
    def run(M):
        cfg = SimConfig(model=LLAMA3_70B, device=DEVICE_PRESETS["h100"], devices_per_instance=8, mode="colocated", n_colocated=2,
                        kv_policy="paged", ttft_slo=w.ttft_slo, tpot_slo=w.tpot_slo, parallel=Parallel(tp=4, pp=2, pp_microbatches=M))
        return simulate(cfg, w.generate(0.1, 6, seed=1))
    r1, r4 = run(1), run(4)
    assert sum(i.busy for i in r4.instances) < sum(i.busy for i in r1.instances)
    rep = parallel_report(r4)["colocated"]
    assert 0 < rep["stage_busy_frac"] <= 1 and rep["pp_microbatches"] == 4
    assert "stage_busy_frac" not in parallel_report(r1)["colocated"]
    assert summarise(r4)
