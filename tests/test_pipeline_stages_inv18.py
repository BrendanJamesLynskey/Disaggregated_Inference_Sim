"""Brief INV-18: ``Parallel.pipeline`` "stages" (each pipeline stage its own server). See ``sim.StagedInstance`` and
``CostModel._parallel_stages``."""

from dataclasses import replace

import pytest

from disagg_sim.hardware import LINKS, LLAMA3_8B, Accelerator, CostModel, Link, Parallel, StagedStepCost
from disagg_sim.sim import SimConfig, Simulation, pipeline_flow, simulate
from disagg_sim.workload import Request

GB = 1e9
DEV = Accelerator("t", peak_flops=1e15, mem_bw=2e12, mem_capacity=1e12, flops_eff=1.0, bw_eff=1.0, tdp_w=1e9, idle_w=10.0)


@pytest.fixture(autouse=True)
def links(monkeypatch):
    monkeypatch.setitem(LINKS, "test-free", Link("free", bandwidth=1e30, latency=0.0, pj_per_bit=0.0))
    monkeypatch.setitem(LINKS, "test-slow", Link("slow", bandwidth=10 * GB, latency=20e-6, pj_per_bit=5.0))


def cfg_for(pp, device=DEV, link="test-slow", n=1, kv_policy="paged", **par):
    return SimConfig(model=LLAMA3_8B, device=device, devices_per_instance=pp, mode="colocated", n_colocated=n,
                     batch_policy="chunked", max_num_batched_tokens=2048, kv_policy=kv_policy, ttft_slo=2.0, tpot_slo=0.03,
                     parallel=Parallel(tp=1, pp=pp, link=link, pipeline="stages", **par))


# ── the flow-shop recurrence, by hand ──
def test_two_stage_hand_computed_flow():
    """Stage times 2 and 3 s; the link is held 0.5 s and then adds 1.5 s of latency. Three micro-batches enter at 0, 2 and 4.
    A: stage 1 0-2, link 2-2.5, arrives 4.0, stage 2 4-7.  B: stage 1 2-4, link 4-4.5 (free again at 2.5), arrives 6.0,
    stage 2 waits for A: 7-10.  C: stage 1 4-6, link 6-6.5, arrives 8.0, stage 2 waits for B: 10-13."""
    sfree, lfree = [0.0, 0.0], [0.0]
    assert pipeline_flow(sfree, lfree, 0.0, (2.0, 3.0), 0.5, 1.5) == 7.0
    assert sfree == [2.0, 7.0] and lfree == [2.5]
    assert pipeline_flow(sfree, lfree, 2.0, (2.0, 3.0), 0.5, 1.5) == 10.0
    assert pipeline_flow(sfree, lfree, 4.0, (2.0, 3.0), 0.5, 1.5) == 13.0
    assert sfree == [6.0, 13.0]


def test_link_is_a_server_too():
    """A link held longer than a stage's work paces the pipeline: stage times 1 and 1, link held 4 s: exits 1+4+1=6, 10, 14."""
    sfree, lfree = [0.0, 0.0], [0.0]
    outs = [pipeline_flow(sfree, lfree, 0.0, (1.0, 1.0), 4.0, 0.0) for _ in range(3)]
    assert outs == [6.0, 10.0, 14.0]


# ── the cost of one micro-batch ──
def test_stage_times_sum_to_the_overlap_models_trip():
    """For one micro-batch the per-stage cost is INV-10's (``_parallel_overlap`` with one micro-batch): same trip time, same energy."""
    m, pp, batch, ctx = LLAMA3_8B, 4, 1, 3000
    staged = CostModel(m, DEV, pp, parallel=Parallel(tp=1, pp=pp, link="test-slow", pipeline="stages"), enforce_tdp=False)
    overlap = CostModel(m, DEV, pp, parallel=Parallel(tp=1, pp=pp, link="test-slow", pp_microbatches=2), enforce_tdp=False)
    a, b = staged.decode_sum(ctx, batch), overlap.decode_sum(ctx, batch)
    assert isinstance(a, StagedStepCost) and len(a.stage_t) == pp
    assert a.time == pytest.approx(b.time, rel=1e-12)
    assert a.energy == pytest.approx(b.energy, rel=1e-12)
    assert a.stage_t[0] != a.stage_t[1] or a.stage_t[1] != a.stage_t[-1]          # the first and last stages differ (embedding, LM head)


def test_trip_is_stages_plus_hops_plus_overhead():
    c = CostModel(LLAMA3_8B, DEV, 4, parallel=Parallel(tp=1, pp=4, link="test-slow", pipeline="stages"), step_overhead=1e-3,
                  enforce_tdp=False).decode_sum(500, 8)
    assert c.time == pytest.approx(sum(c.stage_t) + 3 * (c.hop_ser + c.hop_lat) + 1e-3, rel=1e-12)
    assert c.hop_ser == pytest.approx(8 * LLAMA3_8B.d_model * 2.0 / (10 * GB))
    assert c.hop_lat == 20e-6


# ── the instance ──
def one_request_times(pp, prompt, out):
    cfg = cfg_for(pp)
    r = Request(rid=0, arrival=0.0, prompt_len=prompt, output_len=out)
    sim = Simulation(cfg, [r])
    cm = sim.colocated[0].cost
    sim.run()
    return r, cm


def test_hand_computed_two_stage_single_request():
    """Alone, a request sees the empty pipeline: the first token after the prefill trip, each later one a decode trip later."""
    prompt, out = 100, 6
    r, cm = one_request_times(2, prompt, out)
    t = cm.step_mixed(0, 0, [(0, prompt, True)]).time
    assert r.first_token == pytest.approx(t, rel=1e-12)
    for k in range(1, out):
        t += cm.step_mixed(prompt + k, 1, []).time          # the cached context is the prompt and the tokens so far
    assert r.finish == pytest.approx(t, rel=1e-12)
    assert len(r.itls) == out - 1


def test_dependency_a_rows_tokens_are_at_least_one_trip_apart():
    """Many rows, one micro-batch each: no row's next token starts before its previous one left the last stage, so every
    inter-token gap is at least the empty pipeline's trip (the instance also asserts this at each launch)."""
    cfg = cfg_for(4, pipeline_mb_rows=1)
    reqs = [Request(rid=i, arrival=0.0, prompt_len=64, output_len=40) for i in range(12)]
    sim = Simulation(cfg, reqs)
    cm = sim.colocated[0].cost
    res = sim.run()
    floor = cm.step_mixed(64, 1, []).time
    assert all(r.finish is not None for r in reqs)
    gaps = [g for r in reqs for g in r.itls[1:]]
    assert min(gaps) >= floor * 0.999
    assert res.instances[0].inflight == set()


def run_n(n, out=240, **par):
    cfg = cfg_for(4, pipeline_mb_rows=1, **par)
    reqs = [Request(rid=i, arrival=0.0, prompt_len=64, output_len=out) for i in range(n)]
    sim = Simulation(cfg, reqs)
    cm = sim.colocated[0].cost
    res = sim.run()
    import statistics
    thr = sum(1.0 / statistics.median(r.itls[len(r.itls) // 4:]) for r in reqs)
    return thr, cm, res


def test_throughput_rises_with_sessions_until_the_stage_bound_then_is_flat():
    """One row per micro-batch. Tokens/s per instance = sessions / trip while the pipeline has room, then 1 / (busiest stage's
    time): the bound. Rising to about trip / busiest-stage sessions, flat after (to within 5%: the context grows a little)."""
    thr = {n: run_n(n)[0] for n in (1, 2, 3, 4, 6, 8, 16)}
    cm = run_n(1)[1]
    c = cm.step_mixed(64 + 120, 1, [])
    bound = 1.0 / max(max(c.stage_t), c.hop_ser)
    n_star = c.time / max(max(c.stage_t), c.hop_ser)
    assert thr[1] == pytest.approx(1.0 / c.time, rel=0.05)
    assert thr[1] < thr[2] < thr[3]
    assert thr[2] == pytest.approx(2 * thr[1], rel=0.05)        # still below the bound: linear
    assert n_star < 4.5
    for n in (6, 8, 16):                                         # beyond the stage bound: flat, at the bound
        assert thr[n] == pytest.approx(bound, rel=0.06)
    assert thr[16] == pytest.approx(thr[6], rel=0.05)


def test_kv_capacity_binds_the_running_rows():
    """A device with room for about 5 sequences of 2,000 tokens: with 20 sessions the rows in the instance never exceed it
    (the rest wait in the queue), and the throughput of 20 sessions is that of the 5 that fit."""
    m, pp, need = LLAMA3_8B, 4, 2000
    par = Parallel(tp=1, pp=pp, link="test-slow", pipeline="stages")

    def cap(mem):
        return CostModel(m, replace(DEV, mem_capacity=mem), pp, parallel=par).kv_capacity_tokens
    lo, hi = 5.2e9, 1e12
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cap(mid) < 5.4 * need else (lo, mid)
    dev = replace(DEV, mem_capacity=hi)
    per_stage = CostModel(m, dev, pp, parallel=par).kv_capacity_per_stage()
    assert min(per_stage) == CostModel(m, dev, pp, parallel=par).kv_capacity_tokens
    assert len(per_stage) == pp and 5 * need <= min(per_stage) < 6 * need

    def run(n):
        cfg = cfg_for(pp, device=dev, pipeline_mb_rows=1, link="test-slow", kv_policy="oracle")   # whole sequence reserved
        reqs = [Request(rid=i, arrival=0.0, prompt_len=1000, output_len=1000) for i in range(n)]
        res = simulate(cfg, reqs)
        peak = max(row["colocated-0.running"] for row in res.samples)
        return peak, sum(r.output_len for r in reqs) / max(r.finish for r in reqs), res.instances[0].kv_used
    p5, t5, _ = run(5)
    p20, t20, used = run(20)
    assert p5 == 5 and p20 == 5                   # KV holds 5 sequences, however many sessions there are
    assert t20 == pytest.approx(t5, rel=0.12)     # (the 15 others wait: the throughput is the 5's, up to the tail of each wave)
    assert used == 0


def test_a_slower_stage_link_lowers_throughput():
    """The stage link's bandwidth binds when it is held longer than a stage works."""
    fast = run_n(16)[0]
    slow_link = Link("thin", bandwidth=0.002 * GB, latency=20e-6, pj_per_bit=5.0)
    import disagg_sim.hardware as hw
    hw.LINKS["test-thin"] = slow_link
    try:
        cfg = cfg_for(4, link="test-thin", pipeline_mb_rows=1)
        reqs = [Request(rid=i, arrival=0.0, prompt_len=64, output_len=120) for i in range(16)]
        sim = Simulation(cfg, reqs)
        c = sim.colocated[0].cost.step_mixed(100, 1, [])
        sim.run()
    finally:
        hw.LINKS.pop("test-thin")
    import statistics
    thr = sum(1.0 / statistics.median(r.itls[len(r.itls) // 4:]) for r in reqs)
    assert c.hop_ser > max(c.stage_t)
    assert thr < 0.6 * fast
    assert thr == pytest.approx(1.0 / c.hop_ser, rel=0.06)


def test_launch_rate_limit_binds():
    """``pipeline_launch_s`` is the least time between launches: with one row per micro-batch the rate is at most 1 / that."""
    thr = run_n(16, pipeline_launch_s=5e-3)[0]
    assert thr == pytest.approx(1.0 / 5e-3, rel=0.05)


def test_busy_is_the_bottleneck_stage_and_stage_busy_sums_the_stages():
    _, _, res = run_n(8)
    i = res.instances[0]
    assert i.busy == max(i.stage_busy_s) <= res.horizon * 1.0001
    assert i.stage_busy == pytest.approx(sum(i.stage_busy_s))
    assert i.stage_busy / (i.pp * res.horizon) <= i.busy / res.horizon + 1e-12


def test_errors_are_explicit():
    base = dict(model=LLAMA3_8B, device=DEV, devices_per_instance=4, mode="colocated", n_colocated=1, kv_policy="paged")
    par = Parallel(tp=1, pp=4, pipeline="stages", link="test-slow")
    with pytest.raises(ValueError, match="chunked"):
        simulate(SimConfig(**base, batch_policy="decode-priority", parallel=par), [Request(0, 0.0, 10, 3)])
    with pytest.raises(ValueError, match="colocated"):
        simulate(SimConfig(**{**base, "mode": "disagg"}, batch_policy="chunked", parallel=par), [Request(0, 0.0, 10, 3)])
    with pytest.raises(ValueError, match="pp >= 2"):
        Parallel(tp=1, pp=1, pipeline="stages").check(LLAMA3_8B, 1)
    with pytest.raises(ValueError, match="unknown pipeline"):
        Parallel(tp=1, pp=2, pipeline="x").check(LLAMA3_8B, 2)


def test_default_parallel_prints_as_before():
    assert repr(Parallel(tp=2, pp=4)) == "Parallel(tp=2, pp=4, ep=1, microbatches=None, expert_imbalance=1.0, link=None)"
