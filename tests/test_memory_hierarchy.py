"""Brief INV-08: the two-tier memory with parallelism and the KV-in-DRAM option, and the memory-hierarchy script's rules."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
import memory_hierarchy as mh  # noqa: E402
from disagg_sim.hardware import LLAMA3_8B, LLAMA3_70B, MIXTRAL_8X7B, SRAM_ASIC, CostModel, Parallel  # noqa: E402

DEV = mh.make_device("sram+hbm-kv", 0.5)


def test_tiered_device_with_one_chip_parallel_equals_the_plain_step():
    plain = CostModel(LLAMA3_8B, SRAM_ASIC, 1)
    par = CostModel(LLAMA3_8B, SRAM_ASIC, 1, parallel=Parallel(tp=1, pp=1))
    a, b = plain.decode_sum(40_000, 16), par.decode_sum(40_000, 16)
    assert b.time == pytest.approx(a.time, rel=1e-12)
    assert b.energy == pytest.approx(a.energy, rel=1e-12)
    assert b.bytes == pytest.approx(a.bytes, rel=1e-12)


def test_pipeline_step_on_a_tiered_device_matches_a_hand_computation():
    tp, pp, batch, ctx = 2, 4, 8, 20_000
    dev = replace(SRAM_ASIC, sram_bytes=2 ** 30 * 0.25, mem_capacity=0.25 * 2 ** 30 + 23.5e9, sram_bw=10e12)
    m = LLAMA3_8B
    cm = CostModel(m, dev, tp * pp, parallel=Parallel(tp=tp, pp=pp, link="nvlink5"))
    got = cm.decode_sum(ctx, batch)
    wb, ob = m.weight_bytes_read(batch), (ctx + batch) * m.kv_bytes_per_token
    cap = dev.sram_bytes * tp * pp
    w_res = min(m.weight_bytes_total, cap)
    sw = wb * w_res / m.weight_bytes_total
    so = min(ob, cap - w_res)
    mb = min(pp, batch)
    sram = sw / pp + so / (mb * pp)
    dram = (wb - sw) / pp + (ob - so) / (mb * pp)
    flops = 2 * m.matmul_params * batch + 4 * m.n_layers * m.d_model * (ctx + batch)
    tc = flops / (mb * pp) / (dev.peak_flops * dev.flops_eff * tp)
    tm = max(sram / (dev.sram_bw * dev.bw_eff * tp), dram / (dev.mem_bw * dev.bw_eff * tp))
    t = max(tc, tm)
    link = cm.scale_up_link
    act = batch / mb * m.d_model * 2.0
    layers = m.n_layers // pp
    ct = 2 * layers * (2 * (tp - 1) / tp * act / link.bandwidth + 2 * (tp - 1) * link.latency)
    hop = act / link.bandwidth + link.latency
    slots = mb + pp - 1
    expect = slots * t + slots * (ct + hop) + cm.step_overhead
    assert got.time == pytest.approx(expect, rel=1e-9)


def test_kv_in_dram_leaves_the_sram_to_the_weights():
    on = CostModel(LLAMA3_8B, replace(SRAM_ASIC, sram_holds_kv=True), 32)
    off = CostModel(LLAMA3_8B, replace(SRAM_ASIC, sram_holds_kv=False), 32)
    wb, nb = 1e9, 3e9
    assert on._split(wb, nb)[0] > off._split(wb, nb)[0]
    w_frac = min(1.0, on.device.sram_bytes * 32 / on.resident_weight_bytes)
    assert off._split(wb, nb)[0] == pytest.approx(wb * w_frac)
    assert sum(off._split(wb, nb)) == pytest.approx(nb)


def test_kv_capacity_counts_only_the_dram_when_kv_is_not_in_sram():
    par = Parallel(tp=7, pp=8)
    m = LLAMA3_8B
    cm = CostModel(m, DEV, 56, parallel=par)
    cap = cm.kv_capacity_tokens
    w = max(mh.stage_weight_bytes(m, 8, s) for s in (0, 7))
    free = (DEV.mem_capacity - DEV.sram_bytes) * 0.9 * 7 - max(0.0, w - DEV.sram_bytes * 7)
    assert cap == int(free // (m.kv_bytes_per_token / 8))


def test_chosen_chips_fit_and_are_minimal():
    for model in (LLAMA3_8B, LLAMA3_70B, MIXTRAL_8X7B):
        for p, sz in (("sram-only", 1.0), ("sram+hbm-kv", 1.0), ("sram-cache+lpddr", 0.5), ("hbm-4", 0.0)):
            got = mh.choose_chips(model, p, sz)
            assert got is not None
            tp, pp = got
            dev = mh.make_device(p, sz)
            budget = {"sram-only": dev.sram_bytes * 0.9 * 0.65, "sram+hbm-kv": dev.sram_bytes * 0.9 * 0.9}.get(p, dev.mem_capacity * 0.9 * 0.65)
            assert max(mh.stage_weight_bytes(model, pp, s) for s in (0, pp - 1)) / tp <= budget
            smaller = [(t, q) for q in range(1, model.n_layers + 1) if model.n_layers % q == 0 for t in range(1, 9)
                       if t * q < tp * pp and max(mh.stage_weight_bytes(model, q, s) for s in (0, q - 1)) / t <= budget]
            assert not smaller


def test_price_rule_gives_an_h100_three_dollars_and_scales_with_sram():
    assert mh.USD_PER_RC_HOUR * mh.H100_RC == pytest.approx(3.0)
    small, big = mh.usd_per_hour("sram-only", 0.25), mh.usd_per_hour("sram-only", 1.0)
    assert big > small
    assert mh.usd_per_hour("sram-only", 1.0, sram_cost_scale=2.0) > big
    assert mh.usd_per_hour("h100") == 3.0 and mh.usd_per_hour("b200") == 5.0


def test_area_rule_numbers():
    # 1 GiB at 7 nm: 8.59e9 bits x 0.027 um2 / 0.5 = 464 mm2 of SRAM, plus the 350 mm2 logic allowance
    assert mh.area_mm2("sram-only", 1.0, 7) == pytest.approx(350 + 8 * 2 ** 30 * 0.027 / 0.5 * 1e-6, rel=1e-9)
    assert mh.area_mm2("hbm-1", 1.0, 7) == 350.0


def test_inv05_constants_match_the_node_table_when_it_is_present():
    mh.check_inv05()


def test_one_run_is_deterministic_and_scoring_is_exact():
    job = dict(model="llama3-8b", placement="sram+hbm-kv", sram_gib=0.5, kv="park-host", preset="agent-measured", rate=3.0, n=6)
    a, b = mh.measure(job), mh.measure(job)
    assert "error" not in a
    for k in ("latency_p50", "energy_p50", "dev_s_all", "tok_s_device", "busy_frac", "kv_peak_frac", "latency_mean"):
        assert a[k] == b[k]
    s = mh.score(a)
    assert s["usd_busy"] == pytest.approx(a["dev_s_all"] * s["price_per_hour"] / 3600 / a["n_ok"])
    assert mh.score(a, sram_cost_scale=2.0)["usd_busy"] > s["usd_busy"]
    assert mh.score(a, overlap=4.0)["usd_busy"] == pytest.approx(s["usd_busy"] / 4)
    if s["meets_slo"]:                                    # the capacity estimate, by hand
        scale = min(mh.SCALE_CAP, mh.U_MAX / a["busy_frac"], mh.KV_MAX / a["kv_peak_frac"] if a["kv_peak_frac"] else mh.SCALE_CAP)
        s_cap = a["concurrent_sessions"] * scale
        cap = a["devices"] * s["price_per_hour"] / 3600 / (s_cap / a["latency_mean"] * a["success_rate"])
        assert s["usd_capital"] == pytest.approx(cap)
        assert s["sessions_per_chip"] == pytest.approx(s_cap / a["devices"])
        assert mh.score(a, static_scale=0.0)["energy_j"] == pytest.approx(a["dyn_j_ok"] / a["n_ok"])
        assert mh.score(a, static_scale=2.0)["energy_j"] > s["energy_j"]
        assert mh.score(a, sram_cost_scale=2.0)["usd_capital"] > s["usd_capital"]


def test_capacity_estimate_is_capped_and_needs_the_latency_target():
    rec = dict(job=dict(placement="hbm-1", sram_gib=0.0, rate=3.0), n_ok=10, devices=4, dev_s_all=100.0, slo_attainment=0.5,
               success_rate=1.0, concurrent_sessions=30.0, busy_frac=0.001, kv_peak_frac=0.0, latency_mean=200.0, dyn_j_ok=1e5,
               idle_w_total=100.0, tok_s_device=10.0)
    assert mh.score(rec)["sessions_per_chip"] == 0.0                       # misses the target: no capacity claimed
    rec["slo_attainment"] = 0.95
    s = mh.score(rec)
    assert s["scale"] == mh.SCALE_CAP and s["limit"] == "cap"
    rec["kv_peak_frac"] = 0.6
    assert mh.score(rec)["limit"] == "KV" and mh.score(rec)["scale"] == pytest.approx(mh.KV_MAX / 0.6)
