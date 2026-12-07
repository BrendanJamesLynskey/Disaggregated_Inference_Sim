"""Brief INV-48 (2026-12-07): the opt-in hybrid placements (SRAM weights, KV only in the attached DRAM tier, chips by SRAM capacity); every earlier job is unchanged."""
import sys
from pathlib import Path

import pytest

EX = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EX))
import memory_hierarchy as mh  # noqa: E402


def test_hybrid_chip_is_the_speed_first_chip_with_a_sized_kv_tier():
    h, s = mh.make_device("hyb-hbm1", 1.0), mh.make_device("sram+hbm-kv", 1.0)
    for k in ("sram_bytes", "sram_bw", "mem_bw", "mem_capacity", "idle_w", "tdp_w", "sram_holds_kv"):
        assert getattr(h, k) == getattr(s, k), k
    assert not h.sram_holds_kv                                                  # the KV lives only in the DRAM tier
    assert mh.make_device("hyb-hbm2", 1.0).mem_bw == pytest.approx(2.4e12) and mh.make_device("hyb-hbm4", 1.0).mem_bw == pytest.approx(4.8e12)
    assert mh.make_device("hyb-lpddr", 1.0).mem_bw == pytest.approx(0.6e12)
    assert mh.usd_per_hour("hyb-hbm1", 1.0) == pytest.approx(mh.usd_per_hour("sram+hbm-kv", 1.0))
    assert mh.usd_per_hour("hyb-hbm1", 1.0) < mh.usd_per_hour("hyb-hbm2", 1.0) < mh.usd_per_hour("hyb-hbm4", 1.0)


def test_chip_count_follows_sram_capacity_not_the_heaviest_stage():
    m70, m8 = mh.MODELS["llama3-70b"], mh.MODELS["llama3-8b"]
    assert mh.choose_chips(m70, "sram+hbm-kv", 1.0) == (7, 40)                  # INV-08's rule: 280 chips
    tp, pp = mh.choose_chips_hybrid(m70, "hyb-hbm1", 1.0)
    assert tp * pp == 160 and m70.n_layers % pp == 0
    budget = mh.make_device("hyb-hbm1", 1.0).sram_bytes * 0.9 * mh.WEIGHT_SHARE_OTHER
    assert (m70.n_layers // pp) * m70.params_per_layer * m70.weight_bytes / tp <= budget              # the heaviest layer stage fits
    assert (m70.n_layers * m70.params_per_layer + m70.vocab * m70.d_model) * m70.weight_bytes <= budget * tp * pp   # layers and LM head fit the SRAM
    a, b = mh.choose_chips_hybrid(m8, "hyb-hbm1", 1.0)
    assert a * b <= mh.choose_chips(m8, "sram+hbm-kv", 1.0)[0] * mh.choose_chips(m8, "sram+hbm-kv", 1.0)[1]


def test_earlier_placements_are_unchanged():
    assert mh.relative_cost("hbm-4", 0.0) == pytest.approx(16.5)
    assert mh.make_device("sram+hbm-kv", 1.0).sram_holds_kv is False and mh.make_device("sram-cache+hbm", 1.0).sram_holds_kv is True
    assert mh.PLACEMENTS == ["sram-only", "sram+hbm-kv", "sram+lpddr-kv", "sram-cache+hbm", "sram-cache+lpddr", "hbm-1", "hbm-4"]


def test_hybrid_runs_and_reports_time_to_first_token_only_on_request():
    base = dict(model="llama3-8b", stack=mh.STACK, placement="hyb-hbm1", sram_gib=1.0, kv="native", pp_mb=4, preset="agent-measured", rate=0.1, n=3, stage=1)
    r = mh.measure(base)
    assert "error" not in r and r["chips_per_instance"] == r["tp"] * r["pp"] and "ttft_p50" not in r
    r2 = mh.measure(dict(base, ttft=1))
    assert 0 < r2["ttft_p50"] <= r2["ttft_p95"] and r2["latency_mean"] == r["latency_mean"]       # the key adds fields, changes no number
