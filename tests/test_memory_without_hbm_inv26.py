"""Brief INV-26 (2026-12-05): the GB10 device preset, the opt-in no-HBM placements and ``tp_force``; every earlier job is unchanged."""
import json
import sys
from pathlib import Path

import pytest

EX = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EX))
import memory_hierarchy as mh  # noqa: E402
from agentic import job_id, load_cache  # noqa: E402
from disagg_sim.hardware import ACCELERATORS, DEVICE_PRESETS, GB10  # noqa: E402


def test_gb10_preset_is_nvidias_public_figures():
    assert DEVICE_PRESETS["gb10"] is GB10 and "gb10" not in ACCELERATORS          # Python only: the JavaScript table is unchanged
    assert GB10.mem_capacity == 128e9 and GB10.mem_bw == pytest.approx(0.273e12)                 # 128 GB LPDDR5x, 273 GB/s (NVIDIA DGX Spark page)
    assert GB10.tdp_w == 140.0                                                    # GB10 TDP
    assert GB10.format_speedup("fp8") == 2.0 and GB10.format_speedup("fp4") == 4.0


def test_no_hbm_placements_follow_the_catalogue_units():
    lp4, ddr = mh.nohbm_dram("lp4"), mh.nohbm_dram("ddr5-8")
    assert lp4["gb"] == 128 and lp4["bw"] == pytest.approx(0.6144e12) and lp4["units"] == 32       # 32 x16 LPDDR5X-9600 units
    assert mh.nohbm_dram("lp2")["bw"] == pytest.approx(0.3072e12) and mh.nohbm_dram("lp8")["bw"] == pytest.approx(1.2288e12)
    assert ddr["gb"] == 512 and ddr["bw"] == pytest.approx(0.4096e12)                              # 8 x 64-bit DDR5-6400
    assert mh.make_device("lp4-sram", 1.0).sram_bytes == 2 ** 30 and mh.make_device("lp4", 1.0).sram_bytes == 0
    assert mh.extra_phy_mm2("lp2") == 0.0 and mh.extra_phy_mm2("lp8") == pytest.approx(64 * 1.4 - 52.0)
    for p in ("lp2", "lp4", "lp8", "ddr5-8", "lp4-sram"):
        assert mh.relative_cost(p, 1.0 if p == "lp4-sram" else 0.0) > 0 and mh.choose_chips(mh.MODELS["llama3-70b"], p, 0.0) is not None


def test_earlier_placements_are_unchanged():
    assert mh.relative_cost("hbm-4", 0.0) == pytest.approx(16.5)                    # 3.5 die + 12 DRAM + 1 package
    assert mh.extra_phy_mm2("hbm-4") == 0.0 and mh.no_sram("hbm-1") and not mh.no_sram("sram-only")
    assert mh.dram_of("hbm-4")["bw"] == 4.8e12 and mh.dram_of("sram+lpddr-kv")["gb"] == 64


def test_earlier_run_is_bit_identical_to_the_cached_record():
    job = dict(model="llama3-70b", stack=mh.STACK, placement="hbm-4", sram_gib=0.0, kv="native", preset="agent-measured", rate=0.1, n=12, stage=1)
    cache = load_cache(EX / "speed_vs_capacity_cache.jsonl")
    if job_id(job) not in cache:
        pytest.skip("the cached light run is not in this checkout")
    new, old = mh.measure(job), cache[job_id(job)]
    for k in ("latency_mean", "dev_s_all", "dyn_j_ok", "busy_frac", "tok_s_user_p50", "slo_attainment"):
        assert new[k] == old[k], k


def test_tp_force_is_opt_in_and_adds_chips():
    base = dict(model="llama3-8b", stack=mh.STACK, placement="lp2", sram_gib=0.0, kv="native", preset="agent-measured", rate=0.1, n=2, stage=1)
    _, a = mh.build_cfg(base)
    _, b = mh.build_cfg(dict(base, tp_force=4))
    assert a["chips_per_instance"] == 1 and b["chips_per_instance"] == 4
    r = mh.measure(dict(base, tp_force=4))
    assert "error" not in r and r["devices"] == 8                                   # two instances of four chips
