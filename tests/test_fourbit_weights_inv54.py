"""Brief INV-54 (2026-12-08): 4-bit block-scaled weights with the 8-bit KV cache. The opt-in job keys `weights_fp4`, `fp4_x` and `weight_read_scale` of `examples/memory_hierarchy.py`
and `ModelSpec.weight_read_scale` change nothing when absent; the built simulation of a 4-bit job reads 0.53125 bytes a weight and 1.0 byte a KV value."""

import sys
from dataclasses import replace
from pathlib import Path

EX = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EX))
import memory_hierarchy as mh  # noqa: E402
from disagg_sim.hardware import LLAMA3_70B, QUANT_FORMATS, CostModel  # noqa: E402
from disagg_sim.sim import Simulation  # noqa: E402

POINT = {"t": 0.0, "wait_ms": 47.307, "share": 0.02}
BASE = dict(model="llama3-70b", stack=mh.STACK, placement="hbm-4", sram_gib=0.0, kv="native", point=POINT, preset="agent", rate=0.1, n=12, stage=1)
FP8 = dict(BASE, tp_force=3, weights_fp8=True, weight_fmt="fp8")
FP4 = dict(BASE, tp_force=1, weights_fp4=True, weight_fmt="fp4")


def built(job):
    cfg, info = mh.build_cfg(job)
    sim = Simulation(cfg, [])
    return sim, info


def test_fp4_is_the_block_scaled_format_of_four_and_a_quarter_bits():
    assert QUANT_FORMATS["fp4"] == 0.5 + 1 / 32 == 0.53125
    assert QUANT_FORMATS["fp4"] * 8 == 4.25


def test_built_four_bit_job_has_four_bit_weights_and_an_eight_bit_kv_cache():
    sim, info = built(FP4)
    m = sim.cfg.model
    assert (m.weight_bytes, m.kv_bytes) == (0.53125, 1.0)
    assert (sim.cfg.weight_format, sim.cfg.kv_format, sim.cfg.compute_format) == ("fp4", "fp8", "fp4")
    assert info["chips_per_instance"] == 1
    assert sim.cost_for("colocated").compute_speedup == 4.0          # FP4 matmul at twice the FP8 rate


def test_built_eight_bit_job_is_unchanged():
    sim, info = built(FP8)
    m = sim.cfg.model
    assert (m.weight_bytes, m.kv_bytes, m.weight_read_scale) == (1.0, 1.0, 1.0)
    assert sim.cost_for("colocated").compute_speedup == 2.0
    assert info["chips_per_instance"] == 3


def test_fp4_rate_key_and_default():
    assert built(dict(FP4, fp4_x=2.0))[0].cost_for("colocated").compute_speedup == 2.0
    # the key changes only the FP4 entry: the generic chip keeps FP8 and INT8 as before
    cfg, _ = mh.build_cfg(FP4)
    assert dict(cfg.device.native_formats)["fp8"] == 2.0


def test_weight_read_scale_default_is_bit_identical_and_scales_reads_only():
    m = LLAMA3_70B
    for tokens in (1, 8, 4096):
        assert replace(m, weight_read_scale=1.0).weight_bytes_read(tokens) == m.weight_bytes_read(tokens)
    s = replace(m, weight_read_scale=1.5)
    assert s.weight_bytes_read(64) == m.weight_bytes_read(64) * 1.5
    assert s.weight_bytes_total == m.weight_bytes_total          # residency (chip count, KV room) is not derated
    c1, c2 = CostModel(m, mh.make_device("hbm-4", 0.0), 3), CostModel(s, mh.make_device("hbm-4", 0.0), 3)
    assert c2.kv_capacity_tokens == c1.kv_capacity_tokens


def test_derated_job_carries_the_scale_into_the_simulation():
    scale = (1.0 / 1.4) / QUANT_FORMATS["fp4"]
    sim, _ = built(dict(FP4, fp4_x=2.0, weight_read_scale=scale))
    assert sim.cfg.model.weight_read_scale == scale and sim.cfg.model.weight_bytes == 0.53125
    assert abs(sim.cfg.model.weight_bytes * sim.cfg.model.weight_read_scale - 1 / 1.4) < 1e-12


def test_absent_keys_leave_earlier_jobs_alone():
    a, _ = mh.build_cfg(FP8)
    b, _ = mh.build_cfg(dict(FP8, weight_read_scale=None, fp4_x=2.0))       # fp4_x is read only for an fp4 job
    assert a == b
