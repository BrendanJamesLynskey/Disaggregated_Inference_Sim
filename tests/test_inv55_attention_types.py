"""INV-55: the KV multiples of the attention types follow their published shapes, the window multiple is a capped mean, and the default job is unchanged."""
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "examples"))
sys.path.insert(0, str(HERE / "src"))
import inv55_attention_types as s  # noqa: E402
from disagg_sim.hardware import LLAMA3_70B  # noqa: E402


def test_mla_scale_is_the_published_latent_size():
    m = replace(LLAMA3_70B, kv_scale=s.MLA_SCALE)
    assert m.kv_bytes_per_token == 80 * (512 + 64) * m.kv_bytes
    assert LLAMA3_70B.kv_scale == 1.0 and LLAMA3_70B.kv_bytes_per_token == 2 * 80 * 8 * 128 * 2.0     # default untouched


def test_window_multiple_is_a_capped_mean():
    for cell in s.CELLS.values():
        a, b = s.window_multiple(cell, 8192), s.window_multiple(cell, 32768)
        assert 0 < a < b <= 1.0
        assert s.window_multiple(cell, 10**9) == 1.0


def test_hybrid_multiple_is_the_attention_fraction_plus_a_small_state():
    for cell in s.CELLS.values():
        for n in (4, 8):
            m = s.hybrid_multiple(cell, n)
            assert 1 / n < m < 1 / n * 1.2


def test_reference_design_is_the_inv51_and_inv52_job():
    assert s.dname("cap", "gqa", "coding") == "cap-fp8-mid" and s.dname("spd", "gqa", "coding") == "spd-fp8-mid"
    assert s.scale_of("coding", "gqa") is None


def test_stage_plan_has_no_duplicates():
    for st in range(1, 11):
        t = s.stage_tasks(st)
        assert len({s.cm.task_key(*x) for x in t}) == len(t)


def test_arithmetic_runs_are_named_and_scaled_apart_from_the_bytes_only_runs():
    assert s.dname("cap", "mla", "coding") == "cap-mla-ar" and s.dname("cap", "mla_b", "coding") == "cap-mla"
    assert s.dname("spd", "sw8k", "coding") == "spd-sw8k-coding-ar" and s.dname("spd", "sw8k_b", "coding") == "spd-sw8k-coding"
    a, b = s.sv.DESIGNS["70b"]["cap-mla-ar"], s.sv.DESIGNS["70b"]["cap-mla"]
    assert a["kv_scale"] == b["kv_scale"] and "attn_flops_scale" not in b
    assert a["attn_flops_scale"] == 4.25 and a["attn_prefill_scale"] == 1.25
    w = s.sv.DESIGNS["70b"]["cap-sw8k-coding-ar"]
    assert w["attn_flops_scale"] == w["kv_scale"] == w["attn_prefill_scale"]
