"""The t4, l4 and a100-40g presets (brief INV-07, 2026-12-04): illustrative, from NVIDIA datasheets. These tests pin the
figures so a later edit cannot move them unnoticed. t4 and l4 are Python only (not in ACCELERATORS, which the JavaScript
port also has); a100-40g is the A100's 40 GB HBM2 variant."""

from disagg_sim.hardware import (A100_40G, A100_SXM, ACCELERATORS, DEVICE_PRESETS, GB, L4, LLAMA3_8B, T4, TB,
                                 CostModel)


def test_t4_figures():
    assert T4.name == "T4"
    assert (T4.peak_flops, T4.mem_bw, T4.mem_capacity, T4.tdp_w) == (65 * TB, 0.32 * TB, 16 * GB, 70.0)
    assert T4.format_speedup("int8") == 2.0 and T4.format_speedup("fp8") is None


def test_l4_figures():
    assert L4.name == "L4"
    assert (L4.peak_flops, L4.mem_bw, L4.mem_capacity, L4.tdp_w) == (121 * TB, 0.3 * TB, 24 * GB, 72.0)
    assert L4.format_speedup("fp8") == 2.0 and L4.format_speedup("int8") == 2.0


def test_a100_40g_figures():
    assert A100_40G.mem_bw == 1.555 * TB and A100_40G.mem_capacity == 40 * GB
    assert A100_40G.peak_flops == A100_SXM.peak_flops == 312 * TB and A100_40G.tdp_w == 400.0


def test_presets_are_selectable_and_python_only():
    assert DEVICE_PRESETS["t4"] is T4 and DEVICE_PRESETS["l4"] is L4 and DEVICE_PRESETS["a100-40g"] is A100_40G
    assert "t4" not in ACCELERATORS and "l4" not in ACCELERATORS      # the JavaScript parity set is unchanged


def test_llama3_8b_fits_l4_not_t4_and_decodes_slower_than_h100():
    assert CostModel(LLAMA3_8B, L4, 1).kv_capacity_tokens > 0
    try:
        CostModel(LLAMA3_8B, T4, 1).kv_capacity_tokens
        fits = True
    except ValueError:
        fits = False
    assert not fits                                                  # 16 GB x 0.9 < 16 GB of BF16 weights
    assert CostModel(LLAMA3_8B, L4, 1).decode([1024] * 8).time > CostModel(LLAMA3_8B, A100_40G, 1).decode([1024] * 8).time
