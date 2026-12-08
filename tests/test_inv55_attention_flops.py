"""INV-55: the attention-arithmetic options default to off and change only the attention term of a step."""
from dataclasses import replace

from disagg_sim.hardware import B200, CostModel, LLAMA3_70B


def _cost(m):
    return CostModel(model=m, device=B200, n_devices=1) if "n_devices" in CostModel.__dataclass_fields__ else CostModel(m, B200)


def test_default_is_the_integer_product_of_before():
    m = LLAMA3_70B
    assert m.attn_flops_scale == 1.0 and m.attn_prefill_scale == 1.0
    assert type(m.attn_nd) is int and m.attn_nd == m.n_layers * m.d_model
    assert type(m.attn_nd_prefill) is int


def test_scale_multiplies_only_the_attention_term():
    m1, m2 = LLAMA3_70B, replace(LLAMA3_70B, attn_flops_scale=2.0, attn_prefill_scale=0.5)
    assert m2.attn_nd == 2 * m1.attn_nd and m2.attn_nd_prefill == 0.5 * m1.attn_nd_prefill
    c1, c2 = _cost(m1), _cost(m2)
    d1, d2 = c1.decode_sum(40000, 8), c2.decode_sum(40000, 8)
    p1, p2 = c1.prefill([4000]), c2.prefill([4000])
    assert d2.flops - d1.flops == 4 * m1.attn_nd * (40000 + 8)
    assert p2.flops - p1.flops == -(0.5 * 2 * m1.attn_nd_prefill * 4000 * 4001)
    assert d1.bytes == d2.bytes and p1.bytes == p2.bytes
