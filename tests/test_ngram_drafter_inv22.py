"""Brief INV-22 (2026-12-05): the prompt-lookup (n-gram) drafter, ``Speculative(drafter="lookup")``.

Off by default: with ``drafter="head"`` (the default) every earlier number is bit-identical (the golden digests of
tests/test_bit_identical_inv02.py include the ``speculative_mtp`` case, and the explicit-head case below must equal the default
one). The lookup drafter runs no draft model, searches the context on the CPU, and accepts by the repeated-n-gram share of the
context through ``q_j(s) = s ** theta_j``, one exponent per drafted position, fitted to one measured run (``LOOKUP_CALIBRATION``).
"""

import json
import math
from dataclasses import replace

import pytest

from disagg_sim.cli import build_parser, config_from_args
from disagg_sim.hardware import LLAMA3_8B
from disagg_sim.metrics import summarise
from disagg_sim.sim import SimConfig, Simulation, simulate
from disagg_sim.speculative import (LOOKUP_CALIBRATION, Speculative, draw_accepted_lookup, lookup_exponents, lookup_expected_tokens,
                                    lookup_rates, mulberry32, seed_state)
from disagg_sim.workload import LengthDist, poisson_workload

C8 = SimConfig(mode="colocated", model=LLAMA3_8B, devices_per_instance=1, n_colocated=1)


def wl(n=120, rate=0.5, prompt=512, output=512, seed=2):
    return poisson_workload(rate, n, LengthDist(prompt, 0.3), LengthDist(output, 0.0), seed=seed)


def run(sp, **kw):
    res = simulate(replace(C8, speculative=sp, **kw), wl())
    return res, summarise(res)


def test_the_default_drafter_is_the_head_and_explicit_head_is_identical():
    assert Speculative().drafter == "head"
    a = run(Speculative("mtp", 3, 0.7))[1]
    b = run(Speculative("mtp", 3, 0.7, 0, "head", 0.9, 5e-4))[1]        # the lookup fields are ignored by the head
    assert json.dumps(a, sort_keys=True, default=repr) == json.dumps(b, sort_keys=True, default=repr)
    assert "drafter" not in a["scheduler"]["speculative"]


def test_calibration_is_reproduced_at_the_measured_share():
    s0, q = LOOKUP_CALIBRATION["share"], LOOKUP_CALIBRATION["position_rates"]
    assert lookup_rates(s0, len(q)) == pytest.approx(q, rel=1e-12)
    assert lookup_expected_tokens(s0, len(q)) == pytest.approx(1 + sum(q))
    assert all(t > 0 for t in lookup_exponents())


def test_rates_end_points_monotone_in_share_and_nested_in_position():
    assert lookup_rates(0.0, 4) == (0.0,) * 4 and lookup_rates(1.0, 4) == (1.0,) * 4
    prev = (0.0,) * 4
    for s in (0.05, 0.1, 0.2, 0.37, 0.6, 0.9, 0.99):
        q = lookup_rates(s, 4)
        assert all(0.0 < a < 1.0 for a in q)
        assert all(a >= b for a, b in zip(q, q[1:]))                    # at least j accepted implies at least j - 1
        assert all(a > b for a, b in zip(q, prev))                      # more repeats, more accepted
        prev = q


def test_rates_for_other_gammas():
    q4 = lookup_rates(0.3, 4)
    assert lookup_rates(0.3, 2) == q4[:2]
    q6 = lookup_rates(0.3, 6)
    assert q6[:4] == q4 and q6[4] < q6[3] and q6[5] < q6[4]            # carried on at the last conditional ratio
    assert q6[4] == pytest.approx(q4[3] * q4[3] / q4[2])


def test_draw_matches_the_mean_accepted_length():
    q = lookup_rates(0.3658, 4)
    st, tot, n = seed_state(0, 7), 0, 20000
    for _ in range(n):
        st, k = draw_accepted_lookup(st, q)
        assert 0 <= k <= 4
        tot += k
    assert tot / n == pytest.approx(sum(q), abs=0.03)
    # one uniform per step (the head draws up to gamma): the state moves by exactly one mulberry32 step
    st1, _ = draw_accepted_lookup(seed_state(0, 7), q)
    assert st1 == mulberry32(seed_state(0, 7))[0]


def test_simulated_tokens_per_verify_match_the_closed_form_and_no_draft_model_is_priced():
    sp = Speculative("mtp", 4, 0.7, 0, "lookup", 0.37)
    sim = Simulation(replace(C8, speculative=sp), wl())
    assert sim.draft_model is None and sim.draft_resident == 0.0
    _, m = run(sp)
    s = m["scheduler"]["speculative"]
    assert s["drafter"] == "lookup" and s["ngram_share"] == 0.37
    assert s["closed_form"] == pytest.approx(lookup_expected_tokens(0.37, 4))
    assert abs(s["tokens_per_verify"] - s["closed_form"]) < 0.03 * s["closed_form"]
    assert s["draft_time_frac"] < 0.05                                  # only the CPU search, no draft passes


def test_share_zero_accepts_nothing_and_share_one_accepts_everything():
    s0 = run(Speculative("mtp", 4, 0.7, 0, "lookup", 0.0))[1]["scheduler"]["speculative"]
    s1 = run(Speculative("mtp", 4, 0.7, 0, "lookup", 1.0))[1]["scheduler"]["speculative"]
    assert s0["tokens_per_verify"] == 1.0
    assert s1["tokens_per_verify"] == pytest.approx(5.0, rel=0.02)      # capped only at the end of each output


def test_decode_gets_faster_with_the_share_and_the_cpu_cost_adds_time_but_no_energy():
    tpot = []
    for share in (0.0, 0.2, 0.5, 0.9):
        tpot.append(run(Speculative("mtp", 4, 0.7, 0, "lookup", share))[1]["latency_s"]["tpot"]["p50"])
    assert tpot == sorted(tpot, reverse=True) and tpot[0] > tpot[-1]
    sp = Speculative("mtp", 4, 0.7, 0, "lookup", 0.37, 0.0)
    free = run(sp)[1]
    slow = run(replace(sp, lookup_s_per_token=1e-6))[1]                 # 100 x the default: 0.5 ms per 512-token row per step
    assert slow["latency_s"]["tpot"]["p50"] > free["latency_s"]["tpot"]["p50"]
    assert slow["scheduler"]["speculative"]["draft_time_frac"] > free["scheduler"]["speculative"]["draft_time_frac"] == 0.0
    assert slow["scheduler"]["speculative"]["tokens_per_verify"] == free["scheduler"]["speculative"]["tokens_per_verify"]


def test_lookup_costs_less_than_the_head_at_equal_tokens_per_verify():
    """The same accepted length without the draft passes: lookup is cheaper in time and in energy per output token."""
    q = lookup_expected_tokens(0.37, 4)
    head_alpha = next(a / 1000 for a in range(1000) if (1 - (a / 1000) ** 5) / (1 - a / 1000) >= q)      # alpha with E[tokens] = q
    h = run(Speculative("mtp", 4, head_alpha))[1]
    lk = run(Speculative("mtp", 4, 0.7, 0, "lookup", 0.37))[1]
    assert abs(h["scheduler"]["speculative"]["tokens_per_verify"] - lk["scheduler"]["speculative"]["tokens_per_verify"]) < 0.2
    assert lk["latency_s"]["tpot"]["p50"] < h["latency_s"]["tpot"]["p50"]
    assert lk["energy"]["J_per_output_token"] < h["energy"]["J_per_output_token"]


@pytest.mark.parametrize("sp,match", [(Speculative(drafter="ngram"), "drafter"),
                                      (Speculative(drafter="lookup", ngram_share=1.5), "ngram_share"),
                                      (Speculative(drafter="lookup", ngram_share=-0.1), "ngram_share"),
                                      (Speculative(drafter="lookup", gamma=0), "gamma"),
                                      (Speculative(drafter="lookup", lookup_s_per_token=-1.0), "lookup_s_per_token")])
def test_bad_lookup_settings_raise(sp, match):
    with pytest.raises(ValueError, match=match):
        simulate(replace(C8, speculative=sp), wl(n=5))


def test_the_cli_flag():
    a = build_parser().parse_args(["--mode", "colocated", "--speculative", "mtp", "--gamma", "4", "--drafter", "lookup",
                                   "--ngram-share", "0.3"])
    sp = config_from_args(a).speculative
    assert (sp.drafter, sp.gamma, sp.ngram_share) == ("lookup", 4, 0.3)
    a = build_parser().parse_args(["--mode", "colocated", "--speculative", "mtp"])
    assert config_from_args(a).speculative == Speculative("mtp", 3, 0.7)


def test_the_linear_curve_is_the_lower_bracket_through_the_same_point():
    s0, q0 = LOOKUP_CALIBRATION["share"], LOOKUP_CALIBRATION["position_rates"]
    assert lookup_rates(s0, 4, "linear") == pytest.approx(q0, rel=1e-12)
    assert lookup_rates(0.0, 4, "linear") == (0.0,) * 4 and lookup_rates(1.0, 4, "linear") == (1.0,) * 4
    for s in (0.05, 0.1, 0.2, 0.3):
        lin, pw = lookup_rates(s, 4, "linear"), lookup_rates(s, 4)
        assert all(a < b for a, b in zip(lin, pw))                       # below the power curve under the calibrated share
        assert all(a >= b for a, b in zip(lin, lin[1:]))
        assert lookup_expected_tokens(s, 4, "linear") < lookup_expected_tokens(s, 4)
    for s in (0.5, 0.7):
        assert all(a <= b for a, b in zip(lookup_rates(s, 4, "linear"), (1.0,) * 4))
    assert lookup_rates(0.2, 4, "linear")[0] == pytest.approx(q0[0] * 0.2 / s0)
    with pytest.raises(ValueError, match="curve"):
        lookup_rates(0.2, 4, "cubic")
    sp = Speculative("mtp", 4, 0.7, 0, "lookup", 0.2, curve="linear")
    _, m = run(sp)
    assert m["scheduler"]["speculative"]["curve"] == "linear"
    assert m["scheduler"]["speculative"]["closed_form"] == pytest.approx(lookup_expected_tokens(0.2, 4, "linear"))
    with pytest.raises(ValueError, match="curve"):
        simulate(replace(C8, speculative=replace(sp, curve="cubic")), wl(n=5))
    cli = build_parser().parse_args(["--mode", "colocated", "--speculative", "mtp", "--drafter", "lookup", "--ngram-share", "0.2",
                                     "--ngram-curve", "linear"])
    assert config_from_args(cli).speculative.curve == "linear"
