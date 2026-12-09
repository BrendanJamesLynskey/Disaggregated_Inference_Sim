"""Speculative decoding (brief 20A2): the closed forms, and the acceptance draws the simulator uses.

A draft model proposes ``gamma`` tokens; the target model checks all of them in one forward pass (``CostModel
.step_spec``) and keeps the longest accepted run plus one token of its own (the correction after a rejection, or a
bonus token when every draft is accepted). With an acceptance rate ``alpha`` per drafted token, independent across
positions (Leviathan, Kalman and Matias, arXiv:2211.17192, section 3.1), the tokens one verify pass yields are

    E[tokens] = (1 - alpha^(gamma + 1)) / (1 - alpha)                         (their equation 1)

and, if one draft step costs ``c`` target steps, the expected wall-time improvement is

    (1 - alpha^(gamma + 1)) / ((1 - alpha) (gamma c + 1))                     (their Theorem 3.8)

while the total arithmetic grows by (1 - alpha)(gamma c^ + gamma + 1) / (1 - alpha^(gamma + 1)) (Theorem 3.11): the
rejected positions are wasted work, which is why speculation pays when decode is memory-bound and costs when it is
compute-bound.

The simulator draws each row's accepted run from a per-request 32-bit generator (mulberry32, the one the JavaScript
port's workload uses), so Python and JavaScript draw the same numbers: a drafted token is accepted while u < alpha.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .hardware import ipow

MASK = 0xFFFFFFFF


@dataclass(frozen=True)
class Speculative:
    """``draft``: a MODELS key (a smaller model with the target's vocabulary) or ``"mtp"``, one extra layer of the
    target that shares its embedding and LM head (DeepSeek-V3's multi-token prediction module, arXiv:2412.19437;
    EAGLE's draft head is similar, arXiv:2401.15077). ``gamma`` drafted tokens per verify pass, acceptance rate
    ``alpha`` per drafted token (a parameter: it depends on the draft, the target and the text), ``seed`` for the
    acceptance draws.

    ``drafter`` (brief INV-22): ``"head"`` is the model above, bit-identical to every earlier run. ``"lookup"`` is a
    prompt-lookup (n-gram) drafter, see ``LOOKUP_CALIBRATION``: it runs no draft model (no draft compute, no draft
    weights, no draft KV), costs ``lookup_s_per_token`` seconds of CPU per context token per row per step, and accepts
    by ``ngram_share``, the repeated-n-gram share of the context (0 to 1), instead of ``alpha`` (ignored), along
    ``curve``: ``"power"`` (the main model) or ``"linear"`` (its bracket below the calibration share), see ``lookup_rates``.

    ``on_parallel`` (brief INV-53, opt-in; False is bit-identical to every earlier run): allow speculative decoding with
    pipeline parallelism and price the draft on the target's own parallel layout instead of as one unparallelised model
    on the instance's devices. The verify pass is the target's ``step_spec`` (k + 1 positions per row through every
    stage, one traversal of the ring per pass). A draft head (``"mtp"``, one layer) runs on one stage, its tp devices
    with that stage's all-reduces and no extra traversal; a separate draft model is spread over the same stages and
    each of its gamma passes is one traversal of the ring (every micro-batch, every stage hop). Draft weights count in
    the tier split as for every draft. Not part of the lever summary string (``repr=False``)."""

    draft: str = "mtp"
    gamma: int = 3
    alpha: float = 0.7
    seed: int = 0
    drafter: str = "head"
    ngram_share: float = 0.0
    lookup_s_per_token: float = 1.0e-8
    curve: str = "power"
    on_parallel: bool = field(default=False, repr=False)


def expected_tokens(alpha: float, gamma: int) -> float:
    """Tokens per verify pass: (1 - alpha^(gamma+1)) / (1 - alpha); gamma + 1 when alpha = 1."""
    if alpha >= 1.0:
        return float(gamma + 1)
    return (1.0 - ipow(alpha, gamma + 1)) / (1.0 - alpha)


def expected_speedup(alpha: float, gamma: int, c: float) -> float:
    """Leviathan et al. Theorem 3.8: wall-time improvement when a draft step costs c target steps."""
    return expected_tokens(alpha, gamma) / (gamma * c + 1.0)


def expected_operations(alpha: float, gamma: int, c_hat: float) -> float:
    """Leviathan et al. Theorem 3.11: the factor by which total arithmetic grows, when one draft token costs c_hat
    of a target token's operations: (1 - alpha)(gamma c_hat + gamma + 1) / (1 - alpha^(gamma+1))."""
    return (gamma * c_hat + gamma + 1.0) / expected_tokens(alpha, gamma)


def _imul(a: int, b: int) -> int:
    return (a * b) & MASK


def seed_state(seed: int, rid: int) -> int:
    """The generator state of request ``rid`` (both languages: below 2^53 before the modulo)."""
    return (seed + rid * 2654435761) % 4294967296


def mulberry32(a: int) -> tuple[int, float]:
    """One step of mulberry32: (new state, uniform in [0, 1)). Bit-for-bit the JavaScript function."""
    a = (a + 0x6D2B79F5) & MASK
    t = _imul(a ^ (a >> 15), 1 | a)
    t = ((t + _imul(t ^ (t >> 7), 61 | t)) & MASK) ^ t
    return a, ((t ^ (t >> 14)) & MASK) / 4294967296


def draw_accepted(state: int, alpha: float, gamma: int) -> tuple[int, int]:
    """(new state, drafted tokens accepted in one verify pass): draws until a rejection or gamma acceptances."""
    k = 0
    while k < gamma:
        state, u = mulberry32(state)
        if u >= alpha:
            break
        k += 1
    return state, k


# ── prompt-lookup (n-gram) drafter, brief INV-22 ──────────────────────────────────────────────────────────────────
# The mechanism (vLLM, public docs: "Speculating by matching n-grams in the prompt",
# https://docs.vllm.ai/en/latest/features/spec_decode.html; vllm/v1/spec_decode/ngram_proposer.py, a CPU proposer): the
# last n tokens of a request (n from prompt_lookup_max down to prompt_lookup_min) are searched for in the request's own
# earlier tokens (prompt and output so far); when they are found, the num_speculative_tokens tokens that followed the
# match are the draft. There is no draft model, so nothing runs on the GPU for it; the target model verifies the
# draft in one pass, as for any drafter. Prompt lookup is first described in Saxena, "Prompt Lookup Decoding" (2023,
# github.com/apoorvumang/prompt-lookup-decoding) and is the model-free drafter of LLMA (Yang et al., arXiv:2304.04487).
#
# The acceptance model. ``q_j`` is the probability that at least j drafted tokens of one step are accepted
# (the "per-position acceptance rate" of vLLM's SpecDecoding log line). A step draws one uniform u and accepts j
# tokens when u < q_j for the j-th position, so the positions are nested (a token is accepted only if the ones before
# it were) and the mean accepted length is 1 + sum of the q_j. Each position is a power of the share s of the context's
# 4-token windows that repeat an earlier window:
#
#     q_j(s) = s ** theta_j        (0 -> 0: text with no repeats gives no match; 1 -> 1: text copied end to end)
#
# with one exponent per position, fitted to ONE measured run: theta_j = ln(q_j measured) / ln(s measured).
# The family is chosen for its two end points and its monotonicity, not tested on any second share; the single
# measured share fixes the curve at one point only. It is concave: it gives much acceptance at a low share (q_1 = 0.62 at
# s = 0.1), which nothing measured supports. ``curve="linear"`` is the opposite bracket through the same point (below the calibration share it gives less acceptance than the power curve, above it more),
# q_j(s) = min(1, q_j(s0) * s / s0): proportional to the share, convex in effect. Real acceptance at other shares lies
# somewhere between the two, or outside them; one run cannot say.
#
# LOOKUP_CALIBRATION is regenerated by Inference_Architecture_Lab/scripts/inv22_ngram_drafter.py from the zip of the
# first L4 run (results/gpu_power/colab_l4_2026-12-04, spec_ngram server log and repeated-4-gram share of the prompts of
# that run) and a test there asserts these numbers equal its output.
LOOKUP_CALIBRATION = {
    "share": 0.3658,                                  # output-token-weighted repeated-4-gram share of the run's 95 prompts
    "position_rates": (0.8090, 0.6154, 0.5400, 0.5038),   # pooled per-position acceptance of the 2,650 verify steps
}


def lookup_exponents() -> tuple[float, ...]:
    """The exponents theta_j of ``q_j(s) = s ** theta_j`` fitted to the calibration run."""
    s0 = LOOKUP_CALIBRATION["share"]
    return tuple(math.log(q) / math.log(s0) for q in LOOKUP_CALIBRATION["position_rates"])


def lookup_rates(share: float, gamma: int, curve: str = "power") -> tuple[float, ...]:
    """q_1 .. q_gamma at repeated-n-gram share ``share``. Beyond the calibrated positions the conditional ratio
    q_n / q_(n-1) of the last calibrated position is carried on (a stated extrapolation)."""
    if curve not in ("power", "linear"):
        raise ValueError(f"unknown acceptance curve {curve!r} (one of power, linear)")
    th = lookup_exponents()
    if share <= 0.0:
        return (0.0,) * gamma
    if share >= 1.0:
        return (1.0,) * gamma
    if curve == "linear":
        s0, q0 = LOOKUP_CALIBRATION["share"], LOOKUP_CALIBRATION["position_rates"]
        q = [min(1.0, x * share / s0) for x in q0[:gamma]]
    else:
        q = [share ** t for t in th[:gamma]]
    while len(q) < gamma:
        q.append(q[-1] * (q[-1] / q[-2] if len(q) > 1 and q[-2] > 0 else 1.0))
    return tuple(q)


def lookup_expected_tokens(share: float, gamma: int, curve: str = "power") -> float:
    """Mean tokens per verify pass: 1 + sum of the position rates."""
    return 1.0 + sum(lookup_rates(share, gamma, curve))


def draw_accepted_lookup(state: int, rates: tuple[float, ...]) -> tuple[int, int]:
    """(new state, drafted tokens accepted): one uniform u per step, j tokens accepted while u < q_j (the rates are
    non-increasing, so the count is the longest run)."""
    state, u = mulberry32(state)
    k = 0
    for q in rates:
        if u >= q:
            break
        k += 1
    return state, k
