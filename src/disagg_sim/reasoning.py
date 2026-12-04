"""A parametric generation-heavy agent workload (brief INV-15): ``agent-reasoning``.

An ASSUMPTION, not a measurement. Two axes are exposed instead of one preset:

* ``ratio``: input tokens to output tokens over a whole task, counted the way the earlier presets' ``input_to_output`` is
  (every step's whole prompt, cached prefix included, over every step's output). The measured agent presets sit at 86, 108
  and 178 to 1. The shape parameters below are interpolated in log space between two anchors, a coding-agent shape
  (``t = 0``) and a reasoning-heavy shape (``t = 1``), and ``t`` is found by bisection so the generated trace's ratio equals
  the target.
* ``tool_wait_median_ms``: the median of the lognormal tool wait that ends every step but the last. The tool share of task
  time follows from it and from the design that serves the task; the sweep script calibrates it.

The generator is a self-contained copy of the logic of ``model/agent_traces.py`` (Inference Architecture Lab) without
sub-agents; it emits the same task dictionaries ``workload.agent_sessions`` replays. The default (``reasoning_tasks`` is
never called by any earlier code path) changes no earlier number.
"""

from __future__ import annotations

import math
import random

# Anchors (ASSUMPTIONS; ranges in the sweep's JSON). t = 0: coding-agent shape (the `realistic` preset of INV-01 with its
# tool definitions folded into the shared prefix); t = 1: reasoning-heavy (few steps, thousands of output tokens a step,
# a small shared prefix, small tool results). Each tuple is (value at t = 0, value at t = 1).
ANCHORS = {
    "steps_mean": (60.0, 3.0),
    "shared_prefix": (10000.0, 300.0),
    "user_tokens": (400.0, 300.0),
    "growth_mean": (800.0, 150.0),
    "out_mean": (160.0, 4500.0),       # mean output tokens a step
}
GROWTH_SIGMA = 0.9
OUT_SIGMA = 0.6
STEPS_MAX = 200
MAX_CONTEXT = 131072
WAIT_SIGMA = 1.0


def _interp(name: str, t: float) -> float:
    a, b = ANCHORS[name]
    return math.exp(math.log(a) + t * (math.log(b) - math.log(a)))


def _logn(r: random.Random, mean: float, sigma: float) -> int:
    mu = math.log(mean) - sigma * sigma / 2.0
    return max(1, int(round(r.lognormvariate(mu, sigma))))


def shape(t: float) -> dict:
    return {k: _interp(k, t) for k in ANCHORS}


def reasoning_tasks(t: float, n_tasks: int = 48, seed: int = 1, tool_wait_median_ms: float = 1000.0) -> list[dict]:
    """``n_tasks`` task dicts (no sub-agents) of shape ``t`` in [0, 1]."""
    p = shape(t)
    r = random.Random(seed)
    shared = int(round(p["shared_prefix"]))
    tasks = []
    for tid in range(n_tasks):
        n_steps, q = 1, 1.0 / max(p["steps_mean"], 1.0)
        while n_steps < STEPS_MAX and r.random() > q:
            n_steps += 1
        ctx, steps = shared, []
        for k in range(n_steps):
            new = int(round(p["user_tokens"])) if k == 0 else _logn(r, p["growth_mean"], GROWTH_SIGMA)
            out = _logn(r, p["out_mean"], OUT_SIGMA)
            if ctx + new + out > MAX_CONTEXT:
                break
            wait = round(r.lognormvariate(math.log(tool_wait_median_ms), WAIT_SIGMA), 3)
            steps.append({"new_input_tokens": new, "prefix_reused_tokens": ctx, "output_tokens": out, "tool_wait_ms": wait,
                          "structured": False})
            ctx += new + out
        if steps:
            steps[-1]["tool_wait_ms"] = 0.0
            tasks.append({"task": len(tasks), "parent": None, "fork_step": None, "shared_prefix_tokens": shared, "steps": steps})
    return tasks


def ratio_of(tasks: list[dict]) -> float:
    """Input (whole prompts) over output tokens, as ``input_to_output`` of the trace metadata."""
    inp = sum(s["new_input_tokens"] + s["prefix_reused_tokens"] for t in tasks for s in t["steps"])
    out = sum(s["output_tokens"] for t in tasks for s in t["steps"])
    return inp / out


def t_for_ratio(target: float, n_tasks: int = 48, seed: int = 1) -> float:
    """The shape parameter whose generated trace has the target input-to-output ratio (bisection; the ratio falls as t grows)."""
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if ratio_of(reasoning_tasks(mid, n_tasks, seed)) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def tasks_for_ratio(target: float, tool_wait_median_ms: float, n_tasks: int = 48, seed: int = 1) -> list[dict]:
    return reasoning_tasks(t_for_ratio(target, n_tasks, seed), n_tasks, seed, tool_wait_median_ms)
