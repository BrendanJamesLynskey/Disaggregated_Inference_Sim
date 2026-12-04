"""Tool-call events of an agent workload (brief INV-09): what a step's tool calls look like, and the workload-side levers.

Every option is opt-in: ``agent_sessions(..., tools=None)`` (the default) draws nothing and changes nothing. A ``ToolModel``
turns each step that is followed by a tool wait into: ``n`` calls (a parallel step has several), their tokens, a duration per
call drawn from its category, and the tokens of the call that can be dispatched early. The simulator-side levers
(``SimConfig.early_dispatch``, ``tool_host_s``, ``resume_priority``, ``tool_wait_hint``) read the fields this stamps on a
``Request`` (``n_calls``, ``lead_tokens``, ``tool_exec_s``, ``wait_hint``).

Workload-side levers (fields of ``ToolModel``; each labelled where it changes the workload rather than the system):
  parallel        the wait of a step is the longest call, not the sum (LLMCompiler, arXiv:2312.04511). False models an agent
                  loop that runs a step's calls one after another.
  jump_forward    the share ``jumpable_share`` of a call's tokens is fixed by the call's grammar and is emitted without a
                  decode step (SGLang's compressed finite state machine, arXiv:2312.07104). They are appended to the
                  context as a short prefill, so here they move to the next step's prefill: a simplification (no extra
                  pass per jump run is charged).
  result_cap /    cap or shrink every tool result after the first step (a WORKLOAD change: it can drop information the
  result_ratio    agent needs, an accuracy risk this simulator does not model).
  multi_share     override the share of tool steps that issue more than one call (sensitivity).
  partial_frac    share of a call's own tokens whose execution can start before the call is complete (Conveyor's tool
                  partial execution, arXiv:2406.00059); 0 means a call starts only when complete. An ASSUMPTION swept.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

FIT_PATH = Path(__file__).parent / "data" / "inv09_tool_fit.json"


def load_fit(cls: str = "subagent") -> dict:
    return json.loads(FIT_PATH.read_text())["classes"][cls]


@dataclass(frozen=True)
class ToolModel:
    fit: dict = field(default_factory=lambda: load_fit("subagent"), repr=False)
    parallel: bool = False
    jump_forward: bool = False
    jumpable_share: float | None = None     # None: the fitted character share of the call (a measured lower bound)
    result_cap: int | None = None
    result_ratio: float = 1.0
    multi_share: float | None = None
    partial_frac: float = 0.0
    seed_offset: int = 7919

    def shares(self) -> list[tuple[int, float]]:
        s = self.fit["calls_per_step"]
        big = int(round(s.get("mean_of_4plus") or 4))
        base = {1: s["1"], 2: s["2"], 3: s["3"], big: s["4+"]} if big > 3 else {1: s["1"], 2: s["2"], 3: s["3"] + s["4+"]}
        if self.multi_share is not None:
            multi = sum(v for k, v in base.items() if k > 1) or 1.0
            base = {k: (1 - self.multi_share if k == 1 else self.multi_share * v / multi) for k, v in base.items()}
        return sorted(base.items())

    def draw_step(self, rng: random.Random, out_tokens: int) -> dict:
        """One tool-wait's events. ``out_tokens``: the step's own output length (the calls cannot exceed it)."""
        ns, ws = zip(*self.shares())
        n = rng.choices(ns, ws)[0]
        ct = self.fit["call_tokens"]
        total = 0.0
        for _ in range(n):
            total += rng.lognormvariate(math.log(ct["median"]), ct["sigma"])
        call_tokens = int(max(n, min(total, 0.95 * out_tokens)))
        cats = self.fit["categories"]
        names = sorted(cats)
        durs, hints = [], []
        for _ in range(n):
            c = cats[rng.choices(names, [cats[x]["call_share"] for x in names])[0]]
            durs.append(min(3600.0, rng.lognormvariate(math.log(c["median_s"]), c["sigma"])))
            hints.append(c["median_s"])
        agg = max if self.parallel else sum
        lead = call_tokens * (n - 1) / n if n > 1 else 0.0
        lead += self.partial_frac * call_tokens / n
        share = self.jumpable_share if self.jumpable_share is not None else self.fit["jumpable_share"]
        return {"n": n, "call_tokens": call_tokens, "lead_tokens": int(lead), "exec_s": agg(durs), "hint_s": agg(hints),
                "jump": int(share * call_tokens) if self.jump_forward else 0}

    def shrink_result(self, new: int) -> int:
        if self.result_ratio != 1.0:
            new = max(1, math.ceil(new * self.result_ratio))
        if self.result_cap is not None:
            new = min(new, self.result_cap)
        return new

    def rng(self, seed: int) -> random.Random:
        return random.Random(seed + self.seed_offset)


PARTS = ("queue", "prefill_first", "model_decode", "tool_call_decode", "result_prefill", "tool_exec", "host_round_trip")


def decompose(res) -> dict:
    """Mean task latency on the critical path (``agent_metrics.critical_path``) split into: queueing; the first step's prefill;
    model decode (the step's tokens that are not tool-call tokens); tool-call decode (the call tokens the device decoded: a
    step's decode time x call tokens / output tokens); result prefill (the prefill of a step resuming after a tool: the
    result, and anything not cached); tool execution not hidden by early dispatch; host round trip. Seconds per task, over
    the tasks that finished entirely. The parts sum to the task latency (a test pins it); a tool-call step's decode time is
    split pro rata to tokens, a simplification (hidden reasoning tokens and call tokens are not distinguished in time)."""
    from .agent_metrics import critical_path
    by_rid = {r.rid: r for r in res.requests}
    groups: dict[int, list] = {}
    for r in res.requests:
        if r.task is not None:
            groups.setdefault(r.task, []).append(r)
    rows = []
    for tid in sorted(groups):
        reqs = groups[tid]
        if any(r.finish is None for r in reqs):
            continue
        parent = [r for r in reqs if r.agent == 0]
        first, last = min(parent, key=lambda r: r.step), max(parent, key=lambda r: r.step)
        d = dict.fromkeys(PARTS, 0.0)
        for r, wait in critical_path(last, by_rid):
            d["queue"] += r.prefill_start - r.arrival
            pre = (r.first_token - r.prefill_start) if r.first_token is not None else (r.finish - r.prefill_start)
            dec = r.finish - r.prefill_start - pre
            d["prefill_first" if r.after is None else "result_prefill"] += pre
            prev = by_rid.get(r.after) if r.after is not None else None
            call_r = max(0, r.call_tokens - r.jumped_tokens)
            share = min(1.0, call_r / r.output_len) if r.output_len else 0.0
            d["tool_call_decode"] += dec * share
            d["model_decode"] += dec * (1 - share)
            host = prev.host_s if prev is not None else 0.0
            d["host_round_trip"] += min(wait, host)
            d["tool_exec"] += max(0.0, wait - host)
        d["latency"] = last.finish - first.arrival
        rows.append(d)
    n = len(rows) or 1
    out = {k: sum(x[k] for x in rows) / n for k in PARTS + ("latency",)}
    out["tasks"] = len(rows)
    return out
