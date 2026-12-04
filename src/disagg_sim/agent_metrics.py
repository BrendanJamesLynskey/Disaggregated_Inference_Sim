"""Per-task metrics of agent sessions (brief INV-02), computed from a finished simulation.

A *task* is one session: a parent agent and its sub-agents (``Request.task``). The simulator already stamps every step;
this file adds what an agent user pays for, from those stamps:

* **Task latency** on the critical path, split into *model time* (a step from its first admission to its last token:
  prefill, decode and any stalls inside the batch), *queueing* (arrival to first admission) and *tool time* (the tool
  wait that released the next step; sub-agents run concurrently, and a step that joins them is released by whichever of
  its own wait and its slowest sub-agent finishes last, so the path follows that one). The three sum to the task's
  latency, to rounding (a test pins it).
* **Steps and tokens** per task: every step of every agent, and the prompt and output tokens they carried.
* **Energy** per task: the dynamic joules of the steps it ran, shared out inside each batched step in proportion to
  the tokens each request had in it (``Request.energy_j``), plus the static (idle) power of every instance paid over
  the run, shared out in proportion to each task's latency: a task parked on a tool keeps its share of the powered
  cluster, so waits cost static energy. Host-link joules of KV swaps are in the dynamic part; the KV link's are not.
* **Cost per successful task**: device-seconds the task's steps used (a step's time x devices, shared as above) x an
  illustrative price per device-hour; idle capacity is not charged. Success is a parameterised model of retries, NOT a
  measurement: an unstructured step fails to parse with probability ``p_parse`` and is retried (up to ``max_retries``
  times; a task whose step exhausts them fails); a structured (masked) step never fails. A retry repeats its step's
  model time, energy, device-seconds and tokens; it is added after the simulation, so it neither queues behind other
  work nor loads the system, which understates contention. Cost per successful task is all tasks' cost, failures
  included, over the number of successes.
"""

from __future__ import annotations

import math
import random

from .metrics import _percentile_sorted, static_energy_j
from .sim import SimResult
from .workload import Request

P_PARSE = 0.05          # ASSUMPTION: probability that an unstructured step's output fails to parse
MAX_RETRIES = 3         # ASSUMPTION: retries before the task is given up


def _dist(xs: list[float]) -> dict:
    s = sorted(xs)
    return {"mean": sum(xs) / len(xs) if xs else math.nan, "p50": _percentile_sorted(s, 50),
            "p95": _percentile_sorted(s, 95), "p99": _percentile_sorted(s, 99)}


def critical_path(last: Request, by_rid: dict) -> list[tuple]:
    """The chain of steps that set a task's latency, from its last step back to its first: [(request, tool wait that
    released it)], earliest first. Each step is released by the latest of its predecessors: the previous step of its
    agent (finish + tool wait), the sub-agents it joins (their last steps' finish) or, for a sub-agent's first step,
    the parent's spawning step."""
    path, r = [], last
    while r is not None:
        cands = []
        if r.after is not None:
            cands.append((by_rid[r.after].finish + r.think, r.after, r.think))
        for c in r.after_all:
            cands.append((by_rid[c].finish, c, 0.0))
        if r.spawn_of is not None:
            cands.append((by_rid[r.spawn_of].finish + r.think, r.spawn_of, r.think))
        if not cands:
            path.append((r, 0.0))
            break
        _, nxt, wait = max(cands, key=lambda c: c[0])
        path.append((r, wait))
        r = by_rid[nxt]
    path.reverse()
    return path


def task_table(res: SimResult, *, p_parse: float = P_PARSE, max_retries: int = MAX_RETRIES,
               usd_per_device_hour: float = 3.0, seed: int = 0, structured_all: bool = False) -> list[dict]:
    """One row per task that finished entirely. ``structured_all`` treats every step as a masked tool call."""
    by_rid = {r.rid: r for r in res.requests}
    groups: dict[int, list] = {}
    for r in res.requests:
        if r.task is not None:
            groups.setdefault(r.task, []).append(r)
    static_j = sum(static_energy_j(res, i) for i in res.instances)
    rows = []
    for tid in sorted(groups):
        reqs = groups[tid]
        if any(r.finish is None for r in reqs):
            continue                                   # a rejected or unfinished task
        parent = [r for r in reqs if r.agent == 0]
        first, last = min(parent, key=lambda r: r.step), max(parent, key=lambda r: r.step)
        path = critical_path(last, by_rid)
        rng = random.Random(seed * 1_000_003 + tid)
        extra_by_rid, failed = {}, False
        for r in sorted(reqs, key=lambda r: r.rid):
            if r.structured or structured_all:
                continue
            k = 0
            while rng.random() < p_parse:
                k += 1
                if k > max_retries:
                    failed = True
                    k = max_retries
                    break
            if k:
                extra_by_rid[r.rid] = k
        model = queue = tool = 0.0
        for r, wait in path:
            queue += r.prefill_start - r.arrival
            model += r.finish - r.prefill_start
            tool += wait
        retry_t = sum(extra_by_rid[r.rid] * (r.finish - r.prefill_start) for r, _ in path if r.rid in extra_by_rid)
        latency = last.finish - first.arrival
        mult = lambda r: 1 + extra_by_rid.get(r.rid, 0)    # noqa: E731  attempts of a step
        rows.append({
            "task": tid, "failed": failed, "steps": len(reqs), "steps_with_retries": sum(mult(r) for r in reqs),
            "path_steps": len(path), "agents": len({r.agent for r in reqs}),
            "latency_s": latency + retry_t, "latency_no_retry_s": latency,
            "model_s": model + retry_t, "queue_s": queue, "tool_s": tool,
            "input_tokens": sum(r.prompt_len * mult(r) for r in reqs),
            "output_tokens": sum(r.output_len * mult(r) for r in reqs),
            "dynamic_j": sum(r.energy_j * mult(r) for r in reqs),
            "device_s": sum(r.dev_s * mult(r) for r in reqs),
        })
    total_lat = sum(x["latency_s"] for x in rows) or 1.0
    for x in rows:
        x["static_j"] = static_j * x["latency_s"] / total_lat
        x["energy_j"] = x["dynamic_j"] + x["static_j"]
        x["usd"] = x["device_s"] * usd_per_device_hour / 3600.0
    return rows


def summarise_tasks(res: SimResult, **kw) -> dict:
    """Task metrics at p50 / p95 / p99 (and the mean), and the totals that make cost per successful task."""
    rows = task_table(res, **kw)
    ok = [x for x in rows if not x["failed"]]
    n_tasks = len({r.task for r in res.requests if r.task is not None})
    out = {"tasks": n_tasks, "tasks_finished": len(rows), "tasks_succeeded": len(ok),
           "success_rate": len(ok) / n_tasks if n_tasks else math.nan}
    for key, field in (("latency_s", "latency_s"), ("model_s", "model_s"), ("queue_s", "queue_s"), ("tool_s", "tool_s"),
                       ("steps", "steps"), ("path_steps", "path_steps"), ("tokens_in", "input_tokens"),
                       ("tokens_out", "output_tokens"), ("energy_j", "energy_j"), ("usd", "usd")):
        out[key] = _dist([x[field] for x in ok])
    out["energy_split_j"] = {"dynamic_mean": _mean([x["dynamic_j"] for x in ok]),
                             "static_mean": _mean([x["static_j"] for x in ok])}
    out["usd_per_successful_task"] = sum(x["usd"] for x in rows) / len(ok) if ok else math.nan
    out["j_per_successful_task"] = sum(x["energy_j"] for x in rows) / len(ok) if ok else math.nan
    return out


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else math.nan
