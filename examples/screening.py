"""The lever screening (brief INV-06): every lever the simulator has, one at a time and stacked, on two workloads, two model
sizes and three systems, then re-run across the ranges of every uncertain input, and ranked.

    python examples/screening.py                 # the sweep (about 1 hour, 2 workers) -> examples/screening.json
    python examples/screening.py --quick         # a small grid, to test the script (not recorded)
    python examples/screening.py --rank-out DIR  # also write DIR/inv06_screening.json and .md from the finished sweep

Run it only while the machine has room (load under 6 and more than 12 GB free: ``--wait`` polls for that, bounded) and under
``systemd-run --user --scope -p MemoryMax=8G nice``.

Method. Rung R4 (the system-level simulator, no hardware measured). Each point is ``agentic.py``'s run (its docstring states what
is simulated: two colocated instances, or 1P1D, of one model on one system; ``agent`` and ``agent-measured`` workloads; per-task
metrics at p50 and p95) with one change from the baseline. A lever's gain on a metric is ``(baseline - lever) / baseline`` for
latency, energy and cost (positive is better) and ``(lever - baseline) / baseline`` for tokens/s, always against the baseline of
the same scenario (same model, system, workload and axis values), so an axis that moves the baseline itself cancels.

The full factorial (20 lever configurations x 12 model/system/workload cells x every axis combination) would be 10^4 runs; the screen
is instead: one-at-a-time and stacked at the reference point (the 20 levers of ``agentic.py`` plus the idle-gating lever and two
gated stacks), then each lever re-run with ONE input moved at a time (one-at-a-time sensitivity, not a factorial: interactions between
two moved inputs are not measured). The axes and their ranges are ``AXES``; parse-failure probability is post-hoc (the same runs,
re-scored). The model size, the workload preset and the system are the 12 cells of every table.

Assumptions (each a labelled parameter, none measured here): the parse-failure probability and retry cap (agent_metrics.py), the
speculative acceptance rate (``agentic.ALPHA``), the price per device-hour (agentic.py), the share of static power an idle-gating
design saves, and the host-link bandwidth range.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import agentic  # noqa: E402
from agentic import MODELS, PRESETS, SYSTEMS, clean, job_id, load_cache, wait_for_room, worker  # noqa: E402

OUT = HERE / "screening.json"
CACHE = HERE / "screening_cache.jsonl"
LOG = HERE / "screening.log"

GATE = 0.5                                   # idle-gating lever: fraction of static power saved while a device is not stepping (ASSUMPTION)
GATE_RANGE = (0.25, 0.75)
P_PARSE_RANGE = (0.01, 0.20)                 # parse-failure probability range around agent_metrics.P_PARSE = 0.05 (ASSUMPTION)

# lever name -> (agentic.LEVERS key, extra job fields). "structured" has no run of its own: it is the masked re-scoring of any run.
LEVS = {
    "base": ("base", {}),
    "prefix": ("prefix", {}), "keep": ("keep", {}), "swap": ("swap", {}), "adaptive": ("adaptive", {}),
    "chunked": ("chunked", {}), "spec": ("spec", {}), "kv-fp8": ("kv-fp8", {}), "kv-int4": ("kv-int4", {}),
    "lm-head-last": ("lm-head-last", {}), "disagg": ("disagg", {}),
    "idle-gate": ("base", {"idle_gate": GATE}),
    "prefix+keep": ("prefix+keep", {}), "prefix+swap": ("prefix+swap", {}), "prefix+adaptive": ("prefix+adaptive", {}),
    "prefix+adaptive+chunked": ("prefix+adaptive+chunked", {}),
    "prefix+adaptive+chunked+kv-fp8": ("prefix+adaptive+chunked+kv-fp8", {}),
    "all": ("all", {}), "all-int4": ("all-int4", {}), "disagg+prefix": ("disagg+prefix", {}),
    "disagg+prefix+kv-fp8": ("disagg+prefix+kv-fp8", {}),
    "prefix+adaptive+idle-gate": ("prefix+adaptive", {"idle_gate": GATE}),
    "all+idle-gate": ("all", {"idle_gate": GATE}),
    "idle-gate-lo": ("base", {"idle_gate": GATE_RANGE[0]}), "idle-gate-hi": ("base", {"idle_gate": GATE_RANGE[1]}),
}
REF_LEVERS = list(LEVS)
AXIS_LEVERS = ["prefix", "keep", "swap", "adaptive", "chunked", "spec", "kv-fp8", "kv-int4", "disagg", "idle-gate",
               "prefix+adaptive", "all", "disagg+prefix"]
SINGLE = ["prefix", "keep", "swap", "adaptive", "chunked", "spec", "kv-fp8", "kv-int4", "lm-head-last", "disagg", "idle-gate"]
STACKS = ["prefix+keep", "prefix+swap", "prefix+adaptive", "prefix+adaptive+chunked", "prefix+adaptive+chunked+kv-fp8", "all",
          "all-int4", "disagg+prefix", "disagg+prefix+kv-fp8", "prefix+adaptive+idle-gate", "all+idle-gate"]

# axis -> (job key, values, levers re-run, label). Each value is moved alone; the reference value is the ref run.
AXES = {
    "idle_w": ("idle_scale", [0.5, 2.0], AXIS_LEVERS, "idle (static) power x the preset's idle_w"),
    "tool_wait": ("wait_scale", [0.25, 4.0], AXIS_LEVERS, "every tool wait x"),
    "shared_prefix": ("shared", [1000, 32000], AXIS_LEVERS, "shared system prompt + tool definitions, tokens (trace: 6,000)"),
    "fanout": ("fanout", [0.0, 2.0], AXIS_LEVERS, "sub-agent fan-out x the trace's (0 = none, 2 = twice the sub-agents)"),
    "load": ("rate", [0.03, 0.3], AXIS_LEVERS, "offered load, sessions/s (reference 0.1)"),
    "host_link": ("host_bw_scale", [0.5, 2.0], ["swap", "adaptive", "prefix+adaptive", "all"], "host-link bandwidth x PCIe Gen5 x16 (64 GB/s)"),
    "alpha": ("alpha", [0.5, 0.9], ["spec", "all"], "speculative acceptance per drafted token (reference 0.7)"),
}
REF_RATE = agentic.REF_RATE


def jobs_for(model, system, preset, lever, extra, stage, n=None):
    key, ex = LEVS[lever]
    j = dict(model=model, system=system, lever=key, preset=preset, rate=REF_RATE, n=agentic.N_SESSIONS[preset] if n is None else n,
             stage=stage, **ex)
    j.update(extra)
    return j


def build_jobs(quick: bool) -> list[dict]:
    jobs = []
    models = ["llama3-8b"] if quick else list(MODELS)
    systems = ["h100", "sram-asic"] if quick else SYSTEMS
    presets = ["agent"] if quick else PRESETS
    n = 6 if quick else None
    for model in models:
        for system in systems:
            for preset in presets:
                for lever in (["base", "prefix", "swap", "idle-gate"] if quick else REF_LEVERS):
                    jobs.append(jobs_for(model, system, preset, lever, dict(p_axis=list(P_PARSE_RANGE)), "ref", n))
                for axis, (key, values, levers, _) in AXES.items():
                    if quick and axis not in ("idle_w", "host_link"):
                        continue
                    for v in values:
                        base_needed = key not in ("host_bw_scale", "alpha")       # those leave the baseline unchanged
                        for lever in (["base"] if base_needed else []) + [l for l in levers if not quick or l in ("swap", "idle-gate")]:
                            jobs.append(jobs_for(model, system, preset, lever, {key: v}, "axis:" + axis, n))
    seen, out = set(), []
    for j in jobs:
        i = job_id(j)
        if i not in seen:
            seen.add(i)
            out.append(j)
    return out


# ───────────────────────────────────────────── records and gains ──
def lever_of(job: dict) -> str:
    """The screening lever name of a job (the inverse of ``jobs_for``)."""
    ex = {k: job[k] for k in ("idle_gate",) if k in job}
    for name, (key, e) in LEVS.items():
        if key == job["lever"] and e == ex:
            return name
    raise KeyError(job)


def scenario_of(job: dict) -> str:
    for axis, (key, _, _, _) in AXES.items():
        if key in job and (key != "rate" or job["rate"] != REF_RATE):
            return f"{axis}={job[key]}"
    return "ref"


METRICS = {   # name -> (getter on a run, True when a larger value is better)
    "latency_p50": (lambda r, k="tasks": r[k]["latency_s"]["p50"], False),
    "latency_p95": (lambda r, k="tasks": r[k]["latency_s"]["p95"], False),
    "energy_per_task": (lambda r, k="tasks": r[k]["energy_j"]["p50"], False),
    "cost_per_success": (lambda r, k="tasks": r[k]["usd_per_successful_task"], False),
    "tok_s_user": (lambda r, k="tasks": r["tok_s_user_p50"], True),
    "tok_s_device": (lambda r, k="tasks": r["tok_s_device"], True),
}


def compact(r: dict) -> dict:
    if "error" in r:
        return {"error": r["error"]}
    out = {"tok_s_user_p50": r["tok_s_user_p50"], "tok_s_device": r["tok_s_device"], "tool_wait_frac": r["tool_wait_frac"],
           "slo_attainment": r["slo_attainment"], "concurrent_sessions": r["concurrent_sessions"], "devices": r["devices"]}
    for tag in ("tasks", "tasks_structured"):
        t = r[tag]
        out[tag] = {"latency_s": {k: t["latency_s"][k] for k in ("p50", "p95")}, "energy_j": {"p50": t["energy_j"]["p50"]},
                    "usd_per_successful_task": t["usd_per_successful_task"], "success_rate": t["success_rate"],
                    "tasks_succeeded": t["tasks_succeeded"]}
    if "tasks_p" in r:
        out["tasks_p"] = {p: {"latency_s": {k: t["latency_s"][k] for k in ("p50", "p95")}, "energy_j": {"p50": t["energy_j"]["p50"]},
                              "usd_per_successful_task": t["usd_per_successful_task"], "success_rate": t["success_rate"]}
                          for p, t in r["tasks_p"].items()}
    return out


def metric(r: dict, name: str, tag: str = "tasks"):
    get, _ = METRICS[name]
    try:
        v = get(r, tag) if tag != "tasks" else get(r)
    except (KeyError, TypeError):
        return None
    return v if v is not None and math.isfinite(v) else None


def gain(x: float | None, b: float | None, name: str) -> float | None:
    """Relative gain, positive better (a lower latency, energy or cost; a higher tokens/s)."""
    if x is None or b is None or not b:
        return None
    return (b - x) / b if not METRICS[name][1] else (x - b) / b


def run_table(results: dict, jobs: list[dict]) -> dict:
    """(model, system, preset, scenario, lever) -> compact run."""
    out = {}
    for j in jobs:
        r = results.get(job_id(j))
        if r is None:
            continue
        out[(j["model"], j["system"], j["preset"], scenario_of(j), lever_of(j))] = compact(r)
    return out


def cell_gains(runs: dict, model, system, preset, scenario, lever, name):
    """Lever gain on ``name`` in one cell and scenario against that scenario's baseline (the ref baseline where an axis leaves
    the baseline unchanged)."""
    x = runs.get((model, system, preset, scenario, lever))
    b = runs.get((model, system, preset, scenario, "base")) or runs.get((model, system, preset, "ref", "base"))
    if x is None or b is None or "error" in x or "error" in b:
        return None
    return gain(metric(x, name), metric(b, name), name)


def structured_gain(runs, model, system, preset, scenario, name, p=None):
    """The structured-output lever: the masked re-scoring of the baseline run (no parse failures) against the same run scored
    with the unstructured steps failing to parse with probability p (default agent_metrics.P_PARSE)."""
    b = runs.get((model, system, preset, scenario, "base"))
    if b is None or "error" in b:
        return None
    src = b["tasks"] if p is None else b["tasks_p"][str(p)]
    mask = b["tasks_structured"]
    pick = {"latency_p50": lambda t: t["latency_s"]["p50"], "latency_p95": lambda t: t["latency_s"]["p95"],
            "energy_per_task": lambda t: t["energy_j"]["p50"], "cost_per_success": lambda t: t["usd_per_successful_task"]}
    if name not in pick:
        return None
    return gain(pick[name](mask), pick[name](src), name)


def analyse(results: dict, jobs: list[dict]) -> dict:
    runs = run_table(results, jobs)
    cells = [(m, s, p) for m in MODELS for s in SYSTEMS for p in PRESETS]
    names = ["latency_p50", "latency_p95", "energy_per_task", "cost_per_success", "tok_s_user", "tok_s_device"]
    scen = {axis: [f"{axis}={v}" for v in vals] for axis, (_, vals, _, _) in AXES.items()}
    table = {}
    levers = [l for l in SINGLE + STACKS] + ["structured", "load-x3"]
    for lever in levers:
        row = {"ref": {}, "axes": {}}
        for name in names:
            ref = []
            for c in cells:
                if lever == "structured":
                    g = structured_gain(runs, *c, "ref", name)
                elif lever == "load-x3":
                    x = runs.get((*c, "load=0.3", "base"))
                    b = runs.get((*c, "ref", "base"))
                    g = gain(metric(x, name), metric(b, name), name) if x and b and "error" not in x and "error" not in b else None
                else:
                    g = cell_gains(runs, *c, "ref", lever, name)
                ref.append({"cell": "|".join(c), "gain": g})
            row["ref"][name] = ref
            per_axis = {}
            for axis, scs in scen.items():
                vals = {}
                for sc in scs:
                    gs = []
                    for c in cells:
                        if lever == "structured":
                            g = structured_gain(runs, *c, sc, name) if (*c, sc, "base") in runs else None
                        elif lever == "load-x3":
                            g = None
                        else:
                            g = cell_gains(runs, *c, sc, lever, name) if (*c, sc, lever) in runs else None
                        gs.append(g)
                    vals[sc] = gs
                per_axis[axis] = vals
            if lever == "structured":                      # the parse-failure axis (post-hoc)
                per_axis["parse_failure_p"] = {f"parse_failure_p={p}": [structured_gain(runs, *c, "ref", name, p) for c in cells]
                                               for p in P_PARSE_RANGE}
            elif lever not in ("load-x3",):
                pp = {}
                for p in P_PARSE_RANGE:
                    gs = []
                    for c in cells:
                        x = runs.get((*c, "ref", lever))
                        b = runs.get((*c, "ref", "base"))
                        g = None
                        if x and b and "error" not in x and "error" not in b and "tasks_p" in x and name in (
                                "latency_p50", "latency_p95", "energy_per_task", "cost_per_success"):
                            pick = {"latency_p50": lambda t: t["latency_s"]["p50"], "latency_p95": lambda t: t["latency_s"]["p95"],
                                    "energy_per_task": lambda t: t["energy_j"]["p50"],
                                    "cost_per_success": lambda t: t["usd_per_successful_task"]}[name]
                            g = gain(pick(x["tasks_p"][str(p)]), pick(b["tasks_p"][str(p)]), name)
                        gs.append(g)
                    pp[f"parse_failure_p={p}"] = gs
                per_axis["parse_failure_p"] = pp
            row["axes"][name] = per_axis
        table[lever] = row
    return {"runs": {"|".join(k): v for k, v in runs.items()}, "table": table, "cells": ["|".join(c) for c in cells]}


# ───────────────────────────────────────────── ranking ──
def _gmean_gain(xs, higher: bool = False):
    """Geometric mean of the per-cell ratios, restated as a gain. A gain g of a lower-is-better metric is the ratio 1 - g (lever over baseline), of a
    higher-is-better metric 1 + g; the geometric mean of those ratios is the summary of a set of ratios across unlike cells (H&P 1.8, INV-29), the
    median of percentages is not. None when a ratio is not positive (a gain of 100% or more on a lower-is-better metric, which a finished run cannot give)."""
    rs = [(1 + x) if higher else (1 - x) for x in xs]
    if not rs or min(rs) <= 0:
        return None
    gm = math.exp(sum(math.log(r) for r in rs) / len(rs))
    return gm - 1 if higher else 1 - gm


def _stats(xs, higher: bool = False):
    """min, median, geometric mean (``geomean``, the summary the tables print since INV-30) and max of a set of per-cell gains."""
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"min": min(xs), "median": statistics.median(xs), "geomean": _gmean_gain(xs, higher), "max": max(xs), "n": len(xs)}


def summarise_lever(row: dict, name: str) -> dict:
    ref = [g["gain"] for g in row["ref"][name]]
    allv = list(ref)
    spread = {}
    for axis, vals in row["axes"][name].items():
        pooled = [g for gs in vals.values() for g in gs]
        allv += pooled
        # how far the gain moves when this input moves: per cell, the largest |gain(axis value) - gain(ref)|, median over cells
        moves = []
        for ci, r in enumerate(ref):
            gs = [gs_[ci] for gs_ in vals.values() if gs_[ci] is not None]
            if r is not None and gs:
                moves.append(max(abs(g - r) for g in gs))
        spread[axis] = statistics.median(moves) if moves else None
    hi = METRICS[name][1]
    st_all, st_ref = _stats(allv, hi), _stats(ref, hi)
    eps = 0.005          # a gain inside +-0.5% is not called better or worse
    med = (st_ref["geomean"] if st_ref["geomean"] is not None else st_ref["median"]) if st_ref else 0.0
    if st_all is None:
        verdict = "no data"
    elif max(abs(st_all["max"]), abs(st_all["min"])) <= eps:
        verdict = "robust no effect"
    elif st_all["min"] > -eps and med > eps:
        verdict = "robust gain"                  # never worse than 0.5% below the baseline anywhere in the ranges
    elif st_all["max"] < eps and med < -eps:
        verdict = "robust loss"
    else:
        verdict = "not robust (sign changes)"
    limiting = max(((a, s) for a, s in spread.items() if s is not None), key=lambda t: t[1], default=(None, None))
    return {"ref_cells": st_ref, "all_scenarios": st_all, "verdict": verdict, "sign_flips_in": sorted(
        {axis for axis, vals in row["axes"][name].items() if any(g is not None and g < -eps for gs in vals.values() for g in gs)
         and any(g is not None and g > eps for gs in vals.values() for g in gs)}),
            "most_limiting_input": limiting[0], "movement_of_gain_by_input": spread}


# ───────────────────────────────────────────── routing: what each lever depends on and where it is best verified ──
# lever -> (family, depends on, rung, one line of reasoning). These are judgements about the lever, not outputs of the sweep.
GPU_R = "GPU (R1-GPU, INV-04 harness on vLLM)"
HW_R = "RTL or board (R2/R1)"
SIM_R = "simulation only"
ROUTING = {
    "prefix": ("prefix caching", "scheduling software", GPU_R,
               "vLLM implements automatic prefix caching; the harness's `prefix_cache` configuration measures its hit rate, latency and energy on a real GPU."),
    "keep": ("tool-wait KV", "hardware design and scheduling", HW_R,
             "pinning a waiting session's KV needs spare capacity; no serving stack here has a pin-over-tool-wait mode to measure, so the mechanism (park and resume) is tested on the small engine, scale stays simulated."),
    "swap": ("tool-wait KV", "hardware design (host or off-chip link)", HW_R,
             "the cost is the copy over the host link and the resume; a park-and-resume datapath can be timed in RTL or on a board, a datacentre GPU's PCIe path cannot be changed."),
    "adaptive": ("tool-wait KV", "hardware design and scheduling", HW_R,
                 "a per-wait choice between keep, swap and discard rests on the same park-and-resume costs; those costs are what the small engine can measure."),
    "chunked": ("chunked prefill", "scheduling software", GPU_R,
                "vLLM implements chunked prefill with a token budget; the harness's `chunked_prefill` configuration measures it."),
    "spec": ("speculative decoding", "scheduling software and the draft", GPU_R,
             "vLLM implements n-gram and draft-model speculation; the acceptance rate, the sweep's main assumption, is only measurable on real text and a real model."),
    "kv-fp8": ("KV format", "hardware support for the format", GPU_R,
               "vLLM's fp8 KV cache runs on compute capability 8.0 or later (L4, A100, H100); T4 is skipped by the harness."),
    "kv-int4": ("KV format", "hardware support for the format", SIM_R,
                "no vLLM release the harness pins serves an int4 KV cache, and the tiny engine cannot show a bandwidth effect at scale."),
    "lm-head-last": ("prefill LM head", "engine datapath (the baseline is naive)", HW_R,
                     "serving stacks already compute logits only where a token is sampled, so on a GPU the lever is already in the baseline; the saving is a property of an engine datapath, which the RTL engine of INV-01 measures."),
    "disagg": ("disaggregation", "scheduling software and the interconnect", SIM_R,
               "the harness drives one GPU and vLLM's disaggregated prefill needs two devices and a KV connector: no rung here can test it honestly yet."),
    "idle-gate": ("idle power", "hardware design", HW_R,
                  "clock enables and power gating through tool waits are properties of the silicon; the small engine on a board with measurable rails can give the mechanism's saving and wake cost, which is the parameter this sweep assumes."),
    "structured": ("structured output", "scheduling software and the token-mask datapath", GPU_R + " for the software lever; RTL (R2) for the mask datapath",
                   "vLLM implements guided JSON, so its overhead is measurable on a GPU; the parse-failure rate the gain rests on is an assumption only real traffic can set, and the mask datapath's cycle cost is an RTL measurement."),
    "load-x3": ("concurrency", "scheduling software", GPU_R,
                "concurrency is an axis of the harness sweep; tokens/s per GPU against latency is the first thing a real GPU shows."),
}
STACK_ROUTING = ("stack", "scheduling software (the stacked levers' own)", GPU_R,
                 "stacks of levers a serving stack implements can be run as one configuration (`all_on` is the harness's stack).")
ROUTING_STACK_OVERRIDES = {
    "prefix+keep": HW_R, "prefix+swap": HW_R, "prefix+adaptive": HW_R, "prefix+adaptive+chunked": HW_R,
    "prefix+adaptive+chunked+kv-fp8": HW_R, "all": HW_R, "all-int4": SIM_R, "disagg+prefix": SIM_R, "disagg+prefix+kv-fp8": SIM_R,
    "prefix+adaptive+idle-gate": HW_R, "all+idle-gate": HW_R,
}


def route(lever: str) -> tuple:
    if lever in ROUTING:
        return ROUTING[lever]
    rung = ROUTING_STACK_OVERRIDES.get(lever, STACK_ROUTING[2])
    parts = lever.split("+")
    reason = ("contains the tool-wait KV policy (`adaptive` or `keep`/`swap`), which no serving stack here implements: the software levers "
              "in it are verified on the GPU one at a time, the KV policy's mechanism on the engine" if any(p in ("adaptive", "keep", "swap") for p in parts) or lever == "all" or lever == "all-int4" else
              "contains a lever that cannot be tested on the GPU rung") if rung != GPU_R else STACK_ROUTING[3]
    if "idle-gate" in parts or lever == "all+idle-gate":
        reason = "contains idle gating, a hardware-design lever: its mechanism is measured on the engine; the rest on the GPU one lever at a time"
    if "int4" in lever or "disagg" in lever:
        reason = "contains a lever no rung here can test honestly yet (int4 KV, disaggregation): simulation only"
    return ("stack", "scheduling software and hardware design", rung, reason)


MARGINALS = [("adaptive", "prefix", "prefix+adaptive"), ("keep", "prefix", "prefix+keep"), ("swap", "prefix", "prefix+swap"),
             ("chunked", "prefix+adaptive", "prefix+adaptive+chunked"),
             ("kv-fp8", "prefix+adaptive+chunked", "prefix+adaptive+chunked+kv-fp8"),
             ("spec (and fp8 KV already on)", "prefix+adaptive+chunked+kv-fp8", "all"),
             ("idle-gate", "prefix+adaptive", "prefix+adaptive+idle-gate"), ("idle-gate", "all", "all+idle-gate"),
             ("prefix", "disagg", "disagg+prefix"), ("kv-fp8", "disagg+prefix", "disagg+prefix+kv-fp8")]
METRIC_LABEL = {"latency_p50": "task latency p50", "latency_p95": "task latency p95", "energy_per_task": "energy per task",
                "cost_per_success": "cost per successful task", "tok_s_user": "tokens/s/user", "tok_s_device": "tokens/s/device"}
SCORE_METRICS = ("latency_p50", "energy_per_task", "cost_per_success")
SUMMARY_METRICS = ("latency_p50", "latency_p95", "energy_per_task", "cost_per_success", "tok_s_user", "tok_s_device")
AXIS_LABEL = {"idle_w": "idle_w", "tool_wait": "tool-wait fraction", "shared_prefix": "shared-prefix length", "fanout": "sub-agent fan-out",
              "load": "offered load", "host_link": "host-link bandwidth", "alpha": "speculative acceptance", "parse_failure_p": "parse-failure p"}


def rank(data: dict) -> dict:
    table = data["table"]
    out = {"levers": {}, "order": []}
    for lever, row in table.items():
        fam, dep, rung, why = route(lever)
        per = {m: summarise_lever(row, m) for m in SUMMARY_METRICS}
        sc = [per[m]["ref_cells"]["geomean"] for m in SCORE_METRICS if per[m]["ref_cells"]]
        # the three metrics are all lower-is-better: the score is the geometric mean of their ratios, as a gain
        score = _gmean_gain(sc) if sc and None not in sc else float("-inf")
        lim = {}
        for m in SCORE_METRICS:
            if per[m]["most_limiting_input"]:
                lim[m] = (per[m]["most_limiting_input"], per[m]["movement_of_gain_by_input"][per[m]["most_limiting_input"]])
        top = max(lim.values(), key=lambda t: t[1] or 0)[0] if lim else None
        # how much the gain differs between the systems at the reference point (hardware dependence)
        by_sys, by_sys_med = {}, {}
        for s in SYSTEMS:
            vals = [g["gain"] for m in ("energy_per_task",) for g in row["ref"][m] if g["cell"].split("|")[1] == s and g["gain"] is not None]
            by_sys[s] = _gmean_gain(vals) if vals else None
            by_sys_med[s] = statistics.median(vals) if vals else None
        robust = {m: per[m]["verdict"] for m in SCORE_METRICS}
        out["levers"][lever] = {"family": fam, "depends_on": dep, "rung": rung, "rung_reason": why, "score": score,
                                "metrics": per, "robust_by_metric": robust,
                                "robust": all(v == "robust gain" for v in robust.values()),
                                "most_limiting_input": top, "limiting_by_metric": {m: v[0] for m, v in lim.items()},
                                "energy_gain_geomean_by_system": by_sys, "energy_gain_median_by_system": by_sys_med}
    out["marginals"] = {}
    for new, onto, stack in MARGINALS:
        mm = {}
        for m in SCORE_METRICS:
            xs = []
            for a, b in zip(table[stack]["ref"][m], table[onto]["ref"][m]):
                if a["gain"] is not None and b["gain"] is not None and b["gain"] != 1:
                    xs.append(1 - (1 - a["gain"]) / (1 - b["gain"]))
            mm[m] = _stats(xs)       # marginal gains are 1 - ratio of two lower-is-better ratios: the geometric mean is of 1 - gain
        out["marginals"][f"{new} | {onto}"] = mm
    out["order"] = sorted((l for l in out["levers"] if l != "load-x3"), key=lambda l: -out["levers"][l]["score"])
    return out


def pct(x):
    return "n/a" if x is None else f"{100 * x:+.0f}%"


def cell(st):
    if not st:
        return "n/a"
    return f"{pct(st['geomean'] if st['geomean'] is not None else st['median'])} [{pct(st['min'])}, {pct(st['max'])}]"


def write_ranking(data: dict, outdir: Path) -> None:
    r = rank(data)
    meta = data["meta"]
    res = {"schema": "inv06_screening_v1", "meta": meta, "cells": data["cells"], "ranking": r}
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "inv06_screening.json").write_text(json.dumps(clean(res), indent=1, allow_nan=False))
    L = []
    w = L.append
    w("# Investigation INV-06: lever screening, ranking and routing")
    w("")
    w(f"Rung R4 (the system-level simulator, `Disaggregated_Inference_Sim` {meta['simulator_commit']}, sweep of {meta['generated']}): "
      f"{meta['jobs']} simulated runs, nothing measured on hardware. Source: `examples/screening.json` in the simulator repository, "
      f"produced by `examples/screening.py`; the raw numbers are in `inv06_screening.json` beside this file.")
    w("")
    w("## How to read it")
    w("")
    w("- **Cells.** Twelve: Llama-3-8B and Llama-3-70B, on H100, B200 and the illustrative SRAM-heavy ASIC (`sram-asic`), under the two "
      "agent workloads (`agent`: the INV-01 realistic trace preset; `agent-measured`: INV-03's measured interactive statistics). Two colocated instances, "
      "or one prefill plus one decode instance, at 0.1 sessions/s; the sweep's own header (`agentic.py`) states the rest of the setup.")
    w("- **Gain** is the change from the baseline of the same scenario (paged KV, KV freed at every tool wait, no cache), positive better: "
      "a lower latency, energy or cost, a higher tokens/s. Each entry is `geometric mean [min, max]` over the twelve cells at the reference point (the geometric mean of the per-cell ratios, lever over baseline, restated as a gain).")
    w("- **Robust** means the gain is better by more than 0.5% in every one of the cells and in every one-at-a-time perturbation of an "
      "uncertain input (below): its sign holds across every range. `no (sign changes)` names the inputs across which it flips.")
    w("- **Screen, not factorial.** A full factorial over every lever, cell and input would be about 10^4 runs. The sweep is one-at-a-time "
      "and stacked at the reference point, then each lever re-run with one input moved at a time. Two inputs moved together are not measured.")
    w("- **Uncertain inputs and ranges.** Static power `idle_w` x0.5 and x2 of the preset; tool waits x0.25 and x4; shared prefix 1,000 and "
      "32,000 tokens (trace: 6,000); sub-agent fan-out none and twice the trace's; offered load 0.03 and 0.3 sessions/s; host-link bandwidth "
      "x0.5 and x2 of PCIe Gen5 x16 (swap-using levers only); speculative acceptance 0.5 and 0.9 (0.7 assumed); parse-failure probability "
      f"{meta['parse_failure_range'][0]} and {meta['parse_failure_range'][1]} ({meta['parse_failure_assumed']} assumed; re-scoring of the same runs); "
      "the model size and the workload preset are the cells.")
    w("- **Assumption labels.** Parse-failure probability and the retry cap, the speculative acceptance rate, the price per device-hour, "
      f"the idle-gating saving ({int(100 * meta['idle_gate_saving_assumption'])}% of static power while a device is not executing a step, "
      f"range {int(100 * meta['idle_gate_range'][0])}% to {int(100 * meta['idle_gate_range'][1])}%; **no source: an assumption**, "
      "this sweep exists to show how much it matters) and the SRAM ASIC itself are assumptions. Wake-up latency and gating entry thresholds are not modelled.")
    w("- **Load regime.** At the reference load several cells are saturated (queueing dominates task latency, SLO attainment is low in the "
      "`agentic.json` table). Latency gains there are queueing gains; the load axis (0.03 and 0.3 sessions/s) shows how far they move.")
    w("")
    order = r["order"]
    L2 = r["levers"]

    def table(levers, title):
        w(f"### {title}")
        w("")
        w("| Rank | Lever | Task latency p50 | Energy per task | Cost per successful task | Robust | Depends on | Most limiting input | Best rung |")
        w("|---|---|---|---|---|---|---|---|---|")
        for lv in levers:
            x = L2[lv]
            rk = order.index(lv) + 1
            rob = ("yes" if x["robust"] else "no: " + "; ".join(
                f"{METRIC_LABEL[m].split(' ')[0] if m != 'latency_p50' else 'latency'} {v}" for m, v in x["robust_by_metric"].items() if v != "robust gain"))
            w(f"| {rk} | `{lv}` | {cell(x['metrics']['latency_p50']['ref_cells'])} | {cell(x['metrics']['energy_per_task']['ref_cells'])} | "
              f"{cell(x['metrics']['cost_per_success']['ref_cells'])} | {rob} | {x['depends_on']} | "
              f"{AXIS_LABEL.get(x['most_limiting_input'], x['most_limiting_input'] or '-')} | {x['rung']} |")
        w("")

    w("## Ranking and routing")
    w("")
    w("Rank is by the geometric mean of the three metrics' geometric-mean ratios (latency p50, energy per task, cost per successful task) at the reference point, over all "
      "twenty-odd configurations together; single levers and stacks are listed apart below, keeping that rank.")
    w("")
    table([l for l in order if l in SINGLE or l == "structured"], "Single levers")
    table([l for l in order if l in STACKS], "Stacks")
    lx = L2["load-x3"]["metrics"]
    w("### Concurrency (offered load x3: 0.3 against 0.1 sessions/s, baseline configuration)")
    w("")
    w("Not a lever that is better or worse; a trade. Geometric mean [min, max] over the twelve cells: "
      + "; ".join(f"{METRIC_LABEL[m]} {cell(lx[m]['ref_cells'])}" for m in SUMMARY_METRICS)
      + f". Best rung: {L2['load-x3']['rung']}. {L2['load-x3']['rung_reason']}")
    w("")
    w("### Why each lever is routed where it is")
    w("")
    for lv in order + ["load-x3"]:
        x = L2[lv]
        w(f"- `{lv}` ({x['family']}): **{x['rung']}**. {x['rung_reason']}")
    w("")
    w("## Marginal value inside a stack")
    w("")
    w("A lever's gain against the bare baseline overstates what it adds once another lever has removed the same work (the tool-wait KV "
      "policies and prefix caching both stop the re-computation of a session's context). Marginal gain = 1 - (1 - stack gain) / (1 - "
      "gain of the stack without the lever), per cell, then the geometric mean [min, max] over the twelve cells at the reference point.")
    w("")
    w("| Lever added | To | Task latency p50 | Energy per task | Cost per successful task |")
    w("|---|---|---|---|---|")
    for new, onto, stack in MARGINALS:
        mg = r["marginals"][f"{new} | {onto}"]
        w(f"| `{new}` | `{onto}` | " + " | ".join(cell(mg[m]) for m in SCORE_METRICS) + " |")
    w("")
    w("## Gains at the tails and in throughput")
    w("")
    w("| Lever | Latency p95 | Tokens/s/user | Tokens/s/device |")
    w("|---|---|---|---|")
    for lv in order:
        m = L2[lv]["metrics"]
        w(f"| `{lv}` | {cell(m['latency_p95']['ref_cells'])} | {cell(m['tok_s_user']['ref_cells'])} | {cell(m['tok_s_device']['ref_cells'])} |")
    w("")
    w("## Sensitivity: how far each gain moves")
    w("")
    w("The median over the twelve cells of the largest change in a lever's gain (percentage points of the baseline) when one input is moved "
      "across its range, for energy per task. The largest per lever is the input that most limits confidence in that number.")
    w("")
    axes = list(AXIS_LABEL)
    w("| Lever | " + " | ".join(AXIS_LABEL[a] for a in axes) + " |")
    w("|---|" + "---|" * len(axes))
    for lv in order:
        mv = L2[lv]["metrics"]["energy_per_task"]["movement_of_gain_by_input"]
        w(f"| `{lv}` | " + " | ".join("-" if mv.get(a) is None else f"{100 * mv[a]:.1f}" for a in axes) + " |")
    w("")
    w("## Energy-per-task gain by system, at the reference point")
    w("")
    w("A gain that differs a lot between systems depends on the hardware design, one that does not is mostly software.")
    w("")
    w("| Lever | " + " | ".join(SYSTEMS) + " |")
    w("|---|" + "---|" * len(SYSTEMS))
    for lv in order:
        b = L2[lv]["energy_gain_geomean_by_system"]
        w(f"| `{lv}` | " + " | ".join(pct(b[s]) for s in SYSTEMS) + " |")
    w("")
    hw = [l for l in order if l in SINGLE and L2[l]["rung"] == HW_R]
    gpu = [l for l in order if l in SINGLE + ["structured"] and L2[l]["rung"].startswith(GPU_R)] + ["load-x3"]
    w("## Top hardware candidates")
    w("")
    w("Single levers whose gain depends on the hardware design and whose best rung is RTL or board, in rank order (the generated list; the "
      "reading of it is in the INV-06 report and `docs/investigation.md`):")
    w("")
    for lv in hw:
        x = L2[lv]
        w(f"{hw.index(lv) + 1}. `{lv}`: energy per task {cell(x['metrics']['energy_per_task']['ref_cells'])}, latency p50 "
          f"{cell(x['metrics']['latency_p50']['ref_cells'])}, cost {cell(x['metrics']['cost_per_success']['ref_cells'])}; robust: "
          f"{'yes' if x['robust'] else 'no'}; most limiting input: {AXIS_LABEL.get(x['most_limiting_input'], x['most_limiting_input'])}.")
    w("")
    mg = r["marginals"]
    ig = L2["idle-gate"]["energy_gain_geomean_by_system"]
    w("Reading of the list. The three tool-wait KV levers head it because the baseline frees the KV at every wait and has no cache; once a "
      f"prefix cache exists the adaptive policy adds a geometric mean of {pct(mg['adaptive | prefix']['energy_per_task']['geomean'])} of energy per task "
      f"(range {pct(mg['adaptive | prefix']['energy_per_task']['min'])} to {pct(mg['adaptive | prefix']['energy_per_task']['max'])}) and keep "
      f"{pct(mg['keep | prefix']['energy_per_task']['geomean'])}, so park and resume is a smaller candidate than its rank suggests and "
      "mostly a candidate where device memory is short (swap is worse than discarding on the SRAM ASIC). Idle gating is never worse than "
      f"the baseline; its energy-per-task gain at 50% saved is {pct(ig['h100'])} on H100, {pct(ig['b200'])} on B200 and {pct(ig['sram-asic'])} "
      "on the SRAM ASIC at the reference point, scaling with the tool-wait fraction, and it rests on an assumed saving the engine can measure. "
      "The report's three hardware candidates, in order: idle power through tool waits, KV park and resume, the token-mask datapath "
      "(small at system level, a few per cent at most; its cycle cost is what R2 adds).")
    w("")
    w("## GPU verification set")
    w("")
    w("Levers a serving stack implements, to be checked on a real GPU through the INV-04 harness (predictions in `inv06_gpu_predictions.json`, "
      "written first): " + ", ".join(f"`{l}`" for l in gpu) + ".")
    w("")
    (outdir / "inv06_screening.md").write_text("\n".join(L))
    return r



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--wait", type=float, default=0.0, metavar="S")
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--rank-out", default=None, help="directory for inv06_screening.json and .md (the ranking); needs a finished sweep")
    ap.add_argument("--rank-only", action="store_true", help="skip the sweep: rank the existing examples/screening.json")
    a = ap.parse_args()
    if a.rank_only:
        write_ranking(json.loads(OUT.read_text()), Path(a.rank_out))
        return
    log_f = open(LOG, "a", buffering=1)

    def log(msg):
        log_f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")

    jobs = build_jobs(a.quick)
    cache_path = Path(a.cache)
    results = load_cache(cache_path)
    todo = [j for j in jobs if job_id(j) not in results]
    log(f"start: {len(jobs)} jobs, {len(todo)} to run, {a.workers} workers")
    t0 = time.perf_counter()
    batch = a.workers * 4
    recent: list = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(cache_path, "a", buffering=1) as cf:
        for i in range(0, len(todo), batch):
            if a.wait:
                wait_for_room(a.wait, log, recent)
            for (jid, res), j in zip(ex.map(worker, todo[i:i + batch]), todo[i:i + batch]):
                results[jid] = res
                recent.append((time.time(), res.get("seconds", 0.0)))
                cf.write(json.dumps({"id": jid, "result": clean(res)}) + "\n")
                log(f"[{len(results)}/{len(jobs)}] {j['stage']:18s} {j['model']} {j['system']:9s} {j['preset']:14s} {lever_of(j):32s} "
                    + (f"ERROR {res['error']}" if "error" in res else f"{res['seconds']:.0f}s"))
    wall = time.perf_counter() - t0
    data = clean(analyse(results, jobs))
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    data["meta"] = {"generated": str(date.today()), "simulator_commit": commit, "quick": a.quick, "jobs": len(jobs), "workers": a.workers,
                    "wall_s": round(wall, 1), "reference_rate_sessions_per_s": REF_RATE, "seed": agentic.SEED,
                    "sessions_per_run": agentic.N_SESSIONS, "idle_gate_saving_assumption": GATE,
                    "idle_gate_range": GATE_RANGE, "parse_failure_assumed": agentic.P_PARSE, "parse_failure_range": P_PARSE_RANGE,
                    "axes": {k: {"job_key": v[0], "values": v[1], "levers": v[2], "label": v[3]} for k, v in AXES.items()},
                    "usd_per_device_hour": agentic.USD_PER_DEVICE_HOUR, "speculative_alpha_assumption": agentic.ALPHA,
                    "method": "rung R4 (simulator, no hardware measured); one-at-a-time and stacked at the reference point, then one "
                              "input moved at a time; gain = relative change against the same scenario's baseline"}
    dest = HERE / "screening_quick.json" if a.quick else OUT
    dest.write_text(json.dumps(data, indent=1, allow_nan=False))
    log(f"wrote {dest}")
    print(f"wrote {dest}")
    if a.rank_out:
        write_ranking(data, Path(a.rank_out))


if __name__ == "__main__":
    main()
