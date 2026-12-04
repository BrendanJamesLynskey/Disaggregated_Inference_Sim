"""The tool-calling screen (brief INV-09): each tool-calling lever alone and stacked on the INV-06 best software stack, on the
two agent workloads, two model sizes and two systems, with the sensitivity of the tool inputs and the latency decomposition.

    python examples/tool_screen.py --quick                 # a small grid, to test the script (not recorded)
    python examples/tool_screen.py --out DIR               # the sweep -> DIR/inv09_tool_calling.json and .md  (~15-30 min, 2 workers)

Run it only while the machine has room (load under 6 and more than 12 GB free) and under
``systemd-run --user --scope -p MemoryMax=8G nice``.

Method. Rung R4 (the system-level simulator; nothing measured on hardware). Each point is ``agentic.py``'s run (two colocated
instances of one model on one system; per-task metrics at p50 and p95; energy and cost per successful task) with the workload's
recorded tool waits REPLACED by ``toolcalls.ToolModel`` events drawn from INV-09 Task 1's fitted ``tool_calls`` block of the
author's own interactive coding sessions (calls per step, call tokens, a duration per call by category). Two baselines:
``serial``: a step's calls run one after another (the wait is the sum); ``parallel``: the wait is the longest call (what the
traces recorded). Gains are against the baseline of the same cell and stack: ``serial`` for the parallel-calls lever,
``parallel`` for every other lever (so none of them is credited with what parallel calls already give), positive better.
The stack is either the bare baseline (``base``: paged KV, KV freed at tool waits) or INV-06's best software stack (``all``:
prefix cache, adaptive tool-wait KV, chunked prefill, FP8 KV, speculative decoding); levers "alone" are on ``base``, "stacked"
on ``all``. Cells: Llama-3-8B and 70B x H100 and the illustrative SRAM ASIC x the two agent workloads. The reference seeds are
1 and 2 (gains are averaged over them); sensitivity points use seed 1.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agentic  # noqa: E402
from agentic import DEVICES_PER_INSTANCE, MODELS, N_SESSIONS, REF_RATE, USD_PER_DEVICE_HOUR, clean, make_cfg  # noqa: E402
from disagg_sim.agent_metrics import summarise_tasks  # noqa: E402
from disagg_sim.hardware import DEVICE_PRESETS  # noqa: E402
from disagg_sim.sim import simulate  # noqa: E402
from disagg_sim.toolcalls import PARTS, ToolModel, decompose, load_fit  # noqa: E402
from disagg_sim.workload import AGENT_WORKLOADS  # noqa: E402

SYSTEMS = ["h100", "sram-asic"]
PRESETS = ["agent", "agent-measured"]
FIT_CLASS = "interactive"
SEEDS = (1, 2)
RESULT_CAP = 2000            # tokens; a workload change (ASSUMPTION: round number)
RESULT_RATIO = 0.5           # (ASSUMPTION)
HOSTS = (0.001, 0.005, 0.02)  # host round trip per call, seconds (ASSUMPTIONS: 1, 5, 20 ms)
JUMP_HI = 0.5                # a hypothetical jumpable share of a call (measured: see the fit); ASSUMPTION

# lever -> (ToolModel fields, SimConfig fields, baseline name). The stack is added by the job.
LEVERS = {
    "serial": ({"parallel": False}, {}, None),
    "parallel": ({"parallel": True}, {}, None),
    "parallel-calls": ({"parallel": True}, {}, "serial"),
    "early-dispatch": ({"parallel": True}, {"early_dispatch": True}, "parallel"),
    "early-dispatch+partial50": ({"parallel": True, "partial_frac": 0.5}, {"early_dispatch": True}, "parallel"),
    "jump-forward": ({"parallel": True, "jump_forward": True}, {}, "parallel"),
    "jump-forward-50pct": ({"parallel": True, "jump_forward": True, "jumpable_share": JUMP_HI}, {}, "parallel"),
    "result-cap": ({"parallel": True, "result_cap": RESULT_CAP}, {}, "parallel"),
    "result-ratio": ({"parallel": True, "result_ratio": RESULT_RATIO}, {}, "parallel"),
    "chunked-prefill": ({"parallel": True}, {"batch_policy": "chunked", "max_num_batched_tokens": 2048}, "parallel"),
    "resume-priority": ({"parallel": True}, {"resume_priority": True}, "parallel"),
    "wait-hint": ({"parallel": True}, {"tool_wait_hint": True}, "parallel"),
    "host-1ms": ({"parallel": True}, {"tool_host_s": HOSTS[0]}, "parallel"),
    "host-5ms": ({"parallel": True}, {"tool_host_s": HOSTS[1]}, "parallel"),
    "host-20ms": ({"parallel": True}, {"tool_host_s": HOSTS[2]}, "parallel"),
    "system-levers": ({"parallel": True, "jump_forward": True},
                      {"early_dispatch": True, "resume_priority": True, "tool_wait_hint": True}, "parallel"),
    "system-levers+cap": ({"parallel": True, "jump_forward": True, "result_cap": RESULT_CAP},
                          {"early_dispatch": True, "resume_priority": True, "tool_wait_hint": True}, "parallel"),
    "all-tool-levers": ({"parallel": True, "jump_forward": True},
                        {"early_dispatch": True, "resume_priority": True, "tool_wait_hint": True}, "serial"),
}
ALONE = ["parallel-calls", "early-dispatch", "early-dispatch+partial50", "jump-forward", "jump-forward-50pct", "result-cap",
         "result-ratio", "chunked-prefill", "host-1ms", "host-5ms", "host-20ms", "system-levers", "system-levers+cap", "all-tool-levers"]
STACKED = [l for l in ALONE if l != "chunked-prefill"] + ["resume-priority", "wait-hint"]       # chunked is in ``all``
AXES = {                     # axis -> (job key, values, levers re-run on the ``all`` stack, label)
    "tool_duration": ("wait_scale", [0.25, 4.0], ["parallel-calls", "early-dispatch", "all-tool-levers"], "every tool duration x"),
    "parallel_share": ("multi_share", [0.02, 0.5], ["parallel-calls", "early-dispatch", "all-tool-levers"],
                       "share of tool steps issuing more than one call (fit: see the stats file)"),
    "jumpable_share": ("jumpable_share", [0.03, 0.17], ["jump-forward", "all-tool-levers"],
                       "jumpable share of a call's tokens (measured 3.7% by characters, 17% upper bound counting wrapper tokens)"),
}
STACKS = {"base": "base", "all": "all"}
METRICS = {"latency_p50": lambda t: t["latency_s"]["p50"], "latency_p95": lambda t: t["latency_s"]["p95"],
           "energy_per_task": lambda t: t["j_per_successful_task"], "cost_per_task": lambda t: t["usd_per_successful_task"]}


def build_jobs(quick: bool) -> list[dict]:
    jobs = []
    models = ["llama3-8b"] if quick else list(MODELS)
    systems = ["h100"] if quick else SYSTEMS
    presets = ["agent-measured"] if quick else PRESETS
    seeds = SEEDS[:1] if quick else SEEDS
    n = lambda p: 6 if quick else N_SESSIONS[p]  # noqa: E731
    for m in models:
        for s in systems:
            for p in presets:
                def add(stack, lever, seed, **extra):
                    jobs.append(dict(model=m, system=s, preset=p, stack=stack, lever=lever, seed=seed, n=n(p), **extra))
                for stack, levs in (("base", ALONE), ("all", STACKED)):
                    for seed in seeds:
                        for l in ["serial", "parallel"] + levs:
                            add(stack, l, seed)
                if quick:
                    continue
                for axis, (key, vals, levs, _) in AXES.items():
                    for v in vals:
                        for l in ["serial", "parallel"] + levs:
                            add("all", l, SEEDS[0], **{key: v})
    seen, out = set(), []
    for j in jobs:
        k = json.dumps(j, sort_keys=True)
        if k not in seen:
            seen.add(k)
            out.append(j)
    return out


def measure(job: dict) -> dict:
    t0 = time.perf_counter()
    m, s, p, stack, lever = job["model"], job["system"], job["preset"], job["stack"], job["lever"]
    tkw, ckw, _ = LEVERS[lever]
    tkw = dict(tkw)
    for k in ("multi_share", "jumpable_share"):
        if k in job:
            tkw[k] = job[k]
    tm = ToolModel(fit=load_fit(FIT_CLASS), **tkw)
    w = replace(AGENT_WORKLOADS[p], tools=tm, wait_scale=job.get("wait_scale", 1.0))
    cfg = make_cfg(m, s, "all" if stack == "all" else "base", p)
    cfg = replace(cfg, **ckw)
    key = {k: job[k] for k in ("model", "system", "preset", "stack", "lever", "seed")}
    try:
        res = simulate(cfg, w.generate(REF_RATE, job["n"], seed=job["seed"]))
    except ValueError as e:
        return {**key, "job": job, "error": str(e)}
    price = USD_PER_DEVICE_HOUR[s]
    t = summarise_tasks(res, usd_per_device_hour=price, seed=job["seed"])
    out = {**key, "job": job, "rejected": len(res.rejected), "decomposition": decompose(res), "seconds": time.perf_counter() - t0}
    out.update({k: f(t) for k, f in METRICS.items()})
    out["success_rate"] = t["success_rate"]
    out["tool_calls_per_step"] = sum(r.n_calls for r in res.requests) / max(1, sum(1 for r in res.requests if r.n_calls))
    return out


def jid(job: dict) -> str:
    return json.dumps(job, sort_keys=True)


def worker(job: dict):
    return jid(job), measure(job)


# ───────────────────────────────────────────── analysis ──
def gain(x, b):
    return None if x is None or b is None or not b or not math.isfinite(x) or not math.isfinite(b) else (b - x) / b


def analyse(results: dict, jobs: list[dict]) -> dict:
    by = {}
    for j in jobs:
        r = results.get(jid(j))
        if r is None or "error" in r:
            continue
        extra = tuple(sorted((k, j[k]) for k in ("wait_scale", "multi_share", "jumpable_share") if k in j))
        by[(j["model"], j["system"], j["preset"], j["stack"], j["lever"], j["seed"], extra)] = r
    cells = sorted({(j["model"], j["system"], j["preset"]) for j in jobs})
    scen = sorted({tuple(sorted((k, j[k]) for k in ("wait_scale", "multi_share", "jumpable_share") if k in j)) for j in jobs})

    def cell_gain(cell, stack, lever, extra, seeds, metric):
        base = LEVERS[lever][2]
        gs = []
        for sd in seeds:
            x = by.get((*cell, stack, lever, sd, extra))
            b = by.get((*cell, stack, base, sd, extra))
            if x and b:
                g = gain(x[metric], b[metric])
                if g is not None:
                    gs.append(g)
        return sum(gs) / len(gs) if gs else None

    out = {"levers": {}, "decomposition": {}, "baselines": {}}
    for stack in STACKS:
        levs = ALONE if stack == "base" else STACKED
        for lever in levs:
            row = {"baseline": LEVERS[lever][2], "metrics": {}}
            for metric in METRICS:
                per = [cell_gain(c, stack, lever, (), SEEDS, metric) for c in cells]
                per = [g for g in per if g is not None]
                if not per:
                    continue
                sens = []
                if stack == "all":
                    for extra in scen:
                        if not extra:
                            continue
                        for c in cells:
                            g = cell_gain(c, stack, lever, extra, SEEDS[:1], metric)
                            if g is not None:
                                sens.append((dict(extra), g))
                allg = per + [g for _, g in sens]
                row["metrics"][metric] = {
                    "median": statistics.median(per), "min": min(per), "max": max(per), "cells": len(per),
                    "robust_positive": all(g > 0.005 for g in allg), "robust_negative": all(g < -0.005 for g in allg),
                    "no_effect": all(abs(g) <= 0.005 for g in allg),
                    "sensitivity": {json.dumps(e): None for e in []}}
                by_axis = {}
                for e, g in sens:
                    by_axis.setdefault(json.dumps(e, sort_keys=True), []).append(g)
                row["metrics"][metric]["sensitivity"] = {k: {"median": statistics.median(v), "min": min(v), "max": max(v)}
                                                         for k, v in by_axis.items()}
            out["levers"][f"{stack}:{lever}"] = row
    # decomposition: baselines and levers at the reference point, mean over cells and seeds
    for stack in STACKS:
        for lever in ["serial", "parallel", "early-dispatch", "jump-forward", "result-cap", "host-5ms", "all-tool-levers",
                      "system-levers+cap"]:
            ds = [by[(*c, stack, lever, sd, ())]["decomposition"] for c in cells for sd in SEEDS if (*c, stack, lever, sd, ()) in by]
            if ds:
                out["decomposition"][f"{stack}:{lever}"] = {k: statistics.mean(d[k] for d in ds) for k in PARTS + ("latency",)}
    for stack in STACKS:
        for lever in ("serial", "parallel"):
            vs = [r for k, r in by.items() if k[3] == stack and k[4] == lever and k[6] == ()]
            out["baselines"][f"{stack}:{lever}"] = {
                m: statistics.median(r[m] for r in vs if r.get(m) is not None) for m in METRICS} if vs else {}
    return out


def pct(x):
    return "n/a" if x is None else f"{x * 100:+.0f}%"


def table(data: dict, stack: str) -> list[str]:
    lines = ["| Lever | vs | Latency p50 | Latency p95 | Energy per task | Cost per task | Robust (all four metrics, all sensitivity points) |",
             "|---|---|---|---|---|---|---|"]
    for key, row in data["levers"].items():
        st, lever = key.split(":", 1)
        if st != stack:
            continue
        m = row["metrics"]
        if not m:
            continue
        cellp = lambda k: f"{pct(m[k]['median'])} [{pct(m[k]['min'])}, {pct(m[k]['max'])}]" if k in m else "n/a"  # noqa: E731
        ok = all(x["robust_positive"] for x in m.values())
        neg = all(x["robust_negative"] for x in m.values())
        none = all(x["no_effect"] for x in m.values())
        rob = "yes, better" if ok else "yes, worse" if neg else "no effect (within 0.5%)" if none else "no (sign changes or under 0.5% somewhere)"
        lines.append(f"| `{lever}` | {row['baseline'] or '(baseline)'} | {cellp('latency_p50')} | {cellp('latency_p95')} | "
                     f"{cellp('energy_per_task')} | {cellp('cost_per_task')} | {rob} |")
    return lines


def write(data: dict, outdir: Path, wall: float, njobs: int) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "inv09_tool_calling.json").write_text(json.dumps(clean(data), indent=1, sort_keys=True) + "\n")
    L = ["# INV-09 tool-calling screen (generated by examples/tool_screen.py)", "",
         f"Rung R4 (system-level simulator, nothing measured on hardware). {njobs} runs, {wall / 60:.0f} minutes. Method in the "
         "script's docstring; the fitted tool-call inputs are `inv09_tool_call_stats.json` (author's own interactive coding sessions).", ""]
    for stack, title in (("base", "Each lever alone (bare baseline: paged KV, KV freed at tool waits)"),
                         ("all", "Each lever stacked on the INV-06 best software stack (`all`)")):
        L += [f"## {title}", "", "Gain on the baseline named in the second column, median [min, max] over the 8 cells "
              "(2 models x 2 systems x 2 workloads), positive better.", ""] + table(data, stack) + [""]
    L += ["## Latency decomposition (mean seconds per task on the critical path, mean over 8 cells and 2 seeds)", "",
          "| Configuration | " + " | ".join(PARTS) + " | total |", "|---|" + "---|" * (len(PARTS) + 1)]
    for k, d in data["decomposition"].items():
        L.append(f"| `{k}` | " + " | ".join(f"{d[p]:.1f}" for p in PARTS) + f" | {d['latency']:.1f} |")
    (outdir / "inv09_tool_calling_tables.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(HERE / "tool_screen_out"))
    ap.add_argument("--cache", default=str(HERE / "tool_screen_cache.jsonl"))
    args = ap.parse_args()
    jobs = build_jobs(args.quick)
    cache = Path(args.cache)
    results = {}
    if cache.exists() and not args.quick:
        for l in cache.read_text().splitlines():
            if l.strip():
                d = json.loads(l)
                results[d["id"]] = d["result"]
    todo = [j for j in jobs if jid(j) not in results]
    print(f"{len(jobs)} jobs, {len(todo)} to run", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as ex, open(cache, "a") if not args.quick else open("/dev/null", "a") as cf:
        for i, (k, r) in enumerate(ex.map(worker, todo, chunksize=1)):
            results[k] = r
            cf.write(json.dumps({"id": k, "result": clean(r)}) + "\n")
            cf.flush()
            if i % 50 == 0:
                print(i, len(todo), f"{time.perf_counter() - t0:.0f}s", flush=True)
    data = analyse(results, jobs)
    write(data, Path(args.out), time.perf_counter() - t0, len(jobs))


if __name__ == "__main__":
    main()
