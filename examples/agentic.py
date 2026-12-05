"""The agentic sweep (brief INV-02): agent sessions on three systems, levers off and on, per-task metrics, the
interactivity-against-throughput Pareto curve and trends.

    python examples/agentic.py                    # the full sweep -> examples/agentic.json + PNGs (about 1-2 hours, 2 workers)
    python examples/agentic.py --quick            # a small grid, to test the script (not recorded)
    python examples/agentic.py --plots-only       # redraw the PNGs from examples/agentic.json

Run it only while the machine has room (load under 6 and more than 12 GB free: ``--wait`` polls for that, bounded) and
under ``systemd-run --user --scope -p MemoryMax=8G nice``.

What is simulated. Every point is an agent workload (``--workload agent``: INV-01's `realistic` trace preset, and
``agent-measured``: the same generator driven by INV-03's measured `interactive` statistics) served by two colocated
instances (or one prefill and one decode instance) of one model on one system: H100, B200, or the illustrative SRAM-heavy
ASIC (``sram-asic``, README). An instance of n devices is one bigger device (no tensor-parallel all-reduce cost on any
system, a stated optimism), so devices per instance are 8B: 1 / 1 / 8 and 70B: 4 / 2 / 64 (H100 / B200 / sram-asic; the ASIC
count puts about half of the BF16 weights in SRAM). Baseline: paged KV (16-token blocks, preemption by recompute), prefill-
priority batching, BF16 KV, KV freed at every tool wait, no prefix cache, no speculation, the trace's own mix of structured
and unstructured steps. The levers each change one thing from it and are then stacked.

What is measured at each point (a run of ``N_SESSIONS`` sessions started as a Poisson process):

* per-task metrics (agent_metrics.py): latency split into model / queue / tool time on the critical path, steps and tokens
  per task, energy per task (dynamic + static shared by latency), cost per successful task (an illustrative price per
  device-hour; the parse-failure rate is an ASSUMPTION), at p50 / p95 / p99. ``structured`` is the same run with every
  step treated as a masked tool call (no parse failures): it changes nothing in the simulation, only the retry model.
* tokens/s/user (the median over steps of 1/TPOT) and tokens/s/device (output tokens of the steps that finish in the steady
  window, from the first to the last moment the sessions in progress are at least 80% of their peak, over the window
  and the devices). A run with a window under 20 s uses the whole run (``window`` says which).
* the step SLO attainment (TTFT and TPOT of each model call against the preset's assumed SLOs), mean concurrent sessions,
  the share of task time spent waiting on tools, and each lever's own statistics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from disagg_sim.agent_metrics import P_PARSE, MAX_RETRIES, summarise_tasks, task_table  # noqa: E402
from disagg_sim.hardware import DEVICE_PRESETS, LINKS, LLAMA3_8B, LLAMA3_70B, SRAM_ASIC  # noqa: E402
from disagg_sim.metrics import summarise  # noqa: E402
from disagg_sim.sim import SimConfig, simulate  # noqa: E402
from disagg_sim.speculative import Speculative  # noqa: E402
from disagg_sim.workload import AGENT_WORKLOADS  # noqa: E402

OUT = ROOT / "examples" / "agentic.json"
CACHE = ROOT / "examples" / "agentic_cache.jsonl"
SEED = 1
ALPHA = 0.7                  # speculative acceptance per drafted token: a parameter
# Illustrative prices per device-hour (round numbers; cost scales linearly with them). The ASIC's is an assumption:
# an H100's silicon at 7 nm with one HBM stack instead of six.
USD_PER_DEVICE_HOUR = {"h100": 3.00, "b200": 5.00, "sram-asic": 2.00}
MODELS = {"llama3-8b": LLAMA3_8B, "llama3-70b": LLAMA3_70B}
SYSTEMS = ["h100", "b200", "sram-asic"]
DEVICES_PER_INSTANCE = {("llama3-8b", "h100"): 1, ("llama3-8b", "b200"): 1, ("llama3-8b", "sram-asic"): 8,
                        ("llama3-70b", "h100"): 4, ("llama3-70b", "b200"): 2, ("llama3-70b", "sram-asic"): 64}
PRESETS = ["agent", "agent-measured"]
N_SESSIONS = {"agent": 16, "agent-measured": 24, "agent-public": 16, "agent-timed-public-interactive": 24,
              "agent-timed-public-unattended": 16, "agent-measured-subagent": 16}   # agent-public: brief INV-13, in no sweep before it
SAMPLE_DT = 2.0              # the time series is not used here: keep it small

# levers: key -> (family, label, SimConfig overrides). "structured" is evaluated on every run (see the docstring).
CHUNK = dict(batch_policy="chunked", max_num_batched_tokens=2048)
SPEC = dict(speculative=Speculative("mtp", 3, ALPHA))
LEVERS = {
    "base": ("baseline", "Baseline: paged KV, KV freed at tool waits, no cache", {}),
    "prefix": ("prefix caching", "Prefix caching", dict(prefix_caching=True)),
    "keep": ("tool-wait KV", "Keep KV pinned over tool waits", dict(tool_wait_kv="keep")),
    "swap": ("tool-wait KV", "Swap KV to host over tool waits", dict(tool_wait_kv="swap")),
    "adaptive": ("tool-wait KV", "Adaptive per wait (InferCept-style)", dict(tool_wait_kv="adaptive")),
    "chunked": ("chunked prefill", "Chunked prefill, 2,048-token budget", dict(CHUNK)),
    "spec": ("speculative", f"Speculative, MTP head, gamma 3, alpha {ALPHA}", dict(SPEC)),
    "kv-fp8": ("KV format", "FP8 KV cache", dict(kv_format="fp8")),
    "kv-int4": ("KV format", "INT4 KV cache", dict(kv_format="int4")),
    "lm-head-last": ("prefill LM head", "Skip the LM head on prompt tokens (the engine lever of INV-01)",
                     dict(lm_head_last=True)),
    "disagg": ("disaggregation", "Disaggregated 1P1D (same devices)", dict(mode="disagg", n_prefill=1, n_decode=1)),
    # stacked
    "prefix+keep": ("stack", "Prefix cache + keep", dict(prefix_caching=True, tool_wait_kv="keep")),
    "prefix+swap": ("stack", "Prefix cache + swap", dict(prefix_caching=True, tool_wait_kv="swap")),
    "prefix+adaptive": ("stack", "Prefix cache + adaptive", dict(prefix_caching=True, tool_wait_kv="adaptive")),
    "prefix+adaptive+chunked": ("stack", "+ chunked prefill", dict(prefix_caching=True, tool_wait_kv="adaptive", **CHUNK)),
    "prefix+adaptive+chunked+kv-fp8": ("stack", "+ FP8 KV", dict(prefix_caching=True, tool_wait_kv="adaptive",
                                                                  kv_format="fp8", **CHUNK)),
    "all": ("stack", "+ speculative (all levers)", dict(prefix_caching=True, tool_wait_kv="adaptive", kv_format="fp8",
                                                        **CHUNK, **SPEC)),
    "all-int4": ("stack", "All levers, INT4 KV", dict(prefix_caching=True, tool_wait_kv="adaptive", kv_format="int4",
                                                      **CHUNK, **SPEC)),
    "disagg+prefix": ("stack", "Disaggregated + prefix cache", dict(mode="disagg", n_prefill=1, n_decode=1,
                                                                    prefix_caching=True)),
    "disagg+prefix+kv-fp8": ("stack", "Disaggregated + prefix cache + FP8 KV",
                             dict(mode="disagg", n_prefill=1, n_decode=1, prefix_caching=True, kv_format="fp8")),
}
LEVER_ORDER = list(LEVERS)
PARETO_LEVERS = ["base", "prefix", "prefix+keep", "prefix+adaptive", "prefix+adaptive+chunked+kv-fp8", "all",
                 "disagg+prefix"]
PARETO_LEVERS_MEASURED = ["base", "prefix", "prefix+adaptive", "all"]     # the measured preset's sessions are short: fewer curves
TREND_LEVERS = ["prefix", "prefix+adaptive"]
QUICK_LEVERS = ["base", "prefix", "prefix+adaptive"]


def mean_wait(preset: str) -> float:
    """The mean tool wait of the preset's trace, in seconds (what ``adaptive`` assumes)."""
    waits = [s["tool_wait_ms"] / 1000 for t in AGENT_WORKLOADS[preset].tasks() for s in t["steps"] if s["tool_wait_ms"] > 0]
    return sum(waits) / len(waits)


def make_cfg(model: str, system: str, lever: str, preset: str) -> SimConfig:
    w = AGENT_WORKLOADS[preset]
    base = SimConfig(model=MODELS[model], device=DEVICE_PRESETS[system], devices_per_instance=DEVICES_PER_INSTANCE[(model, system)],
                     mode="colocated", n_colocated=2, kv_policy="paged", max_num_batched_tokens=8192,
                     ttft_slo=w.ttft_slo, tpot_slo=w.tpot_slo, sample_dt=SAMPLE_DT, tool_wait_estimate=mean_wait(preset))
    over = dict(LEVERS[lever][2])
    if over.pop("lm_head_last", False):            # the model's prefill computes the LM head for the last prompt token only
        base = replace(base, model=replace(base.model, prefill_lm_head="last"))
    return replace(base, **over)


def shifted_tasks(preset: str, shared: int | None) -> list[dict]:
    """The preset's trace with its shared system prompt and tool definitions set to ``shared`` tokens (every context
    grows or shrinks by the difference)."""
    tasks = AGENT_WORKLOADS[preset].tasks()
    if shared is None:
        return tasks
    delta = shared - tasks[0]["shared_prefix_tokens"]
    out = []
    for t in tasks:
        t = dict(t)
        t["shared_prefix_tokens"] = t["shared_prefix_tokens"] + delta
        t["steps"] = [dict(s, prefix_reused_tokens=s["prefix_reused_tokens"] + delta) for s in t["steps"]]
        out.append(t)
    return out


def fanned_tasks(tasks: list[dict], fanout: float) -> list[dict]:
    """The trace's sub-agent fan-out scaled: 0 drops every sub-agent task, 2 doubles them (each child is copied under a new task
    id, with the same parent and fork step), 1 is the trace (brief INV-06; nothing changes when the job has no ``fanout``)."""
    if fanout == 1.0:
        return tasks
    kids = [t for t in tasks if t.get("parent") is not None]
    out = [t for t in tasks if t.get("parent") is None]
    top = max(t["task"] for t in tasks) + 1
    for k in range(int(fanout)):
        out += [t if k == 0 else dict(t, task=t["task"] + k * top) for t in kids]
    return out


def screening_cfg(cfg: SimConfig, job: dict) -> SimConfig:
    """Brief INV-06's optional knobs; a job without them is untouched (so every earlier job id and result stands)."""
    if "idle_scale" in job:                                  # static power of the preset x this factor
        cfg = replace(cfg, device=replace(cfg.device, idle_w=cfg.device.idle_w * job["idle_scale"]))
    if "idle_gate" in job:                                   # fraction of static power saved while a device is not stepping
        cfg = replace(cfg, idle_gate_saving=job["idle_gate"])
    if "host_bw_scale" in job:                               # the swap path's bandwidth x this factor (PCIe Gen5 x16 = 1.0)
        cfg = replace(cfg, host_link=replace(cfg.host_link, bandwidth=cfg.host_link.bandwidth * job["host_bw_scale"]))
    if "alpha" in job and cfg.speculative is not None:
        cfg = replace(cfg, speculative=replace(cfg.speculative, alpha=job["alpha"]))
    if "ngram_share" in job and cfg.speculative is not None:      # brief INV-22: the prompt-lookup drafter's context share
        cfg = replace(cfg, speculative=replace(cfg.speculative, ngram_share=job["ngram_share"]))
    if "ngram_curve" in job and cfg.speculative is not None:      # ... the acceptance curve (power or linear)
        cfg = replace(cfg, speculative=replace(cfg.speculative, curve=job["ngram_curve"]))
    if "lookup_cost" in job and cfg.speculative is not None:      # ... and its CPU cost, seconds per context token per row
        cfg = replace(cfg, speculative=replace(cfg.speculative, lookup_s_per_token=job["lookup_cost"]))
    return cfg


def measure(job: dict) -> dict:
    """One simulation and every number recorded for it."""
    t0 = time.perf_counter()
    model, system, lever, preset = job["model"], job["system"], job["lever"], job["preset"]
    w = AGENT_WORKLOADS[preset]
    w = replace(w, wait_scale=job.get("wait_scale", 1.0))
    cfg = make_cfg(model, system, lever, preset)
    if job.get("wait_scale", 1.0) != 1.0:
        cfg = replace(cfg, tool_wait_estimate=cfg.tool_wait_estimate * job["wait_scale"])
    cfg = screening_cfg(cfg, job)
    n = job.get("n", N_SESSIONS[preset])
    reqs = w.generate(job["rate"], n, seed=SEED, tasks=fanned_tasks(shifted_tasks(preset, job.get("shared")),
                                                                    job.get("fanout", 1.0)))
    key = {k: job[k] for k in ("model", "system", "lever", "preset", "rate")}
    try:
        res = simulate(cfg, reqs)
    except ValueError as e:                              # a combination this system cannot hold: recorded, not hidden
        return {**key, "job": job, "error": str(e)}
    m = summarise(res)
    price = USD_PER_DEVICE_HOUR[system]
    kw = dict(usd_per_device_hour=price, seed=SEED)
    tasks_trace = summarise_tasks(res, **kw)
    tasks_masked = summarise_tasks(res, structured_all=True, **kw)
    devices = sum(i.cost.n_devices for i in res.instances)
    lo, hi = steady_window(list(_spans(res)))
    window = "steady"
    if hi - lo < 20.0:
        lo, hi, window = 0.0, res.horizon, "whole run"
    toks = sum(r.output_len for r in reqs if r.finish is not None and lo <= r.finish <= hi)
    tok_dev = toks / (hi - lo) / devices
    tp = [1.0 / r.tpot for r in reqs if r.finish is not None and r.tpot]
    tp.sort()
    rows = task_table(res, **kw)
    # time-average sessions in progress over the window; share of task time spent on tools
    inprog = sum(max(0.0, min(x["_end"], hi) - max(x["_start"], lo)) for x in _spans(res)) / (hi - lo)
    tool_frac = sum(x["tool_s"] for x in rows) / sum(x["latency_no_retry_s"] for x in rows) if rows else math.nan
    kv = [v for row in res.samples for k, v in row.items() if k.endswith(".kv")]
    sched = m.get("scheduler", {})
    out = {**key, "job": job, "window": window, "devices": devices, "sessions": n, "requests": len(reqs),
           "rejected": len(res.rejected), "horizon_s": res.horizon, "usd_per_device_hour": price,
           "tok_s_user_p50": tp[len(tp) // 2] if tp else None, "tok_s_user_p10": tp[len(tp) // 10] if tp else None,
           "tok_s_device": tok_dev, "slo_attainment": m["throughput"]["slo_attainment"],
           "ttft_p50": m["latency_s"]["ttft"]["p50"], "ttft_p99": m["latency_s"]["ttft"]["p99"],
           "tpot_p50": m["latency_s"]["tpot"]["p50"], "tpot_p99": m["latency_s"]["tpot"]["p99"],
           "concurrent_sessions": inprog, "tool_wait_frac": tool_frac,
           "kv_mean_frac": sum(kv) / len(kv) if kv else 0.0, "kv_peak_frac": max(kv) if kv else 0.0,
           "avg_power_w": m["energy"]["avg_power_W"], "j_per_out_tok": m["energy"]["J_per_output_token"],
           "tasks": tasks_trace, "tasks_structured": tasks_masked,
           "scheduler": {k: sched[k] for k in ("preemptions", "recompute_tokens", "computed_prefill_tokens",
                                               "prefix_cache", "tool_wait_kv", "speculative", "swap") if k in sched},
           "seconds": time.perf_counter() - t0}
    if job.get("p_axis"):                                # brief INV-06: the parse-failure probability is an assumption: sweep it
        out["tasks_p"] = {str(p): summarise_tasks(res, p_parse=p, **kw) for p in job["p_axis"]}
    return out


def steady_window(spans: list[dict]) -> tuple[float, float]:
    """From the first to the last moment the number of sessions in progress is at least 80% of its peak."""
    ev = sorted([(x["_start"], 1) for x in spans] + [(x["_end"], -1) for x in spans])
    n, levels = 0, []
    for t, d in ev:
        n += d
        levels.append((t, n))
    peak = max(n for _, n in levels)
    hot = [t for t, n in levels if n >= 0.8 * peak]
    return (hot[0], hot[-1]) if hot else (0.0, 0.0)


def _spans(res):
    by_task = {}
    for r in res.requests:
        if r.task is not None and r.finish is not None:
            by_task.setdefault(r.task, []).append(r)
    for rs in by_task.values():
        yield {"_start": min(r.arrival for r in rs if r.agent == 0 and r.step == 0), "_end": max(r.finish for r in rs)}


# ── jobs, the cache and the resource gate ────────────────────────────────
def job_id(job: dict) -> str:
    return hashlib.sha1(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]


def load_cache(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                out[d["id"]] = d["result"]
    return out


def own_load(recent: list) -> float:
    """This script's own contribution to the 1-minute load average: the busy seconds of its jobs that finished in the last
    minute, over 60 (the load average lags, so right after a batch it still counts the batch)."""
    now = time.time()
    return sum(min(sec, 60.0 - (now - done)) for done, sec in recent if now - done < 60.0) / 60.0


def wait_for_room(max_wait_s: float, log, recent: list | None = None) -> None:
    """Poll (every 30 s, up to ``max_wait_s``) until the load average, less this script's own share of it, is under 6 and
    more than 12 GB is free."""
    t0 = time.time()
    while True:
        load = os.getloadavg()[0] - own_load(recent or [])
        free = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable:")) / 1e6
        if load < 6 and free > 12:
            return
        if time.time() - t0 > max_wait_s:
            raise SystemExit(f"gave up waiting for room (load {load:.1f}, {free:.0f} GB free)")
        log(f"waiting: load {load:.1f}, {free:.0f} GB free")
        time.sleep(30)


RATES = [0.01, 0.03, 0.1, 0.3, 1.0]          # session arrival rates of the interactivity sweep (sessions/s)
PARETO_N = {"agent": 40, "agent-measured": 60, "agent-public": 40, "agent-timed-public-interactive": 60,
            "agent-timed-public-unattended": 40, "agent-measured-subagent": 40}
REF_RATE = 0.1
WAIT_SCALES = [0.25, 0.5, 1.0, 2.0, 4.0]
SHARED = [1000, 6000, 16000, 32000, 48000]


def build_jobs(quick: bool) -> list[dict]:
    jobs = []
    models = ["llama3-8b"] if quick else list(MODELS)
    systems = ["h100", "sram-asic"] if quick else SYSTEMS
    presets = ["agent"] if quick else PRESETS
    for model in models:
        for system in systems:
            for preset in presets:
                for lever in (QUICK_LEVERS if quick else LEVER_ORDER):
                    jobs.append(dict(model=model, system=system, lever=lever, preset=preset, rate=REF_RATE,
                                     n=N_SESSIONS[preset] if not quick else 8, stage="levers"))
                for lever in (["base", "prefix+adaptive"] if quick else
                              PARETO_LEVERS if preset == "agent" else PARETO_LEVERS_MEASURED):
                    for rate in ([0.03, 1.0] if quick else RATES):
                        jobs.append(dict(model=model, system=system, lever=lever, preset=preset, rate=rate,
                                         n=PARETO_N[preset] if not quick else 8, stage="pareto"))
        if quick:
            continue
        for system in systems:
            for lever in TREND_LEVERS:
                for ws in WAIT_SCALES:
                    jobs.append(dict(model=model, system=system, lever=lever, preset="agent", rate=REF_RATE,
                                     n=N_SESSIONS["agent"], wait_scale=ws, stage="trend-wait"))
                for sh in SHARED:
                    jobs.append(dict(model=model, system=system, lever=lever, preset="agent", rate=REF_RATE,
                                     n=N_SESSIONS["agent"], shared=sh, stage="trend-prefix"))
    return jobs


def worker(job: dict) -> tuple[str, dict]:
    return job_id(job), measure(job)


def clean(x):
    """NaN and infinity -> None, so the JSON is strict."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def frontier(points: list[dict]) -> list[bool]:
    """Non-dominated in (tokens/s/user, tokens/s/device), both larger is better."""
    out = []
    for i, p in enumerate(points):
        out.append(not any(q["tok_s_user_p50"] >= p["tok_s_user_p50"] and q["tok_s_device"] >= p["tok_s_device"]
                           and (q["tok_s_user_p50"] > p["tok_s_user_p50"] or q["tok_s_device"] > p["tok_s_device"])
                           for j, q in enumerate(points) if j != i))
    return out


KEYS = ("latency_s", "model_s", "queue_s", "tool_s", "steps", "path_steps", "tokens_in", "tokens_out", "energy_j", "usd")


def compact(r: dict) -> dict:
    """What the lever table keeps of a run."""
    if "error" in r:
        return {k: r[k] for k in ("model", "system", "lever", "preset", "rate", "error")}
    out = {k: r[k] for k in ("model", "system", "lever", "preset", "rate", "window", "devices", "sessions", "requests",
                             "rejected", "horizon_s", "tok_s_user_p50", "tok_s_user_p10", "tok_s_device",
                             "slo_attainment", "ttft_p50", "ttft_p99", "tpot_p50", "tpot_p99", "concurrent_sessions",
                             "tool_wait_frac", "kv_mean_frac", "kv_peak_frac", "avg_power_w", "j_per_out_tok",
                             "scheduler", "usd_per_device_hour")}
    for tag, key in (("trace", "tasks"), ("structured", "tasks_structured")):
        t = r[key]
        out[tag] = {k: t[k] for k in KEYS} | {k: t[k] for k in ("tasks", "tasks_succeeded", "success_rate",
                                                                 "usd_per_successful_task", "j_per_successful_task",
                                                                 "energy_split_j")}
    return out


def assemble(results: dict, jobs: list[dict], quick: bool, wall: float, workers: int) -> dict:
    by_stage: dict = {}
    for j in jobs:
        r = results.get(job_id(j))
        if r is None:
            continue
        by_stage.setdefault(j["stage"], []).append((j, r))
    lever_rows = [compact(r) for j, r in by_stage.get("levers", [])]

    def row(model, system, preset, lever):
        return next((x for x in lever_rows if (x["model"], x["system"], x["preset"], x["lever"]) ==
                     (model, system, preset, lever) and "error" not in x), None)

    effects = {}
    for x in lever_rows:
        if "error" in x:
            continue
        b = row(x["model"], x["system"], x["preset"], "base")
        if b is None or x["lever"] == "base":
            continue
        d = {}
        for tag in ("trace", "structured"):
            for k, f in (("latency_p50", lambda t: t["latency_s"]["p50"]), ("latency_p99", lambda t: t["latency_s"]["p99"]),
                         ("model_p50", lambda t: t["model_s"]["p50"]), ("energy_p50", lambda t: t["energy_j"]["p50"]),
                         ("usd_per_success", lambda t: t["usd_per_successful_task"])):
                u, v = f(x[tag]), f(b["trace"])
                d[f"{tag}.{k}"] = (u - v) / v if u is not None and v else None
        for k in ("tok_s_user_p50", "tok_s_device", "ttft_p99", "slo_attainment"):
            u, v = x[k], b[k]
            d[k] = (u - v) / v if u is not None and v else None
        effects.setdefault(f"{x['model']}|{x['system']}|{x['preset']}", {})[x["lever"]] = d
    pareto = {}
    for j, r in by_stage.get("pareto", []):
        pareto.setdefault(f"{j['model']}|{j['system']}|{j['preset']}", []).append(r)
    pareto_out = {}
    for k, rs in pareto.items():
        ok = [r for r in rs if "error" not in r]
        flags = frontier(ok)
        pareto_out[k] = [dict(compact(r), pareto=f) for r, f in zip(ok, flags)]
    trends = {"tool_wait": [], "shared_prefix": []}
    for j, r in by_stage.get("trend-wait", []):
        if "error" not in r:
            trends["tool_wait"].append(dict(compact(r), wait_scale=j["wait_scale"]))
    for j, r in by_stage.get("trend-prefix", []):
        if "error" not in r:
            trends["shared_prefix"].append(dict(compact(r), shared_prefix_tokens=j["shared"]))
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "src"], capture_output=True,
                                text=True).stdout.strip())
    return {
        "meta": {"generated": str(date.today()), "simulator_commit": commit + ("+dirty" if dirty else ""),
                 "seed": SEED, "reference_rate_sessions_per_s": REF_RATE, "sessions_per_run": N_SESSIONS,
                 "pareto_rates": RATES, "pareto_sessions_per_run": PARETO_N, "wait_scales": WAIT_SCALES,
                 "shared_prefix_tokens": SHARED, "parse_failure_probability_assumption": P_PARSE,
                 "max_retries_assumption": MAX_RETRIES, "speculative_alpha_assumption": ALPHA,
                 "usd_per_device_hour": USD_PER_DEVICE_HOUR, "devices_per_instance": {f"{m}|{s}": n for (m, s), n in
                                                                                       DEVICES_PER_INSTANCE.items()},
                 "instances": "2 colocated, or 1 prefill + 1 decode", "machine": f"{platform.machine()} / Python {platform.python_version()}",
                 "workers": workers, "wall_s": round(wall, 1), "quick": quick,
                 "notes": ["Every system's numbers are from roofline cost models with illustrative efficiencies and power "
                           "coefficients; sram-asic is an illustrative device, not a product (README).",
                           "An instance of n devices is one bigger device: no tensor-parallel cost on any system.",
                           "Retries and the parse-failure rate are an assumption added after the simulation: they do not "
                           "queue behind other work.",
                           "The measured preset is one author's sessions on one provider; the realistic preset's lengths, "
                           "waits and fan-out are assumptions (INV-01).",
                           "Prices per device-hour are illustrative; the ASIC's is an assumption."]},
        "systems": {s: {"name": DEVICE_PRESETS[s].name, "bf16_tflops": DEVICE_PRESETS[s].peak_flops / 1e12,
                        "hbm_tb_s": DEVICE_PRESETS[s].mem_bw / 1e12, "mem_gb": DEVICE_PRESETS[s].mem_capacity / 1e9,
                        "sram_gib": DEVICE_PRESETS[s].sram_bytes / 2 ** 30, "sram_tb_s": DEVICE_PRESETS[s].sram_bw / 1e12,
                        "tdp_w": DEVICE_PRESETS[s].tdp_w, "idle_w": DEVICE_PRESETS[s].idle_w,
                        "usd_per_device_hour": USD_PER_DEVICE_HOUR[s]} for s in SYSTEMS},
        "presets": {k: {"label": w.label, "trace_file": w.trace_file, "ttft_slo": w.ttft_slo, "tpot_slo": w.tpot_slo,
                        "rationale": w.rationale, "mean_tool_wait_s": mean_wait(k)} for k, w in AGENT_WORKLOADS.items()},
        "levers": {k: {"family": f, "label": lab} for k, (f, lab, _) in LEVERS.items()},
        "lever_table": lever_rows, "effects": effects, "pareto": pareto_out, "trends": trends,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="a small grid to test the script; writes agentic_quick.json")
    ap.add_argument("--wait", type=float, default=0.0, metavar="S",
                    help="poll up to S seconds for load < 6 and > 12 GB free before starting (and before each batch)")
    ap.add_argument("--plots-only", action="store_true")
    ap.add_argument("--log", default=str(ROOT / "examples" / "agentic.log"))
    ap.add_argument("--cache", default=str(CACHE))
    a = ap.parse_args()
    log_f = open(a.log, "a", buffering=1)

    def log(msg):
        log_f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")

    dest = OUT.with_name("agentic_quick.json") if a.quick else OUT
    if a.plots_only:
        plots(json.loads(dest.read_text()), dest.parent)
        return
    jobs = build_jobs(a.quick)
    cache_path = Path(a.cache)
    results = load_cache(cache_path)
    todo = [j for j in jobs if job_id(j) not in results]
    t0 = time.perf_counter()
    log(f"start: {len(jobs)} jobs, {len(todo)} to run, {a.workers} workers")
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
                log(f"[{len(results)}/{len(jobs)}] {j['stage']:12s} {j['model']} {j['system']:9s} {j['preset']:14s} "
                    f"{j['lever']:32s} rate {j['rate']} " + (f"ERROR {res['error']}" if "error" in res else
                                                            f"{res['seconds']:.0f}s conc {res['concurrent_sessions']:.1f}"))
    data = clean(assemble(results, jobs, a.quick, time.perf_counter() - t0, a.workers))
    dest.write_text(json.dumps(data, indent=1, allow_nan=False))
    log(f"wrote {dest}")
    print(f"wrote {dest}")


# ── charts (matplotlib; run with the system Python: ``python3 examples/agentic.py --plots-only``) ──
COLOURS = {"base": "#7a7a7a", "prefix": "#0072B2", "prefix+keep": "#56B4E9", "prefix+adaptive": "#009E73",
           "prefix+adaptive+chunked+kv-fp8": "#E69F00", "all": "#D55E00", "disagg+prefix": "#CC79A7"}
SYS_COLOURS = {"h100": "#0072B2", "b200": "#009E73", "sram-asic": "#D55E00"}


def plots(data: dict, outdir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25})
    systems = list(data["systems"])
    # 1. interactivity against throughput, per model and preset: one panel per system, a curve per lever
    for model in MODELS:
        for preset in PRESETS:
            fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=False)
            have = False
            for ax, system in zip(axes, systems):
                pts = data["pareto"].get(f"{model}|{system}|{preset}", [])
                for lever in PARETO_LEVERS:
                    ps = sorted((p for p in pts if p["lever"] == lever), key=lambda p: p["rate"])
                    if not ps:
                        continue
                    have = True
                    ax.plot([p["tok_s_user_p50"] for p in ps], [p["tok_s_device"] for p in ps], "-o", ms=3, lw=1.2,
                            color=COLOURS[lever], label=lever)
                    front = [p for p in ps if p["pareto"]]
                    ax.plot([p["tok_s_user_p50"] for p in front], [p["tok_s_device"] for p in front], "o", ms=7, mfc="none",
                            color=COLOURS[lever])
                ax.set_title(f"{data['systems'][system]['name']}", fontsize=9)
                ax.set_xlabel("tokens/s/user (median 1/TPOT)")
                ax.set_ylabel("tokens/s/device")
            if not have:
                plt.close(fig)
                continue
            h, lab = axes[0].get_legend_handles_labels()
            fig.legend(h, lab, loc="lower center", ncol=len(lab), fontsize=7.5, frameon=False)
            fig.suptitle(f"{model}, {preset}: each curve is a lever stack over offered load "
                         f"({', '.join(str(r) for r in data['meta']['pareto_rates'])} sessions/s); rings mark the "
                         f"Pareto frontier of the panel", fontsize=9)
            fig.tight_layout(rect=(0, 0.07, 1, 0.96))
            fig.savefig(outdir / f"agentic_pareto_{model}_{preset}.png")
            plt.close(fig)
    # 2. lever effects on the per-task metrics
    for preset in PRESETS:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey="row")
        any_ = False
        for r, model in enumerate(MODELS):
            for c, (metric, title) in enumerate((("trace.latency_p50", "task latency p50"),
                                                 ("trace.energy_p50", "energy per task p50"),
                                                 ("trace.usd_per_success", "cost per successful task"))):
                ax = axes[r][c] if c < 3 else None
                width = 0.27
                levers = [l for l in LEVER_ORDER if l != "base"]
                for k, system in enumerate(systems):
                    eff = data["effects"].get(f"{model}|{system}|{preset}", {})
                    ys = [(eff.get(l, {}).get(metric) or 0) * 100 for l in levers]
                    any_ = any_ or any(eff.values())
                    ax.bar([i + (k - 1) * width for i in range(len(levers))], ys, width, color=SYS_COLOURS[system],
                           label=data["systems"][system]["name"] if (r == 0 and c == 0) else None)
                ax.set_xticks(range(len(levers)))
                ax.set_xticklabels(levers, rotation=75, ha="right", fontsize=6.5)
                ax.axhline(0, color="k", lw=0.6)
                ax.set_title(f"{model}: {title}", fontsize=9)
                ax.set_ylabel("% change from the baseline")
        if not any_:
            plt.close(fig)
            continue
        axes[0][0].legend(fontsize=7)
        fig.suptitle(f"{preset}: each lever's change from the baseline (KV freed at every wait, no cache), same offered load",
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(outdir / f"agentic_levers_{preset}.png")
        plt.close(fig)
    # 3. trends: tool-wait fraction, shared-prefix length, concurrent sessions
    def trend_fig(name, xs_of, rows_of, xlabel, title, log_x=False):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        any_ = False
        for r, (metric, label) in enumerate((("latency", "task latency p50, s"), ("usd", "cost per successful task, $"))):
            for c, model in enumerate(MODELS):
                ax = axes[r][c]
                for system in systems:
                    for lever, ls in (("prefix", "--"), ("prefix+adaptive", "-")):
                        rows = [p for p in rows_of() if p["model"] == model and p["system"] == system and p["lever"] == lever]
                        rows.sort(key=xs_of)
                        if not rows:
                            continue
                        any_ = True
                        ys = [p["trace"]["latency_s"]["p50"] if metric == "latency" else p["trace"]["usd_per_successful_task"]
                              for p in rows]
                        ax.plot([xs_of(p) for p in rows], ys, ls, marker="o", ms=3, color=SYS_COLOURS[system],
                                label=f"{system}, {lever}")
                ax.set_xlabel(xlabel)
                ax.set_ylabel(label)
                ax.set_title(model, fontsize=9)
                if log_x:
                    ax.set_xscale("log")
        # third column: tokens/s/device against the same x
        for c, model in enumerate(MODELS):
            pass
        if not any_:
            plt.close(fig)
            return
        for r in range(2):
            axes[r][2].axis("off")
        h, l = axes[0][0].get_legend_handles_labels()
        axes[0][2].legend(h, l, fontsize=7, loc="center")
        fig.suptitle(title, fontsize=9)
        fig.tight_layout()
        fig.savefig(outdir / name)
        plt.close(fig)

    trend_fig("agentic_trend_toolwait.png", lambda p: p["tool_wait_frac"], lambda: data["trends"]["tool_wait"],
              "share of task time waiting on tools", "Trend with the tool-wait fraction (the trace's waits scaled by "
              + ", ".join(str(x) for x in data["meta"]["wait_scales"]) + "), 8B and 70B at the reference load")
    trend_fig("agentic_trend_sharedprefix.png", lambda p: p["shared_prefix_tokens"], lambda: data["trends"]["shared_prefix"],
              "shared system prompt + tools, tokens", "Trend with the shared-prefix length at the reference load", log_x=True)
    pts = [p for k, v in data["pareto"].items() for p in v if p["preset"] == "agent" and p["lever"] in TREND_LEVERS]
    trend_fig("agentic_trend_sessions.png", lambda p: p["concurrent_sessions"], lambda: pts,
              "mean concurrent sessions", "Trend with the number of concurrent sessions (offered load 0.01 to 1 sessions/s)")


if __name__ == "__main__":
    main()
