"""Brief INV-22 (2026-12-05): the speculative lever with two drafters, on the INV-06 cells.

    python examples/ngram_drafter.py [--workers 2] [--out examples/ngram_drafter.json]

Drafters. ``head``: INV-06's lever (one extra layer of the target as the draft, gamma 3, acceptance 0.7 per drafted token), which
costs compute and weights. ``lookup``: prompt lookup (an n-gram match in the request's own context; vLLM's ``ngram`` method),
gamma 4 as in the first L4 run, no draft compute, a CPU search of ``lookup_s_per_token`` seconds per context token per row per
step (default 1e-8, an assumption), acceptance a function of the repeated-4-gram share of the context (``speculative.py``,
calibrated on that run).

Cells are INV-06's: Llama-3-8B and 70B on H100, B200 and the SRAM chip, the ``agent`` and ``agent-measured`` traces, seed 1, the
reference arrival rate. Per cell: the baseline, the head, the lookup at six shares (0 is "nothing repeats": pure cost), the lookup
at 0.26 with its CPU cost x0.1 and x10, and the same three on top of the four other levers (prefix cache, adaptive tool-wait KV,
chunked prefill, FP8 KV; INV-06's ``all`` is the head on that stack). Each lookup run is made on both acceptance curves of
``speculative.py``: ``power`` (calibrated, concave) and ``linear`` (proportional to the share; below the calibration share 0.37 the lower bracket).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import agentic  # noqa: E402
from agentic import MODELS, PRESETS, SYSTEMS, clean, job_id, load_cache  # noqa: E402
from disagg_sim.speculative import Speculative  # noqa: E402

OUT = HERE / "ngram_drafter.json"
CACHE = HERE / "ngram_drafter_cache.jsonl"
GAMMA_LOOKUP = 4                                   # num_speculative_tokens of the first L4 run
SHARES = [0.0, 0.10, 0.18, 0.26, 0.37, 0.63]       # 0.37: the L4 run's prompts; 0.18, 0.26, 0.63: repo Python, Markdown and log files
CENTRAL = 0.26
COST_X = [0.1, 10.0]
LOOKUP_COST = 1.0e-8
STACK4 = dict(prefix_caching=True, tool_wait_kv="adaptive", kv_format="fp8", batch_policy="chunked", max_num_batched_tokens=2048)
LOOKUP = Speculative("mtp", GAMMA_LOOKUP, 0.7, 0, "lookup", CENTRAL, LOOKUP_COST)
agentic.LEVERS["spec-lookup"] = ("speculative", "Speculative, prompt lookup", dict(speculative=LOOKUP))
agentic.LEVERS["stack4+lookup"] = ("stack", "four levers + prompt lookup", dict(STACK4, speculative=LOOKUP))
agentic.LEVERS["stack4"] = agentic.LEVERS["prefix+adaptive+chunked+kv-fp8"]


def jobs_for(model, system, preset):
    n = agentic.N_SESSIONS[preset]
    base = dict(model=model, system=system, preset=preset, rate=agentic.REF_RATE, n=n, stage="inv22")
    out = [dict(base, lever="base"), dict(base, lever="spec")]
    out += [dict(base, lever="spec-lookup", ngram_share=s) for s in SHARES]
    out += [dict(base, lever="spec-lookup", ngram_share=CENTRAL, lookup_cost=LOOKUP_COST * x) for x in COST_X]
    out += [dict(base, lever="stack4"), dict(base, lever="all"), dict(base, lever="stack4+lookup", ngram_share=CENTRAL)]
    # the other bracket of the acceptance curve (proportional to the share), same shares and costs
    out += [dict(base, lever="spec-lookup", ngram_share=s, ngram_curve="linear") for s in SHARES[1:]]
    out += [dict(base, lever="spec-lookup", ngram_share=CENTRAL, ngram_curve="linear", lookup_cost=LOOKUP_COST * x) for x in COST_X]
    out += [dict(base, lever="stack4+lookup", ngram_share=CENTRAL, ngram_curve="linear")]
    return out


def build_jobs():
    return [j for m in MODELS for s in SYSTEMS for p in PRESETS for j in jobs_for(m, s, p)]


def compact(r):
    if "error" in r:
        return {"error": r["error"]}
    t = r["tasks"]
    sp = r["scheduler"].get("speculative", {})
    return {"energy_j_p50": t["energy_j"]["p50"], "latency_s_p50": t["latency_s"]["p50"], "latency_s_p95": t["latency_s"]["p95"],
            "usd_per_successful_task": t["usd_per_successful_task"], "tok_s_user_p50": r["tok_s_user_p50"],
            "tok_s_device": r["tok_s_device"], "tokens_per_verify": sp.get("tokens_per_verify"),
            "draft_time_frac": sp.get("draft_time_frac"), "devices": r["devices"], "seconds": r["seconds"]}


def worker(job):
    return job_id(job), agentic.measure(job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    jobs = build_jobs()
    results = load_cache(Path(a.cache))
    todo = [j for j in jobs if job_id(j) not in results]
    logf = open(a.log, "a", buffering=1) if a.log else sys.stdout
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(a.cache, "a", buffering=1) as cf:
        for (jid, res), j in zip(ex.map(worker, todo), todo):
            results[jid] = res
            cf.write(json.dumps({"id": jid, "result": clean(res)}) + "\n")
            logf.write(f"{time.strftime('%F %T')} [{len(results)}/{len(jobs)}] {j['model']} {j['system']} {j['preset']} {j['lever']} "
                       f"{j.get('ngram_share', '')} {j.get('lookup_cost', '')} {j.get('ngram_curve', '')}\n")
    runs = []
    for j in jobs:
        r = results[job_id(j)]
        runs.append({"job": {k: v for k, v in j.items() if k != "stage"}, **compact(r)})
    data = {"schema": "inv22_ngram_drafter_v1", "generated": str(date.today()), "seed": agentic.SEED, "rate": agentic.REF_RATE,
            "sessions": agentic.N_SESSIONS, "gamma_lookup": GAMMA_LOOKUP, "gamma_head": 3, "alpha_head": agentic.ALPHA,
            "shares": SHARES, "curves": ["power", "linear"], "central_share": CENTRAL, "lookup_cost_s_per_token": LOOKUP_COST, "cost_multipliers": COST_X,
            "usd_per_device_hour": agentic.USD_PER_DEVICE_HOUR, "wall_s": round(time.perf_counter() - t0, 1), "runs": runs}
    Path(a.out).write_text(json.dumps(clean(data), indent=1, allow_nan=False))
    print("wrote", a.out, len(runs), "runs")


if __name__ == "__main__":
    main()
