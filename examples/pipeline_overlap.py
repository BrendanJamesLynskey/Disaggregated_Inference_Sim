"""Pipeline overlap across stages (brief INV-10): re-run INV-08's capacity probes of every pipelined placement with
``Parallel.pp_microbatches`` M in {2, 4, pp} and re-judge the placements. Rung R4 (system-level simulation); nothing measured.

    python examples/pipeline_overlap.py --wait          # simulate (cached in pipeline_overlap_cache.jsonl), then report
    python examples/pipeline_overlap.py --report        # JSON from the caches, no simulation

Method. INV-08's cache (``memory_hierarchy_cache.jsonl``) is read as it stands. Per cell (model x workload preset) and weight
placement the configuration INV-08 scored cheapest per successful task is taken (``memory_hierarchy_report.best_per_placement``).
Those with more than one pipeline stage are probed again with the same capacity-probe ladder (``PARETO_N`` sessions at 3 per second;
16, 8 and 4 sessions where the full probe misses the latency target) and the same software stack, with M micro-batches. M = 1 is
INV-08's own run (the option is off; tests/test_bit_identical_inv10.py proves it). Three readings of every re-run, all scored with
INV-08's ``score`` (utilisation-law capacity extrapolation of one probe, ASSUMPTION, unchanged):

* floor: INV-08's M = 1 score (the simulator as it was);
* modelled (instance): the re-run's own busy time. Every stage is charged busy for the whole step, bubbles included;
* modelled (stage): the re-run's busy time x the stage busy fraction, i.e. the sessions added to reach the utilisation limit are
  assumed to fill the stage bubbles (ASSUMPTION; the latency target is not re-checked at the extrapolated load, as in INV-08);
* bound: INV-08's ideal pipeline (busy time / pp).

The stage reading is consistent only where M = pp (every stage holds a micro-batch); for smaller M it extrapolates to many times the
probe's sessions at an unchanged step time although the micro-batches would grow, so the summary reports it twice: at M = pp
(``stage_at_pp``) and at the best M (``stage``, an upper estimate). A placement's M = 1 floor stays available in every reading.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import memory_hierarchy as mh  # noqa: E402
import memory_hierarchy_report as rep  # noqa: E402
from agentic import clean, job_id, load_cache  # noqa: E402

CACHE8 = HERE / "memory_hierarchy_cache.jsonl"
CACHE = HERE / "pipeline_overlap_cache.jsonl"
OUT = HERE / "pipeline_overlap.json"
LOG = HERE / "pipeline_overlap.log"


def inv08_best(cache8: dict) -> dict:
    """(model, preset) -> {placement: (cost, key, rec, score)} exactly as INV-08's report ranked them, plus the ideal-pipeline reading."""
    s4 = rep.gather(cache8, 4)
    for k, v in rep.gather(cache8, 5).items():
        s4.setdefault(k, []).extend(v)
    out = {}
    for model in mh.MODELS:
        for preset in mh.PRESETS:
            out[(model, preset)] = {"ref": rep.best_per_placement(s4, model, preset), "ideal": rep.best_per_placement(s4, model, preset, ideal=True)}
    return out


def ms_of(pp: int) -> list[int]:
    return sorted({m for m in (2, 4, pp) if m >= 2})


def full_jobs(best: dict) -> list[dict]:
    jobs = []
    for (model, preset), d in best.items():
        for name, (_, k, r, _) in d["ref"].items():
            if name in mh.BASELINES or name.endswith("+spec") or r["pp"] < 2:
                continue
            base = {x: v for x, v in r["job"].items() if x not in ("rate", "n", "stage")}
            for M in ms_of(r["pp"]):
                jobs.append(dict(base, rate=mh.PROBE_RATE, n=mh.PARETO_N[preset], stage=4, pp_mb=M))
    return jobs


def ladder_jobs(cache: dict, full: list[dict]) -> list[dict]:
    jobs = []
    for j in full:
        r = cache.get(job_id(j))
        if r is None or "error" in r:
            continue
        if r["slo_attainment"] is None or r["slo_attainment"] < mh.SLO_TARGET:
            jobs += [dict(j, n=n, stage=5) for n in mh.LOW_PROBES]
    return jobs


def pick(cache: dict, jobs: list[dict], **kw):
    """Of the probes of one configuration the one with most sessions in progress that meets the target; the full probe if none."""
    recs = [cache[job_id(j)] for j in jobs if job_id(j) in cache and "error" not in cache[job_id(j)]]
    if not recs:
        return None
    sc = [(r, mh.score(r, **kw)) for r in recs]
    ok = [x for x in sc if x[1]["meets_slo"] and x[1].get("sessions_per_chip", 0) > 0]
    return max(ok, key=lambda x: x[0]["concurrent_sessions"]) if ok else max(sc, key=lambda x: x[0]["job"]["n"])


def build(cache: dict, cache8: dict) -> dict:
    best = inv08_best(cache8)
    full = full_jobs(best)
    cells = {}
    for (model, preset), d in best.items():
        cell = {}
        for name, (cost, k, r, s) in d["ref"].items():
            if name.endswith("+spec"):
                continue
            ent = {"placement": name, "sram_gib": k[3], "kv": k[4], "pp": r["pp"], "tp": r["tp"], "chips_per_instance": r["chips_per_instance"],
                   "floor_usd_per_task": cost, "floor_probe_sessions": r["concurrent_sessions"], "pipelined": r["pp"] >= 2 and name not in mh.BASELINES}
            ideal = d["ideal"].get(name)
            ent["bound_usd_per_task"] = ideal[0] if ideal else None
            ent["runs"] = {}
            if ent["pipelined"]:
                base = {x: v for x, v in r["job"].items() if x not in ("rate", "n", "stage")}
                for M in ms_of(r["pp"]):
                    probes = [dict(base, rate=mh.PROBE_RATE, n=mh.PARETO_N[preset], stage=4, pp_mb=M)]
                    probes += [dict(probes[0], n=n, stage=5) for n in mh.LOW_PROBES]
                    inst = pick(cache, probes)
                    if inst is None:
                        ent["runs"][str(M)] = {"error": "no run"}
                        continue
                    rec, sc = inst
                    sbf = rec.get("stage_busy_frac")
                    stage_ov = 1.0 / sbf if sbf else 1.0
                    sc2 = mh.score(rec, overlap=stage_ov)
                    ent["runs"][str(M)] = {"M": M, "probe_sessions": rec["concurrent_sessions"], "probe_n": rec["job"]["n"],
                                           "meets_latency_target": sc["meets_slo"], "probe_slo": rec["slo_attainment"],
                                           "busy_frac": rec["busy_frac"], "stage_busy_frac": sbf,
                                           "tok_s_user_p50": rec["tok_s_user_p50"], "latency_p50_s": rec["latency_p50"],
                                           "usd_per_task_instance": sc.get("usd_total"), "usd_per_task_stage": sc2.get("usd_total"),
                                           "usd_busy_per_task_instance": sc["usd_busy"], "sessions_per_chip": sc.get("sessions_per_chip"),
                                           "capacity_limit": sc.get("limit")}
            cell[name] = ent
        cells[f"{model}|{preset}"] = cell
    return {"meta": meta(full), "cells": cells, "summary": summarise(cells)}


def num(x):
    return x if isinstance(x, (int, float)) and x == x else None


def summarise(cells: dict) -> dict:
    """Per cell: the winner as INV-08 had it, and with each reading of the re-runs (a placement's best M)."""
    out = {}
    for cname, cell in cells.items():
        def win(reading):
            cand = {}
            for n, e in cell.items():
                if n in mh.BASELINES or not e["pipelined"]:
                    v = e["floor_usd_per_task"]
                elif reading == "floor":
                    v = e["floor_usd_per_task"]
                elif reading == "bound":
                    v = e["bound_usd_per_task"]
                else:
                    key = "stage" if reading == "stage_at_pp" else reading
                    vs = [num(r.get(f"usd_per_task_{key}")) for m_, r in e["runs"].items() if reading != "stage_at_pp" or int(m_) == e["pp"]]
                    vs = [x for x in vs if x is not None]
                    v = min(vs + [e["floor_usd_per_task"]]) if vs else e["floor_usd_per_task"]       # M = 1 stays available
                cand[n] = v
            cand = {n: v for n, v in cand.items() if num(v) is not None}
            w = min(cand, key=cand.get)
            return w, cand[w]
        rows = {}
        for r in ("floor", "instance", "stage_at_pp", "stage", "bound"):
            w, v = win(r)
            rows[r] = {"winner": w, "usd_per_task": v}
        gpu = min((e["floor_usd_per_task"] for n, e in cell.items() if n in mh.BASELINES and num(e["floor_usd_per_task"])), default=None)
        rows["best_gpu_usd_per_task"] = gpu
        out[cname] = rows
    return out


def meta(full: list[dict]) -> dict:
    return {"generated": date.today().isoformat(), "rung": "R4 (system-level simulation; nothing measured)", "runs_planned_full_probes": len(full),
            "M_values": "2, 4 and pp per pipelined configuration; M = 1 is INV-08's own run", "basis": "memory_hierarchy_cache.jsonl as committed by INV-08",
            "readings": ["floor (M = 1)", "modelled (instance busy time)", "modelled (stage busy time; bubbles assumed filled)", "bound (busy / pp)"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--limit", type=int, help="run only the first N full probes (a smoke test)")
    a = ap.parse_args()
    logf = open(LOG, "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    cache8, cache = load_cache(CACHE8), load_cache(CACHE)
    best = inv08_best(cache8)
    if not a.report:
        full = full_jobs(best)[: a.limit]
        mh.run_jobs(full, cache, CACHE, a.workers, a.wait, log)
        mh.run_jobs(ladder_jobs(cache, full), cache, CACHE, a.workers, a.wait, log)
    if not a.limit:
        d = build(cache, cache8)
        OUT.write_text(json.dumps(clean(d), indent=1, default=str) + "\n")
        log(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
