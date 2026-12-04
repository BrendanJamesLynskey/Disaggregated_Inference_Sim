"""Does pipeline stage fill hold? (brief INV-18): INV-10's assumed bubble filling replaced by a simulated pipeline.

    python examples/stage_fill.py --quick           # a few small runs, to test the script (not recorded)
    python examples/stage_fill.py --wait            # the runs -> examples/stage_fill_cache.jsonl, then the report
    python examples/stage_fill.py --report          # examples/stage_fill.json from the caches, no simulation

Run it only while the machine has room (load under 6 and more than 12 GB available; ``--wait`` polls, bounded), with at most
2 workers, under ``systemd-run --user --scope -p MemoryMax=8G nice``.

Method. Rung R4 (the system-level simulator; nothing measured). The speed-first design of INV-15 (INV-08's SRAM + attached-HBM-for-KV
placement, 1 GiB of SRAM per chip, INV-06's software stack) is run with ``Parallel.pipeline = "stages"``: every pipeline stage is a
server, a micro-batch of rows moves stage to stage over the stage link, and a row's next token waits for its previous one to leave the last
stage (``sim.StagedInstance``). INV-10's instance reading charged every stage for the whole step; its stage-fill reading assumed the
stage bubbles would be filled by more sessions at an unchanged step time (up to 24x the probe's sessions). Here the sessions are
simulated.

Saturation runs. INV-15's capacity probe is 40 sessions arriving at 3 per second (one seed). Probe k is k times that: 40 k sessions at
3 k per second, k in K_GRID (1, 2, 4, 8, 16, 24), so k times as many sessions are in progress together. Per size (Llama-3-70B; 8B as a
check) and per cell (the INV-15 coding anchor, a middle cell and the reasoning anchor, ``CELLS``): six probes, one light-load run (0.1
sessions per second, 12 sessions) for the task latency, and nothing else. The running-row limit of an instance is lifted (``max_batch``) so
that the KV capacity and the stages are what bind; the instance's KV capacity is the smallest of the stages' (``CostModel.kv_capacity_per_stage``).

Scoring. ``memory_hierarchy.score`` (INV-08), unchanged, on the probe record, with ``busy_frac`` the BOTTLENECK STAGE's busy time over
the run (``StagedInstance.busy``) and the utilisation limit capped at the run's own utilisation (``u_max = min(0.70, busy_frac)``), so
nothing is extrapolated above a simulated point: capacity is the sessions the run held, scaled down only if the bottleneck stage ran
above 70%. The probe that meets the latency target (90% of model calls inside the TTFT and TPOT SLOs, INV-08's rule) with the most
sessions per chip is the operating point. The cost is the same Little's-law cost per successful task as INV-15's.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import memory_hierarchy as mh  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import _spans, clean, job_id, load_cache, steady_window, wait_for_room  # noqa: E402

CACHE = HERE / "stage_fill_cache.jsonl"
OUT = HERE / "stage_fill.json"
LOG = HERE / "stage_fill.log"
INV15_CACHE = HERE / "speed_vs_capacity_cache.jsonl"
K_GRID = [1, 2, 4, 8, 16, 24]
CELLS = [("coding anchor", 0.0, 0.10), ("middle", 0.4, 0.30), ("reasoning anchor", 1.0, 0.10)]   # (name, shape t, tool share): INV-15 grid cells
SIZES = ["8b", "70b"]            # 8B first: its pipeline has 4 stages and runs fast
MAX_BATCH = 100000            # the running-row limit of an instance, lifted (INV-15's runs use the default 256; never reached there)
PIPELINE = dict(pipeline="stages", max_batch=MAX_BATCH)
KV_BIND, STAGE_BIND, MB_FILL = 0.90, 0.85, 0.9


def source_for(cache15: dict, size: str, t: float, share: float) -> dict:
    w = sv.wait_for_share(cache15, size, t, share)
    if w is None:
        raise SystemExit(f"INV-15 calibration run for {size} t={t} is not in {INV15_CACHE.name}")
    return {"point": {"t": t, "wait_ms": w, "share": share}}


def probe_job(size: str, src: dict, k: int, **over) -> dict:
    j = sv.job_for(size, "speed", src, "probe")
    return dict(j, n=sv.PROBE_N * k, rate=mh.PROBE_RATE * k, stage=18, k=k, **PIPELINE, **over)


def light_job(size: str, src: dict, **over) -> dict:
    return dict(sv.job_for(size, "speed", src, "light"), stage=18, k=0, **PIPELINE, **over)


def pct(xs: list, q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    i = q * (len(xs) - 1)
    lo = int(math.floor(i))
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def extras(res) -> dict:
    """What the staged instances recorded, over the steady window (sessions in progress at least 80% of their peak)."""
    cfg, ins = res.cfg, res.instances
    lo, hi = steady_window(list(_spans(res)))
    if hi - lo < 20.0:
        lo, hi = 0.0, res.horizon
    dt, pp, n = cfg.sample_dt, ins[0].pp, len(ins)
    used = sum(v for i in ins for b, v in i.fill_bins.items() if lo <= (b + 0.5) * dt <= hi)
    frac = used / (n * pp * (hi - lo))
    imb = sum(max(i.stage_busy_s) for i in ins) / (sum(sum(i.stage_busy_s) / pp for i in ins) or 1.0)
    done = sorted((q for q in res.requests if q.finish is not None), key=lambda q: q.arrival)
    steady = done[int(len(done) * cfg.warmup_frac):]
    itl = [x for q in steady for x in q.itls]
    launches = sum(i.launches for i in ins)
    ttft = [q.ttft for q in steady if q.ttft is not None]
    return {"window_s": [lo, hi], "stage_busy_frac_mean": frac, "stage_imbalance": imb, "stage_busy_frac_bottleneck": min(1.0, frac * imb),
            "stage_busy_frac_bottleneck_run": sum(i.busy for i in ins) / n / res.horizon,
            "link_busy_frac_run": sum(i.link_busy for i in ins) / n / res.horizon,
            "itl_p50_s": pct(itl, 0.5), "itl_p95_s": pct(itl, 0.95), "ttft_p50_s": pct(ttft, 0.5), "ttft_p95_s": pct(ttft, 0.95),
            "launches": launches, "decode_rows_per_launch": sum(i.launch_rows for i in ins) / launches if launches else 0.0,
            "tokens_per_launch": sum(i.launch_tokens for i in ins) / launches if launches else 0.0,
            "micro_batches_in_flight_mean": sum(i.mb_area for i in ins) / n / res.horizon, "microbatch_target": ins[0].M, "pp": pp,
            "kv_blocked": sum(i.kv_blocked for i in ins), "row_blocked": sum(i.row_blocked for i in ins),
            "grow_deferred": sum(i.grow_deferred for i in ins), "preemptions": sum(i.preemptions for i in ins),
            "kv_cap_tokens_per_instance": ins[0].kv_cap, "kv_cap_by_stage_min_max": [min(ins[0].kv_stage_caps), max(ins[0].kv_stage_caps)],
            "decode_tokens_per_s_per_instance": sum(i.launch_rows for i in ins) / n / res.horizon}


def measure(job: dict) -> dict:
    cap = {}
    orig = mh.simulate
    mh.simulate = lambda cfg, reqs: cap.setdefault("res", orig(cfg, reqs))
    try:
        r = sv.measure(job)
    finally:
        mh.simulate = orig
    if "error" not in r and "res" in cap:
        r["extra"] = extras(cap["res"])
    return r


def worker(job: dict) -> tuple[str, dict]:
    return job_id(job), measure(job)


def run_jobs(jobs: list, cache: dict, path: Path, workers: int, wait: bool, log) -> None:
    todo = [j for j in jobs if job_id(j) not in cache]
    log(f"{len(jobs)} jobs, {len(jobs) - len(todo)} cached, {len(todo)} to run")
    recent, t0 = [], time.time()
    todo.sort(key=lambda j: -j.get("k", 0))                  # longest first
    with ProcessPoolExecutor(max_workers=workers) as ex, path.open("a") as f:
        pending = list(todo)
        while pending:
            if wait:
                wait_for_room(3600, log, recent)
            batch, pending = pending[:workers], pending[workers:]
            for jid, r in ex.map(worker, batch):
                cache[jid] = r
                f.write(json.dumps({"id": jid, "result": clean(r)}) + "\n")
                f.flush()
                recent.append((time.time(), r.get("seconds", 0.0)))
                j = r.get("job", {})
                log(f"{len(cache)} done ({time.time() - t0:.0f} s): {j.get('model')} k={j.get('k')} {r.get('seconds', 0):.0f} s"
                    + (f" ERROR {r['error']}" if "error" in r else ""))


def all_jobs(cache15: dict, quick: bool) -> list[dict]:
    jobs = []
    for size in (SIZES[:1] if quick else SIZES):
        for _, t, s in (CELLS[:1] if quick else CELLS):
            src = source_for(cache15, size, t, s)
            jobs.append(light_job(size, src))
            jobs += [probe_job(size, src, k) for k in ((1, 2) if quick else K_GRID)]
    return jobs


# ───────────────────────────────────────────────────────── report ──
def limit_of(r: dict) -> str:
    """The binding limit of one probe, by the first test that holds (thresholds stated in the JSON meta)."""
    x = r["extra"]
    if r["kv_peak_frac"] >= KV_BIND or (x["launches"] and x["kv_blocked"] > 0.01 * x["launches"]):
        return "KV capacity"
    if x["row_blocked"]:
        return "running-row limit"
    if x["link_busy_frac_run"] >= STAGE_BIND:
        return "stage link"
    if x["stage_busy_frac_bottleneck"] >= STAGE_BIND:
        return "stage compute (the busiest stage)"
    return "sessions in flight (a row's next token waits for its last; the pipeline is not full)"


def scored(r: dict) -> dict:
    s = mh.score(r, u_max=min(mh.U_MAX, r["busy_frac"]))
    x = r["extra"]
    return {"k": r["job"]["k"], "sessions_offered": r["job"]["n"], "probe_sessions_in_progress": r["concurrent_sessions"],
            "meets_latency_target": s["meets_slo"], "slo_attainment": r["slo_attainment"],
            "itl_p50_ms": x["itl_p50_s"] * 1e3 if x["itl_p50_s"] is not None else None,
            "itl_p95_ms": x["itl_p95_s"] * 1e3 if x["itl_p95_s"] is not None else None,
            "ttft_p95_s": x["ttft_p95_s"], "task_latency_p50_s": r["latency_p50"],
            "stage_busy_frac_mean": x["stage_busy_frac_mean"], "stage_busy_frac_bottleneck": x["stage_busy_frac_bottleneck"],
            "link_busy_frac": x["link_busy_frac_run"], "kv_peak_frac": r["kv_peak_frac"],
            "tokens_s_per_device": r["tok_s_device"], "sessions_per_chip": s.get("sessions_per_chip"),
            "usd_per_task": s.get("usd_total") if s["meets_slo"] else None, "usd_capital": s.get("usd_capital"), "usd_energy": s.get("usd_energy"),
            "capacity_limit_of_score": s.get("limit"), "binding_limit": limit_of(r),
            "micro_batches_in_flight_mean": x["micro_batches_in_flight_mean"], "decode_rows_per_launch": x["decode_rows_per_launch"],
            "tokens_per_launch": x["tokens_per_launch"], "preemptions": x["preemptions"], "kv_blocked": x["kv_blocked"],
            "devices": r["devices"], "success_rate": r["success_rate"], "runtime_s": r["seconds"]}


def inv15_reference(cache15: dict, size: str, src: dict) -> dict:
    """INV-15's speed-first probe for the cell, read two ways (INV-10): instance busy time, and the stage-fill reading."""
    import pipeline_overlap as po
    jobs = [sv.job_for(size, "speed", src, k) for k in ("probe", "low16", "low8", "low4")]
    pk = po.pick({job_id(j): cache15[job_id(j)] for j in jobs if job_id(j) in cache15}, jobs)
    rec, inst = pk
    sbf = rec.get("stage_busy_frac")
    fill = mh.score(rec, overlap=1.0 / sbf)
    cap = cache15[job_id(sv.job_for(size, "capacity", src, "light"))]
    capp = po.pick({job_id(j): cache15[job_id(j)] for j in (sv.job_for(size, "capacity", src, k) for k in ("probe", "low16", "low8", "low4"))
                    if job_id(j) in cache15}, [sv.job_for(size, "capacity", src, k) for k in ("probe", "low16", "low8", "low4")])
    light = cache15[job_id(sv.job_for(size, "speed", src, "light"))]
    return {"probe_n": rec["job"]["n"], "probe_sessions_in_progress": rec["concurrent_sessions"], "stage_busy_frac_inv10": sbf,
            "instance_busy_frac": rec["busy_frac"], "usd_per_task_instance": inst.get("usd_total"), "sessions_per_chip_instance": inst.get("sessions_per_chip"),
            "usd_per_task_stage_fill": fill.get("usd_total") if fill["meets_slo"] else None,
            "sessions_per_chip_stage_fill": fill.get("sessions_per_chip"), "scale_stage_fill": fill.get("scale"),
            "stage_fill_assumed_utilisation": mh.U_MAX, "light_latency_p50_s": light["latency_p50"],
            "capacity_first_usd_per_task": capp[1].get("usd_total"), "capacity_first_light_latency_p50_s": cap["latency_p50"]}


def build(cache: dict, cache15: dict, quick: bool = False) -> dict:
    out = {"meta": {"generated": date.today().isoformat(), "rung": "R4 (system-level simulation; nothing measured)", "seed": 1,
                    "k_grid": K_GRID, "probe": f"{sv.PROBE_N} k sessions at {mh.PROBE_RATE:g} k per second", "cells": CELLS, "stack": mh.STACK,
                    "limit_thresholds": {"kv_peak_frac": KV_BIND, "stage_busy_frac_bottleneck": STAGE_BIND},
                    "u_max": mh.U_MAX, "slo_target": mh.SLO_TARGET, "runs_in_cache": len(cache)}, "sizes": {}}
    for size in (SIZES[:1] if quick else SIZES):
        entry = {}
        for name, t, share in (CELLS[:1] if quick else CELLS):
            src = source_for(cache15, size, t, share)
            lr = cache.get(job_id(light_job(size, src)))
            runs = []
            for k in K_GRID:
                r = cache.get(job_id(probe_job(size, src, k)))
                if r is not None and "error" not in r and "extra" in r:
                    runs.append(scored(r))
            if not runs or lr is None or "error" in lr:
                entry[name] = {"error": "runs missing"}
                continue
            ok = [x for x in runs if x["meets_latency_target"] and x["sessions_per_chip"]]
            best = max(ok, key=lambda x: x["sessions_per_chip"]) if ok else None
            ref = inv15_reference(cache15, size, src)
            cell = {"t": t, "share": share, "inv15": ref, "runs": runs, "light": {"task_latency_p50_s": lr["latency_p50"], "tool_share": lr["tool_wait_frac"]},
                    "best_k": best["k"] if best else None}
            if best:
                m = best
                cell["modelled"] = {"k": m["k"], "usd_per_task": m["usd_per_task"], "sessions_per_chip": m["sessions_per_chip"],
                                    "stage_busy_frac_mean": m["stage_busy_frac_mean"], "stage_busy_frac_bottleneck": m["stage_busy_frac_bottleneck"],
                                    "tokens_s_per_device": m["tokens_s_per_device"], "itl_p50_ms": m["itl_p50_ms"], "itl_p95_ms": m["itl_p95_ms"],
                                    "binding_limit": m["binding_limit"], "task_latency_p50_loaded_s": m["task_latency_p50_s"],
                                    "task_latency_p50_light_s": lr["latency_p50"]}
                a, b = ref["sessions_per_chip_stage_fill"], m["sessions_per_chip"]
                cell["fill_fraction_of_inv10_assumed"] = {
                    "sessions_per_chip": b / a if a else None,
                    "stage_busy_frac": m["stage_busy_frac_mean"] / mh.U_MAX,
                    "stage_busy_frac_bottleneck": m["stage_busy_frac_bottleneck"] / mh.U_MAX,
                    "note": "sessions per chip: modelled operating point over INV-10's stage-fill reading; stage busy: the run's over the 70% the stage-fill reading assumes"}
            entry[name] = cell
        out["sizes"][size] = entry
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    path = HERE / ("stage_fill_quick_cache.jsonl" if a.quick else CACHE.name)
    logf = open(HERE / ("stage_fill_quick.log" if a.quick else LOG.name), "a")

    def log(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    cache, cache15 = load_cache(path), load_cache(INV15_CACHE)
    if not a.report:
        run_jobs(all_jobs(cache15, a.quick), cache, path, min(a.workers, 2), a.wait, log)
    if not a.quick:
        OUT.write_text(json.dumps(clean(build(cache, cache15)), indent=1, sort_keys=True) + "\n")
        log(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
