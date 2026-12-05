"""``probe_audit.json`` of INV-19 from the caches (no simulation): ``python examples/probe_audit.py --report``."""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import capacity_bisect as cb  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import pipeline_overlap as po  # noqa: E402
import probe_audit as pa  # noqa: E402
from agentic import job_id  # noqa: E402

OUT = HERE / "probe_audit.json"
T90 = 2.132          # Student t, 4 degrees of freedom, two-sided 90%
BASE70 = dict(model="llama3-70b", stack=mh.STACK, placement="hbm-4", sram_gib=0.0, preset="agent")


def stats(xs: list[float]) -> dict:
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    if not xs:
        return {"n": 0}
    m = st.mean(xs)
    sd = st.stdev(xs) if len(xs) > 1 else 0.0
    return {"n": len(xs), "mean": m, "sd": sd, "cv": sd / m if m else None, "min": min(xs), "max": max(xs)}


def ratio_stats(xs: list[float]) -> dict:
    """Geometric statistics of a cost ratio over seeds: geometric mean, the log-scale sd as a factor, a 90% interval for the mean
    (Student t on the log) and a 90% interval for ONE NEW seed's ratio (prediction interval), both as ratios."""
    xs = [x for x in xs if x]
    if not xs:
        return {"n": 0}
    ls = [math.log(x) for x in xs]
    n, m = len(ls), st.mean(ls)
    sd = st.stdev(ls) if n > 1 else 0.0
    t = {2: 6.314, 3: 2.920, 4: 2.353, 5: 2.132}.get(n, 2.132) if n > 1 else 0.0
    return {"n": n, "geo_mean": math.exp(m), "sd_log": sd, "cv_of_ratio_approx": math.sqrt(math.exp(sd * sd) - 1), "min": min(xs), "max": max(xs),
            "ci90_mean": [math.exp(m - t * sd / math.sqrt(n)), math.exp(m + t * sd / math.sqrt(n))],
            "pi90_new_seed": [math.exp(m - t * sd * math.sqrt(1 + 1 / n)), math.exp(m + t * sd * math.sqrt(1 + 1 / n))], "values": xs}


# ───────────────────────────────────────────────────────── protocol ──
def protocol(cache: dict) -> dict:
    rows = []
    for kv in ("native", "park-lpddr"):
        for n in (8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48):
            r = cache.get(job_id(dict(BASE70, kv=kv, rate=3.0, n=n, stage=4 if n == 40 else 5)))
            if r is None or "error" in r:
                continue
            s = mh.score(r)
            rows.append(dict(kv=kv, n=n, slo=r["slo_attainment"], in_progress=r["concurrent_sessions"], busy_frac=r["busy_frac"],
                             kv_peak=r["kv_peak_frac"], window=r["window"], latency_mean_s=r["latency_mean"], meets=s["meets_slo"],
                             scale=s["scale"], limit=s["limit"], usd_per_task=None if math.isnan(s["usd_total"]) else s["usd_total"]))
    seeds = []
    for kv in ("native", "park-lpddr"):
        for seed in pa.SEEDS:
            j = dict(BASE70, kv=kv, rate=3.0, n=40, stage=4)
            r = cache.get(job_id(pa.with_seed(j, seed)))
            if r is None or "error" in r:
                continue
            seeds.append(dict(kv=kv, seed=seed, slo=r["slo_attainment"], meets=r["slo_attainment"] >= mh.SLO_TARGET))
    swaps = []
    for rate in (1.0, 10.0):
        for kv in ("native", "park-lpddr"):
            r = cache.get(job_id(dict(BASE70, kv=kv, rate=rate, n=40, stage=6)))
            if r is None or "error" in r:
                continue
            s = mh.score(r)
            swaps.append(dict(kv=kv, rate=rate, slo=r["slo_attainment"], in_progress=r["concurrent_sessions"], meets=s["meets_slo"],
                              usd_per_task=None if math.isnan(s["usd_total"]) else s["usd_total"]))
    # one difference at a time: INV-15's reading, then each swap
    def pick(kv):
        jobs = [dict(BASE70, kv=kv, rate=3.0, n=n, stage=4 if n == 40 else 5) for n in (40, 16, 8, 4)]
        rec, s = po.pick(cache, jobs)
        return dict(kv=kv, probe_n=rec["job"]["n"], slo=rec["slo_attainment"], in_progress=rec["concurrent_sessions"],
                    scale=s["scale"], usd_per_task=s["usd_total"])
    ladder = [dict(step="INV-15 as run: native KV, target 90%, 40 then 16", **pick("native")),
              dict(step="swap the KV mode to park-lpddr (INV-08's pick): everything else equal", **pick("park-lpddr"))]
    old = mh.SLO_TARGET
    try:
        mh.SLO_TARGET = 0.89
        ladder.append(dict(step="native KV, target 89% instead of 90% (a 1-point change of the threshold)", **pick("native")))
    finally:
        mh.SLO_TARGET = old
    # a fixed-target walk down the old ladder with the cost of every rung
    return dict(by_n=rows, seeds_at_40=seeds, rate_swaps=swaps, one_difference_at_a_time=ladder)


# ───────────────────────────────────────────────────────── per cell ──
def old_result(cache: dict, cell: tuple, design: str, src: dict, seed: int) -> dict:
    jobs = [pa.job_for(cell, design, src, k, seed) for k in ("probe", "low16", "low8", "low4")]
    pk = po.pick(cache, jobs)
    if pk is None:
        return {"error": "no run"}
    rec, s = pk
    return dict(usd=s["usd_total"] if s["meets_slo"] else None, per_chip=s.get("sessions_per_chip") if s["meets_slo"] else None,
                probe_n=rec["job"]["n"], meets=s["meets_slo"], scale=s["scale"], limit=s["limit"], slo=rec["slo_attainment"],
                in_progress=rec["concurrent_sessions"], devices=rec["devices"])


def new_result(cache: dict, cell: tuple, design: str, src: dict, seed: int) -> dict:
    out = cb.bisect_capacity(lambda j: cache[job_id(j)] if job_id(j) in cache else {"error": "not run"},
                             pa.base_of(cell, design, src, seed))
    s = cb.measured_score(out)
    rec = out["record"]
    return dict(status=out["status"], lo=out["lo"], hi=out["hi"], runs=out["runs"],
                usd=s["usd_total"] if s and s["meets_slo"] else None, per_chip=s.get("sessions_per_chip") if s and s["meets_slo"] else None,
                in_progress=rec["concurrent_sessions"] if rec else None, devices=rec["devices"] if rec else None,
                whole_run_windows=sum(1 for r in out["runs"] if r["window"] == "whole run"))


def light_p50(cache: dict, cell: tuple, design: str, src: dict, seed: int) -> float | None:
    r = cache.get(job_id(pa.job_for(cell, design, src, "light", seed)))
    return None if r is None or "error" in r else r["latency_p50"]


def vstar(cost_speed, cost_cap, lat_cap, lat_speed):
    """INV-17's break-even value of time, $ per hour: negative when the speed-first design is cheaper outright (None when a term is missing
    or the speed-first design is not faster)."""
    if None in (cost_speed, cost_cap, lat_cap, lat_speed) or lat_cap <= lat_speed:
        return None
    return (cost_speed - cost_cap) / ((lat_cap - lat_speed) / 3600.0)


def cell_block(cache: dict, cell: tuple) -> dict:
    name = cell[0]
    seeds = {}
    lats = {}
    for seed in pa.SEEDS:
        src = pa.src_of(cache, cell, seed)
        if src is None:
            continue
        seeds[seed] = {d: {"old": old_result(cache, cell, d, src, seed), "new": new_result(cache, cell, d, src, seed)} for d in pa.designs(name)}
        lats[seed] = {d: light_p50(cache, cell, d, src, seed) for d in ("capacity", "speed")}
    out = {"cell": name, "size": cell[1], "t": cell[2], "share": cell[3], "seeds": {str(k): v for k, v in seeds.items()},
           "light_latency_p50_s": {str(k): v for k, v in lats.items()}}
    for proto in ("old", "new"):
        agg = {}
        for d in pa.designs(name):
            per = [v[d][proto] for v in seeds.values()]
            agg[d] = {"usd_per_task": stats([p.get("usd") for p in per]), "sessions_per_chip": stats([p.get("per_chip") for p in per]),
                      "seeds_with_no_result": sum(1 for p in per if p.get("usd") is None)}
        ratios = [v["speed"][proto]["usd"] / v["capacity"][proto]["usd"] for v in seeds.values()
                  if v["speed"][proto].get("usd") and v["capacity"][proto].get("usd")]
        agg["speed_over_capacity"] = ratio_stats(ratios)
        vs = [vstar(v["speed"][proto].get("usd"), v["capacity"][proto].get("usd"), lats[sd]["capacity"], lats[sd]["speed"])
              for sd, v in seeds.items()]
        agg["break_even_usd_per_hour"] = dict(values=vs, **stats([x for x in vs if x is not None]))
        agg["speed_cheaper_seeds"] = sum(1 for r in ratios if r < 1)
        if "preset" in name:
            wins = []
            for sd, v in seeds.items():
                c = {d: v[d][proto]["usd"] for d in pa.designs(name) if v[d][proto].get("usd")}
                wins.append(min(c, key=c.get) if c else None)
            agg["cheapest_per_seed"] = wins
        out[proto] = agg
    return out


def build(cache: dict) -> dict:
    meta = dict(brief="INV-19", date=str(date.today()), rung="R4 (system-level simulation; nothing measured on hardware)",
                seeds=pa.SEEDS, target=mh.SLO_TARGET, probe_rate=mh.PROBE_RATE, scale_cap=mh.SCALE_CAP, u_max=mh.U_MAX,
                bisect=dict(n0=cb.N0, n_min=cb.N_MIN, n_max=cb.N_MAX, tol=cb.TOL, max_runs=cb.MAX_RUNS),
                intervals="90%: Student t (4 degrees of freedom) on the log of the ratio over 5 seeds; the interval for ONE NEW SEED "
                          "(prediction interval) is the one a published single-seed ratio should be read against",
                runs_in_audit_cache=len(load_audit()))
    out = dict(meta=meta, protocol=protocol(cache), cells=[cell_block(cache, c) for c in pa.CELLS])
    OUT.write_text(json.dumps(out, indent=1, default=repr))
    print(f"wrote {OUT}")
    return out


def load_audit() -> dict:
    from agentic import load_cache
    return load_cache(pa.CACHE)
