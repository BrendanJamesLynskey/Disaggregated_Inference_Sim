"""Latency at concurrency for each design point (brief INV-47): per-user decode speed, time to first token and task completion time as the
sessions in flight rise, for the lab's design points on the two AGS-1 workloads, Llama-3-8B and Llama-3-70B with FP8 weights (W8A8).

    python examples/latency_at_concurrency.py --plan            # the runs and how many are cached
    python examples/latency_at_concurrency.py --wait            # the sweep -> latency_at_concurrency_cache.jsonl
    python examples/latency_at_concurrency.py --adaptive --wait # counts above 128 while the top count meets, and each knee bisected to 12.5%
    python examples/latency_at_concurrency.py --report          # examples/latency_at_concurrency.json from the cache, no simulation

Run it only while the machine has room (load under 6, more than 12 GB available; ``--wait`` polls) and under
``systemd-run --user --scope -p MemoryMax=6G nice -n 15``; at most 2 workers.

Method. Rung R4 (the system-level simulator; nothing measured on hardware). Each point is one burst of ``n`` sessions (INV-19's probe: 3 sessions
a second up to 40 sessions, in proportion above, ``capacity_bisect.probe_job``), run to completion, so the sessions in flight are the measured
``concurrent_sessions`` of the steady window. Workloads are AGS-1's (``usage_mix.INT + F10`` and ``UNA``), the stack INV-06's best, FP8 weights
and FP8 compute on every design (``weights_fp8`` and ``weight_fmt``), the chip counts of the BF16 capacity rule kept for the HBM chips and the
GPUs (``tp_force``, as INV-26's FP8 cells), the SRAM chips counted by the FP8 capacity rule. Beside the run's own record each point stores the
per-request quantiles of the steady window that the record does not carry: time to first token (all calls, first calls, later calls) and time per
output token. The AGS-1U task deadline (median task time at most 1.25 times the light-load median) is evaluated against a light-load run of
the same design, size and seed. Seeds 1, 2 and 3 (seed 1 is the job without a ``seed`` key, as INV-38).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import capacity_bisect as cb  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
import usage_mix as um  # noqa: E402
from agentic import clean, job_id, load_cache  # noqa: E402

# Brief INV-47b: INV47B_LINK_US=<x> runs every design with its scale-up link's latency per step set to x microseconds instead of the preset's 5
# (``hardware.LINKS``; the default of every earlier investigation), into its own cache and output; unset, nothing here changes.
LINK_US = float(os.environ["INV47B_LINK_US"]) if os.environ.get("INV47B_LINK_US") else None
_TAG = f"_link{LINK_US:g}us" if LINK_US else ""
CACHE = HERE / f"latency_at_concurrency{_TAG}_cache.jsonl"
OUT = HERE / f"latency_at_concurrency{_TAG}.json"
PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/" + ("inv47b.log" if LINK_US else "inv47.log"))
SCEN = {"AGS-1I": um.INT + um.F10, "AGS-1U": um.UNA}
SIZES = ("8b", "70b")
SEEDS = (1, 2, 3)
COUNTS = (1, 2, 4, 8, 16, 32, 64, 128)          # sessions offered in the burst; extended by --adaptive
DEADLINE = 1.25                                  # AGS-1U: median task time under load over the median at light load (AGS-1's ASSUMPTION)
FP8 = dict(weights_fp8=True, weight_fmt="fp8")
# design key -> job fields beyond model, stack and preset. tp_force keeps the chips of the BF16 capacity rule (INV-26's FP8 cells); the SRAM chips
# use the FP8 capacity rule (their weights are the chips).
DESIGNS = {
    "70b": {"capacity": dict(placement="hbm-4", sram_gib=0.0, kv="native", tp_force=3, **FP8),
            "speed": dict(placement="sram+hbm-kv", sram_gib=1.0, kv="native", pp_mb=40, **FP8),
            "h100": dict(placement="h100", sram_gib=0.0, kv="park-host", tp_force=4, **FP8),
            "b200": dict(placement="b200", sram_gib=0.0, kv="park-host", tp_force=2, **FP8),
            "lp8": dict(placement="lp8", sram_gib=0.0, kv="native", tp_force=8, **FP8),
            "speed-bf16": dict(placement="sram+hbm-kv", sram_gib=1.0, kv="native", pp_mb=40)},
    "8b": {"capacity": dict(placement="hbm-4", sram_gib=0.0, kv="native", **FP8),
           "speed": dict(placement="sram+hbm-kv", sram_gib=1.0, kv="native", pp_mb=4, **FP8),
           "h100": dict(placement="h100", sram_gib=0.0, kv="park-host", **FP8),
           "b200": dict(placement="b200", sram_gib=0.0, kv="park-host", **FP8),
           "lp8": dict(placement="lp8", sram_gib=0.0, kv="native", tp_force=8, **FP8),
           "speed-bf16": dict(placement="sram+hbm-kv", sram_gib=1.0, kv="native", pp_mb=4)},
}
# "speed-bf16" is the speed-first chip at INV-20's and INV-28's BF16 weights (more SRAM chips, a longer pipeline), kept beside the FP8 design to show how much
# the per-user speed of the SRAM design depends on the chip count.
NVLINK5_DESIGNS = ("capacity", "speed", "speed-bf16", "b200")
ORDER = ["capacity", "speed", "h100", "b200", "lp8", "speed-bf16"]


def say(msg: str) -> None:
    with open(PROGRESS, "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


def _link_with_latency(base: str, lat_us: float) -> str:
    """A ``hardware.LINKS`` key for ``base`` with another per-step latency (registered once; the default entries are untouched)."""
    import disagg_sim.hardware as hw
    key = f"{base}@{lat_us:g}us"
    if key not in hw.LINKS:
        from dataclasses import replace
        hw.LINKS[key] = replace(hw.LINKS[base], name=f"{hw.LINKS[base].name}, {lat_us:g} us per step", latency=lat_us * 1e-6)
    return key


def base_of(size: str, design: str, scen: str, seed: int) -> dict:
    b = dict(model=sv.MODEL_KEY[size], stack=mh.STACK, **DESIGNS[size][design], preset=SCEN[scen])
    if LINK_US and design in NVLINK5_DESIGNS:     # the designs whose device preset is NVLink 5; H100 (NVLink 4) and the LPDDR5X chip are not run with it
        b["link"] = _link_with_latency("nvlink5", LINK_US)
    if seed != 1:
        b["seed"] = seed
    return b


def job_of(size: str, design: str, scen: str, seed: int, n) -> dict:
    """n an int: the burst of n sessions; n "light": the light-load run of the AGS-1 deadline."""
    b = base_of(size, design, scen, seed)
    if n == "light":
        rate, nn = um.light_load(SCEN[scen])
        return dict(b, rate=rate, n=nn, stage=1)
    return cb.probe_job(b, n)


def quant(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    i = q * (len(xs) - 1)
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def measure(job: dict) -> dict:
    """The AGS-1 record of the job plus the per-request quantiles of the steady window (the simulator's own steady slice: requests after the warm-up)."""
    cap = {}
    orig = mh.simulate

    def sim(cfg, reqs):
        res = orig(cfg, reqs)
        cap["res"] = res
        return res

    mh.simulate = sim
    try:
        _, r = um.measure_ext(job)
    finally:
        mh.simulate = orig
    if "error" in r or "res" not in cap:
        return r
    res = cap["res"]
    done = sorted((q for q in res.requests if q.finish is not None), key=lambda q: q.arrival)
    steady = done[int(len(done) * res.cfg.warmup_frac):]
    first = [q for q in steady if q.after is None]
    later = [q for q in steady if q.after is not None]
    tp = [q.tpot * 1000 for q in steady if q.tpot]
    r["lat"] = {"calls": len(steady), "first_calls": len(first),
                "ttft_p50": quant([q.ttft for q in steady], .5), "ttft_p90": quant([q.ttft for q in steady], .9), "ttft_p99": quant([q.ttft for q in steady], .99),
                "ttft_first_p50": quant([q.ttft for q in first], .5), "ttft_first_p90": quant([q.ttft for q in first], .9),
                "ttft_later_p50": quant([q.ttft for q in later], .5), "ttft_later_p90": quant([q.ttft for q in later], .9),
                "tpot_ms_p50": quant(tp, .5), "tpot_ms_p90": quant(tp, .9), "tpot_ms_p99": quant(tp, .99),
                "ttft_slo_s": res.cfg.ttft_slo, "tpot_slo_ms": res.cfg.tpot_slo * 1000}
    return r


def _append(path: Path, obj: dict) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(obj) + "\n").encode())
    finally:
        os.close(fd)


def slim(r: dict) -> dict:
    keys = ("slo_attainment", "slo_attainment_uniform", "success_rate", "concurrent_sessions", "devices", "chips_per_instance", "tp", "pp", "latency_mean",
            "latency_p50", "latency_p95", "busy_frac", "kv_peak_frac", "tok_s_user_p50", "tok_s_device", "tool_wait_frac", "window", "n_ok", "n_tasks",
            "avg_power_w", "idle_w_total", "dev_s_all", "dyn_j_ok", "static_j_ok", "j_per_success", "sessions", "horizon_s", "seconds", "error", "lat", "job")
    out = {k: r[k] for k in keys if k in r}
    if "error" not in r and "busy_frac" in r:
        s = mh.score(r, extrapolate=False)
        out["score"] = {k: s.get(k) for k in ("usd_total", "usd_capital", "usd_energy", "energy_j", "price_per_hour", "meets_slo", "sessions_at_probe")}
    return out


def make_cache() -> dict:
    return load_cache(CACHE)


def run_job(arg: tuple) -> tuple:
    key, job, wait = arg
    if wait:
        from agentic import wait_for_room
        wait_for_room(6 * 3600, lambda m: None, [])
    t0 = time.time()
    r = slim(measure(job))
    _append(CACHE, {"id": job_id(job), "key": key, "result": clean(r)})
    return key, r, time.time() - t0


def all_jobs(counts=COUNTS, sizes=SIZES, seeds=SEEDS) -> list[tuple]:
    out = []
    for size in sizes:
        for scen in SCEN:
            for design in ORDER:
                for seed in seeds:
                    for n in ("light", *counts):
                        out.append(((size, scen, design, seed, n), job_of(size, design, scen, seed, n)))
    return out


def order_key(item: tuple) -> tuple:
    (size, scen, design, seed, n), _ = item
    return (0 if n == "light" else 1, seed, 0 if size == "70b" else 1, 0 if n == "light" else n, scen, design)


def main_run(workers: int, wait: bool, plan: bool, counts, sizes, seeds, only: list[str]) -> None:
    cache = make_cache()
    jobs = [j for j in all_jobs(counts, sizes, seeds) if not only or j[0][2] in only]
    todo = [j for j in jobs if job_id(j[1]) not in cache]
    todo.sort(key=lambda j: (j[0][3], 0 if j[0][4] == "light" else 1, j[0][0], j[0][1], j[0][2], 0 if j[0][4] == "light" else j[0][4]))
    say(f"plan: {len(jobs)} runs, {len(jobs) - len(todo)} cached, {len(todo)} to run")
    if plan:
        print(f"{len(jobs)} runs, {len(jobs) - len(todo)} cached, {len(todo)} to run")
        return
    t0, n = time.time(), 0
    with ProcessPoolExecutor(max_workers=min(workers, 2)) as ex:
        futs = [ex.submit(run_job, (k, j, wait)) for k, j in todo]
        for f in as_completed(futs):
            try:
                key, r, dt = f.result()
            except Exception as e:  # noqa: BLE001
                say(f"ERROR {e!r}")
                continue
            n += 1
            if n % 10 == 0 or n == len(todo):
                say(f"{n} of {len(todo)} runs done ({time.time() - t0:.0f} s); last {key}: {dt:.0f} s")


def meets(rec: dict, scen: str, light_p50: float | None) -> bool:
    """AGS-1's rules: the run's attainment test, a succeeding task, and for AGS-1U the task deadline against the light-load run."""
    if not cb.meets(rec):
        return False
    if scen == "AGS-1U" and light_p50:
        return rec.get("latency_p50") is not None and rec["latency_p50"] <= DEADLINE * light_p50
    return True


REFINE_TOL, N_TOP = 0.125, 1024


def settle(passes: dict) -> tuple[str, int | None, int | None]:
    """(status, lo, hi) of one series (count -> meets): hi is the smallest count above which every tested count misses (a stray miss among passing
    counts at small samples does not count), lo the largest count that meets below it. "no-pass": no count meets; "unbracketed": the top count meets."""
    ps = sorted(n for n, ok in passes.items() if ok)
    if not ps:
        return "no-pass", None, None
    top = max(passes)
    if passes[top]:
        return "unbracketed", top, None
    hi = top
    for n in sorted(passes, reverse=True):
        if passes[n]:
            break
        hi = n
    return "bracketed", max(n for n in ps if n < hi), hi


def next_n(passes: dict) -> int | None:
    """The next count to run for one series, or None when it is settled: a count beyond the grid while the top count still meets (up to ``N_TOP``),
    else the midpoint of the gap between lo and hi until the gap is within ``REFINE_TOL`` of lo (the lab's probe stops at 10%)."""
    status, lo, hi = settle(passes)
    if status == "no-pass":
        return None
    if status == "unbracketed":
        return lo * 2 if lo * 2 <= N_TOP else None
    if hi - lo > max(1, math.ceil(REFINE_TOL * lo)):
        return (lo + hi) // 2
    return None


def adaptive_round(cache: dict, sizes, seeds, only) -> list[tuple]:
    todo = []
    for size in sizes:
        for scen in SCEN:
            for design in ORDER:
                if only and design not in only:
                    continue
                for seed in seeds:
                    light = cache.get(job_id(job_of(size, design, scen, seed, "light")))
                    if light is None or "error" in light:
                        continue
                    lp = light.get("latency_p50")
                    passes = {}
                    for n in range(1, N_TOP + 1):
                        r = cache.get(job_id(job_of(size, design, scen, seed, n)))
                        if r is not None:
                            passes[n] = "error" not in r and meets(r, scen, lp)
                    if len(passes) < len(COUNTS):
                        continue                                    # the grid is not finished for this series
                    m = next_n(passes)
                    if m is not None:
                        todo.append(((size, scen, design, seed, m), job_of(size, design, scen, seed, m)))
    return todo


def run_adaptive(workers: int, wait: bool, sizes, seeds, only) -> None:
    rnd = 0
    while True:
        cache = make_cache()
        todo = adaptive_round(cache, sizes, seeds, only)
        if not todo:
            say(f"adaptive: settled after {rnd} rounds")
            return
        rnd += 1
        say(f"adaptive round {rnd}: {len(todo)} runs")
        with ProcessPoolExecutor(max_workers=min(workers, 2)) as ex:
            for f in as_completed([ex.submit(run_job, (k, j, wait)) for k, j in todo]):
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001
                    say(f"ERROR {e!r}")


def crosscheck(max_runs: int = 4) -> dict:
    """The runs of INV-28's cache (agentic_scenario_cache.jsonl) that are the same job as one of this file's configurations (the 70B no-HBM chip at
    FP8, seed 1), re-run through ``measure``: the record's own fields must agree with the cached ones, which shows the quantile wrapper changes nothing."""
    ags = load_cache(HERE / "agentic_scenario_cache.jsonl")
    rows = []
    for scen in SCEN:
        base = base_of("70b", "lp8", scen, 1)
        found = [(n, ags[job_id(cb.probe_job(base, n))]) for n in range(1, 2561) if job_id(cb.probe_job(base, n)) in ags]
        for n, old in found[:max_runs]:
            new = measure(cb.probe_job(base, n))
            rows.append({"scenario": scen, "n": n, **{k: [old.get(k), new.get(k)] for k in ("slo_attainment", "latency_p50", "concurrent_sessions", "tok_s_user_p50", "n_ok")}})
    return {"rows": rows, "agree": all(all(abs((v[0] or 0) - (v[1] or 0)) <= 1e-9 * max(1.0, abs(v[0] or 0)) for k, v in r.items() if k not in ("scenario", "n")) for r in rows)}


def load_points() -> dict:
    """key (size, scen, design, seed, n) -> slim record."""
    cache = make_cache()
    out = {}
    for size in SIZES:
        for scen in SCEN:
            for design in ORDER:
                for seed in SEEDS:
                    for n in ["light", *range(1, N_TOP + 1)]:
                        r = cache.get(job_id(job_of(size, design, scen, seed, n)))
                        if r is not None:
                            out[(size, scen, design, seed, n)] = r
    return out


def report() -> None:
    pts = load_points()
    def short(x):                      # six significant figures: the cache keeps the full values
        if isinstance(x, float):
            return float(f"{x:.6g}")
        if isinstance(x, dict):
            return {a: short(b) for a, b in x.items() if a != "job"}
        if isinstance(x, list):
            return [short(a) for a in x]
        return x

    rows = [short(dict(zip(("size", "scenario", "design", "seed", "n"), k), **v)) for k, v in sorted(pts.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3], 0 if kv[0][4] == "light" else kv[0][4]))]
    meta = {"rung": "R4 (system-level simulation; nothing measured on hardware)", "stack": mh.STACK, "slo_target": mh.SLO_TARGET, "scenarios": SCEN,
            "deadline_factor": DEADLINE, "first_call_ttft_s": um.FIRST_TTFT, "counts": list(COUNTS), "top_count": N_TOP, "refine_tol": REFINE_TOL, "seeds": list(SEEDS),
            "usd_kwh": mh.USD_PER_KWH, "pue": mh.PUE, "designs": DESIGNS, "weights": "FP8 (W8A8)", "runs": len(rows)}
    cc = HERE / "latency_at_concurrency_crosscheck.json"
    OUT.write_text(json.dumps({"meta": meta, "points": rows, "crosscheck": json.loads(cc.read_text()) if cc.exists() else None}, separators=(",", ":"), default=str))
    print(f"{len(rows)} points -> {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--crosscheck", action="store_true", help="re-run the INV-28 cached 70B no-HBM FP8 jobs through this file's measure and compare")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--adaptive", action="store_true", help="after the grid: counts above 128 while the top count meets, and the bisection of each knee to 12.5%%")
    ap.add_argument("--sizes", default="", help="comma list, e.g. 70b")
    ap.add_argument("--seeds", default="", help="comma list, e.g. 1")
    ap.add_argument("--designs", default="", help="comma list")
    ap.add_argument("--counts", default="", help="comma list of counts to run instead of the grid")
    a = ap.parse_args()
    if a.crosscheck:
        (HERE / "latency_at_concurrency_crosscheck.json").write_text(json.dumps(crosscheck(), indent=1, default=str))
        return
    if a.report:
        report()
        return
    if a.adaptive:
        run_adaptive(a.workers, a.wait, tuple(s for s in a.sizes.split(",") if s) or SIZES, tuple(int(s) for s in a.seeds.split(",") if s) or SEEDS,
                     [d for d in a.designs.split(",") if d])
        return
    counts = tuple(int(x) for x in a.counts.split(",")) if a.counts else COUNTS
    main_run(a.workers, a.wait, a.plan, counts, tuple(s for s in a.sizes.split(",") if s) or SIZES, tuple(int(s) for s in a.seeds.split(",") if s) or SEEDS,
             [d for d in a.designs.split(",") if d])


if __name__ == "__main__":
    main()
