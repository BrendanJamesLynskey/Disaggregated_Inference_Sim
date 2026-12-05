"""The coding corner under the per-stage pipeline model and under other model shapes (brief INV-21).

    python examples/coding_corner.py --phase stages --wait   # speed-first with --pipeline stages, 70B coding shapes, 6 shares, seeds 1 and 2
    python examples/coding_corner.py --phase shapes --wait   # deepseek-v3-shape and mixtral-8x22b, coding shape and 99:1, 3 shares, seed 1
    python examples/coding_corner.py --phase ladder --wait --n-max 10240   # the KV ladder's speed-first brackets with a higher ceiling (1 worker)
    python examples/coding_corner.py --report                # examples/coding_corner.json from the caches, no simulation

Run it only while the machine has room (load under 6, more than 12 GB available; ``--wait`` polls) and under
``systemd-run --user --scope -p MemoryMax=8G nice``; at most 2 workers, 1 above a ceiling of 2,560 sessions.

Method. Rung R4 (the system-level simulator; nothing measured on hardware). Every bracket is INV-19's bracketing probe
(``capacity_bisect.bisect_capacity``) scored with ``score(extrapolate=False)``, the same price rule as INV-20. Task 1: the speed-first design
of INV-15 run with ``Parallel.pipeline = "stages"`` (INV-18's per-stage pipeline: every stage a server, micro-batches moving stage to stage)
at the coding shape (input to output 309 to 1) and the next shape (99 to 1), six tool shares, seeds 1 and 2; the capacity-first side is
INV-20's bracket of the same cell and seed. Task 2: INV-16's model shapes ``moe-mla`` (deepseek-v3-shape) and ``moe-gqa`` (mixtral-8x22b)
at those two shapes, tool shares 2%, 30% and 90%, seed 1, both designs, and the KV-scale ladder of INV-16 (1, 1/2, 1/4, 1/8, 1/16 of
dense per token) at the coding shape, 2% tool share, with a ceiling above INV-20's 2,560 sessions. Jobs identical to earlier ones are
answered from the earlier caches; every other run is simulated here and appended to ``coding_corner_cache.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import capacity_bisect as cb  # noqa: E402
import corrected_map as cm  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import model_churn as mc  # noqa: E402
import probe_audit as pa  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import clean, job_id, load_cache  # noqa: E402

CACHE = HERE / "coding_corner_cache.jsonl"
STAGE_BRACKETS = HERE / "coding_corner_stages_brackets.jsonl"
SHAPE_BRACKETS = HERE / "coding_corner_shapes_brackets.jsonl"
LADDER_BRACKETS = HERE / "coding_corner_ladder_brackets.jsonl"
OUT = HERE / "coding_corner.json"
PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv21.log")
TS = [0.0, 0.2]                                  # input to output 309 to 1 and 99 to 1
SEEDS = [1, 2]
SHAPE_NAMES = ["moe-mla", "moe-gqa"]             # deepseek-v3-shape, mixtral-8x22b
SHAPE_SHARES = [0.02, 0.30, 0.90]
STAGE_NMAX = 2560


def say(msg: str) -> None:
    with open(PROGRESS, "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


def make_cache() -> dict:
    cache = cm.make_cache()
    for f in (cm.STAGE_CACHE, CACHE):
        cache.update(load_cache(f))
    return cache


def cell_of(t: float, share: float) -> tuple:
    return (cm.cell_name("70b", t, share), "70b", t, share, None)


def append(path, obj):
    cm._append(path, obj)


# ─────────────────────────────────────────────── task 1: per-stage model ──
def run_stage_task(arg: tuple) -> dict:
    import stage_fill as sf
    t, share, seed, wait = arg
    cell = cell_of(t, share)
    cache = make_cache()
    run = cm.Runner(cache, wait, sim=cm.stage_sim, path=CACHE)
    src = cm.src_of(cache, cell, seed)
    base = dict(pa.base_of(cell, "speed", src, seed), **sf.PIPELINE)
    t0 = time.time()
    light = run(pa.with_seed(dict(sf.light_job(cell[1], src), stage=18), seed))
    res = cb.bisect_capacity(run, base, n_max=STAGE_NMAX)
    rec = res["record"]
    out = {"key": cm.task_key(cell, seed, "speed", True), "cell": cell[0], "size": "70b", "t": t, "share": share, "seed": seed, "design": "speed",
           "model": "per-stage pipeline (INV-18)", "n_max": STAGE_NMAX, "light_latency_p50_s": light.get("latency_p50"), "status": res["status"],
           "lo": res["lo"], "hi": res["hi"], "runs": res["runs"], "seconds": round(time.time() - t0, 1)}
    if rec is not None:
        s = mh.score(rec, u_max=min(mh.U_MAX, rec["busy_frac"]), extrapolate=False)
        ex = rec.get("extra") or {}
        out.update(usd_per_task=s.get("usd_total") if s["meets_slo"] else None, sessions_per_chip=s.get("sessions_per_chip"),
                   sessions_in_progress=rec.get("concurrent_sessions"), devices=rec.get("devices"), busy_frac=rec.get("busy_frac"),
                   usd_capital=s.get("usd_capital"), usd_energy=s.get("usd_energy"), meets_target=s["meets_slo"], limit=s.get("limit"),
                   slo_at_probe=rec.get("slo_attainment"), kv_peak_frac=rec.get("kv_peak_frac"),
                   extra={k: ex.get(k) for k in ("stage_busy_frac_bottleneck", "stage_busy_frac_mean", "stage_imbalance", "link_busy_frac_run",
                                                 "micro_batches_in_flight_mean", "microbatch_target", "pp", "kv_blocked", "row_blocked", "preemptions",
                                                 "itl_p50_s", "itl_p95_s", "ttft_p50_s", "ttft_p95_s", "decode_rows_per_launch")})
    append(STAGE_BRACKETS, out)
    return out


def stage_tasks() -> list[tuple]:
    return [(t, sh, seed) for t in TS for seed in SEEDS for sh in sv.S_GRID]    # coding shape first, then 99 to 1; seed 1 before seed 2


# ──────────────────────────────────────────────── task 2: model shapes ──
def run_shape_task(arg: tuple) -> dict:
    shape, t, share, design, wait = arg
    cache = make_cache()
    run = cm.Runner(cache, wait, path=CACHE)
    key = f"{shape}|{t:g}|{share:g}|{design}"
    rec0 = {"key": key, "shape": shape, "t": t, "share": share, "design": design, "seed": 1, "n_max": cb.N_MAX}
    try:
        mc.job_for(shape, design, mc.pt(t, 1.0, share), "probe")
    except ValueError as e:
        out = dict(rec0, status="not_fitted", note=str(e), lo=None, hi=None)
        append(SHAPE_BRACKETS, out)
        return out
    run(mc.cal_job(shape, t))
    w = mc.wait_for_share(cache, shape, t, share)
    src = mc.pt(t, w, share)
    t0 = time.time()
    light = run(mc.job_for(shape, design, src, "light"))
    base = {k: v for k, v in mc.job_for(shape, design, src, "probe").items() if k not in ("rate", "n", "stage")}
    res = cb.bisect_capacity(run, base)
    out = dict(rec0, wait_ms=w, light_latency_p50_s=light.get("latency_p50"), seconds=round(time.time() - t0, 1), **cm.summarise(res))
    append(SHAPE_BRACKETS, out)
    return out


def shape_tasks() -> list[tuple]:
    return [(sh, t, s, d) for t in TS for sh in SHAPE_NAMES for s in SHAPE_SHARES for d in cm.DESIGNS]


def run_ladder_task(arg: tuple) -> dict:
    scale, design, wait, n_max = arg
    cache = make_cache()
    run = cm.Runner(cache, wait, path=CACHE)
    src = cm.ladder_src(cache)
    base = {k: v for k, v in mc.job_for("dense-gqa", design, src, "probe", scale).items() if k not in ("rate", "n", "stage")}
    t0 = time.time()
    light = run(mc.job_for("dense-gqa", design, src, "light", scale))
    res = cb.bisect_capacity(run, base, n_max=n_max)
    out = {"key": f"ladder|{scale}|{design}", "n_max": n_max, "scale": scale, "design": design, "light_latency_p50_s": light.get("latency_p50"),
           "seconds": round(time.time() - t0, 1), **cm.summarise(res)}
    append(LADDER_BRACKETS, out)
    return out


# ───────────────────────────────────────────────────────── report ──
def build() -> dict:
    """The records of the three phases (the later line of a key replaces the earlier), with the caches' size; ratios are made in the lab's generator."""
    hist: dict = {}
    for line in LADDER_BRACKETS.read_text().splitlines() if LADDER_BRACKETS.exists() else []:
        if line.strip():
            r = json.loads(line)
            hist.setdefault(r["key"], []).append(r)
    out = {"meta": {"rung": "R4 (system-level simulation; nothing measured on hardware)", "probe": "bracketing probe (capacity_bisect)", "stage_n_max": STAGE_NMAX,
                    "t_values": TS, "seeds": SEEDS, "shares": sv.S_GRID, "shape_shares": SHAPE_SHARES, "shapes": SHAPE_NAMES,
                    "runs_in_cache": len(load_cache(CACHE)), "ladder_attempts": {k: [(r["n_max"], r["status"]) for r in v] for k, v in hist.items()}},
           "stages": sorted(cm.load_brackets(STAGE_BRACKETS).values(), key=lambda r: (r["t"], r["seed"], r["share"])),
           "shapes": list(cm.load_brackets(SHAPE_BRACKETS).values()),
           "ladder": list(cm.load_brackets(LADDER_BRACKETS).values())}
    OUT.write_text(json.dumps(clean(out), indent=1, sort_keys=True) + "\n")
    return out


# ─────────────────────────────────────────────────────────── driver ──
def fmt(r: dict) -> str:
    return f"{r['status']} lo {r.get('lo')} hi {r.get('hi')}, ${r.get('usd_per_task') or 0:.4f} a task, {r.get('seconds', 0):.0f} s"


def drive(fn, jobs: list[tuple], workers: int, label: str, namer) -> None:
    n, t0, last = 0, time.time(), time.time()
    say(f"{label}: {len(jobs)} brackets to run, {workers} workers [0 of {len(jobs)}]")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, j): j for j in jobs}
        pending = set(futs)
        while pending:
            for f in [f for f in pending if f.done()]:
                pending.discard(f)
                try:
                    r = f.result()
                except Exception as e:  # noqa: BLE001
                    say(f"ERROR {label} {namer(futs[f])}: {e!r}")
                    continue
                n += 1
                say(f"{label} {namer(futs[f])}: {fmt(r)} [{n} of {len(jobs)}]")
            if time.time() - last > 900:
                say(f"heartbeat {label}: {n} of {len(jobs)} done, {(time.time() - t0) / 60:.0f} min, {len(pending)} outstanding")
                last = time.time()
            time.sleep(5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["stages", "shapes", "ladder"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--n-max", type=int, default=10240)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        build()
        return
    w = min(a.workers, 2)
    if a.phase == "stages":
        done = cm.load_brackets(STAGE_BRACKETS)
        jobs = [(t, s, seed, a.wait) for t, s, seed in stage_tasks() if cm.task_key(cell_of(t, s), seed, "speed", True) not in done]
        drive(run_stage_task, jobs, w, "stages", lambda j: f"t={j[0]:g} {int(j[1] * 100)}% seed {j[2]}")
    elif a.phase == "shapes":
        done = cm.load_brackets(SHAPE_BRACKETS)
        jobs = [j + (a.wait,) for j in shape_tasks() if f"{j[0]}|{j[1]:g}|{j[2]:g}|{j[3]}" not in done]
        drive(run_shape_task, jobs, w, "shapes", lambda j: f"{j[0]} t={j[1]:g} {int(j[2] * 100)}% {j[3]}")
    else:
        done = cm.load_brackets(LADDER_BRACKETS)
        jobs = [(sc, "speed", a.wait, a.n_max) for sc in mc.SCALES
                if not (done.get(f"ladder|{sc}|speed") and (done[f"ladder|{sc}|speed"]["status"] == "bracketed" or done[f"ladder|{sc}|speed"]["n_max"] >= a.n_max))]
        drive(run_ladder_task, jobs, 1, f"ladder (ceiling {a.n_max})", lambda j: f"KV scale {j[0]}")


if __name__ == "__main__":
    main()
