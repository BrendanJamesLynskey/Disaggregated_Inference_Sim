"""The speed-first against capacity-first map, re-run with the bracketing capacity probe (brief INV-20).

    python examples/corrected_map.py --plan                 # what would run: tasks, cached runs, no simulation
    python examples/corrected_map.py --wait                 # the brackets -> corrected_map_cache.jsonl, corrected_map_brackets.jsonl
    python examples/corrected_map.py --phase stages --wait  # the per-stage cross-check (INV-18's model) at two anchor cells
    python examples/corrected_map.py --report               # examples/corrected_map.json from the caches, no simulation

Run it only while the machine has room (load under 6, more than 12 GB available; ``--wait`` polls) and under
``systemd-run --user --scope -p MemoryMax=8G nice``; at most 2 workers.

Method. Rung R4 (the system-level simulator; nothing measured on hardware). INV-15's map (Llama-3-70B on the 6 x 6 grid of
input-to-output shape and tool share, 8B on a 3 x 3 sub-grid, and the measured presets ``agent``, ``agent-measured`` and ``agent-public``),
each cell scored for the capacity-first design (four HBM3e stacks) and the speed-first design (1 GiB SRAM plus HBM for KV, pipeline
overlap at M = pp) with the bracketing probe of INV-19 (``capacity_bisect.bisect_capacity``: the largest session count that meets the 90%
latency target, a measured run on each side, ``score(extrapolate=False)``). Jobs are INV-15's, INV-16's and INV-19's own (same job
identity, so their cached runs answer); any other probe is simulated here. Seeds 1 and 2 (INV-16's second seed is the cached one).
Cells run in the order of ``cell_order``: the corners and anchors first, then row by row, so a stopped run leaves a usable map. Each finished
bracket is appended to ``corrected_map_brackets.jsonl`` at once.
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
import probe_audit as pa  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import clean, job_id, load_cache  # noqa: E402

CACHE = HERE / "corrected_map_cache.jsonl"
BRACKETS = HERE / "corrected_map_brackets.jsonl"
STAGE_BRACKETS = HERE / "corrected_map_stages_brackets.jsonl"
STAGE_CACHE = HERE / "corrected_map_stages_cache.jsonl"
OUT = HERE / "corrected_map.json"
LOG = HERE / "corrected_map.log"
PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv20.log")
READ_ONLY = ["speed_vs_capacity_cache.jsonl", "model_churn_cache.jsonl", "memory_hierarchy_cache.jsonl", "probe_audit_cache.jsonl",
             "three_workloads_cache.jsonl"]
SEEDS = [1, 2]
DESIGNS = ("capacity", "speed")
PRESETS = ["agent", "agent-measured", "agent-public"]
T8, S8 = [0.0, 0.6, 1.0], [0.02, 0.30, 0.90]          # the 8B sub-grid (3 x 3, a subset of INV-15's 6 x 6, seed 1)
STAGE_CELLS = [("70B coding anchor, 10% tool share", "70b", 0.0, 0.10), ("70B reasoning anchor, 10% tool share", "70b", 1.0, 0.10)]


def cell_name(size: str, t, share, preset=None) -> str:
    return f"{size.upper()} `{preset}` preset" if preset else f"{size.upper()} shape t={t:g}, {int(round(share * 100))}% tool share"


def cell_order(size: str) -> list[tuple]:
    """(name, size, t, share, preset): corners, then the INV-19 anchors (t 0 and 1 at 50%), then the grid row by row (a row is one share)."""
    ts, ss = (T8, S8) if size == "8b" else (sv.T_GRID, sv.S_GRID)
    first = [(ts[0], ss[0]), (ts[0], ss[-1]), (ts[-1], ss[0]), (ts[-1], ss[-1])]
    if size == "70b":
        first += [(0.0, 0.50), (1.0, 0.50)]
    seen, out = set(), []
    for t, s in first + [(t, s) for s in ss for t in ts]:
        if (t, s) not in seen:
            seen.add((t, s))
            out.append((cell_name(size, t, s), size, t, s, None))
    return out


def src_of(cache: dict, cell: tuple, seed: int) -> dict | None:
    name, size, t, share, preset = cell
    if preset:
        return {"preset": preset}
    w = pa.wait_for(cache, size, t, share, seed)
    return None if w is None else pa.pt(t, w, share, seed)


# ───────────────────────────────────────────────────────── running ──
def make_cache() -> dict:
    cache: dict = {}
    for f in READ_ONLY:
        cache.update(load_cache(HERE / f))
    cache.update(load_cache(CACHE))
    return cache


def _append(path: Path, obj: dict) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(obj) + "\n").encode())
    finally:
        os.close(fd)


def say(msg: str) -> None:
    line = f"{time.strftime('%F %T')} {msg}"
    with open(PROGRESS, "a") as f:
        f.write(line + "\n")


class Runner:
    """A cached simulation shared by processes through the append-only cache file."""

    def __init__(self, cache: dict, wait: bool, sim=None, path: Path = CACHE):
        self.cache, self.wait, self.sim, self.path, self.recent, self.n_sim = cache, wait, sim or sv.worker, path, [], 0

    def __call__(self, job: dict) -> dict:
        jid = job_id(job)
        if jid in self.cache:
            return self.cache[jid]
        if self.wait:
            from agentic import wait_for_room
            wait_for_room(6 * 3600, lambda m: None, self.recent)
        _, r = self.sim(job)
        self.cache[jid] = r
        _append(self.path, {"id": jid, "result": clean(r)})
        self.recent.append((time.time(), r.get("seconds", 0.0)))
        self.n_sim += 1
        return r


def summarise(result: dict) -> dict:
    rec = result["record"]
    out = {"status": result["status"], "lo": result["lo"], "hi": result["hi"], "runs": result["runs"]}
    if rec is not None:
        s = cb.measured_score(result)
        out.update(usd_per_task=s.get("usd_total") if s["meets_slo"] else None, sessions_per_chip=s.get("sessions_per_chip"),
                   usd_capital=s.get("usd_capital"), usd_energy=s.get("usd_energy"), meets_target=s["meets_slo"], limit=s.get("limit"),
                   sessions_in_progress=rec.get("concurrent_sessions"), devices=rec.get("devices"), busy_frac=rec.get("busy_frac"),
                   slo_at_probe=rec.get("slo_attainment"), kv_peak_frac=rec.get("kv_peak_frac"), window=rec.get("window"),
                   chips_per_instance=rec.get("chips_per_instance"))
    return out


def task_key(cell: tuple, seed: int, design: str, stage: bool = False) -> str:
    return f"{cell[0]}|{seed}|{design}" + ("|stages" if stage else "")


def run_task(arg: tuple) -> dict:
    """One bracket (one cell, seed and design), in a worker process; its light-load run is made with it."""
    cell, seed, design, wait = arg[:4]
    n_max = arg[4] if len(arg) > 4 else cb.N_MAX
    cache = make_cache()
    run = Runner(cache, wait)
    src = src_of(cache, cell, seed)
    if src is None:
        calj = pa.cal_job(cell[1], cell[2], seed)
        run(calj)
        src = src_of(run.cache, cell, seed)
    t0 = time.time()
    light = run(pa.job_for(cell, design, src, "light", seed))
    res = cb.bisect_capacity(run, pa.base_of(cell, design, src, seed), n_max=n_max)
    rec = {"key": task_key(cell, seed, design), "n_max": n_max, "cell": cell[0], "size": cell[1], "t": cell[2], "share": cell[3], "preset": cell[4],
           "seed": seed, "design": design, "light_latency_p50_s": light.get("latency_p50"), "light_tool_share": light.get("tool_wait_frac"),
           "wait_ms": (src.get("point") or {}).get("wait_ms"), "simulated": run.n_sim, "seconds": round(time.time() - t0, 1),
           **summarise(res)}
    _append(BRACKETS, rec)
    return rec


def load_brackets(path: Path = BRACKETS) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


def tasks(sizes: list[str]) -> list[tuple]:
    out = []
    for size in sizes:
        cells = cell_order(size)
        if size == "70b":
            out += [(c, 1, d) for c in cells for d in DESIGNS]
            out += [((f"70B `{p}` preset", "70b", None, None, p), 1, d) for p in ("agent-measured", "agent-public", "agent") for d in DESIGNS]
            out += [(c, 2, d) for c in cells for d in DESIGNS]
            out += [((f"70B `{p}` preset", "70b", None, None, p), 2, d) for p in ("agent-measured", "agent-public", "agent") for d in DESIGNS]
        else:
            out += [(c, 1, d) for c in cells for d in DESIGNS]
    return out


def ratio_of(done: dict, cell: tuple, seed: int):
    c, s = done.get(task_key(cell, seed, "capacity")), done.get(task_key(cell, seed, "speed"))
    if c and s and c.get("usd_per_task") and s.get("usd_per_task"):
        return s["usd_per_task"] / c["usd_per_task"]
    return None


def main_run(sizes: list[str], workers: int, wait: bool, plan: bool) -> None:
    todo_all = tasks(sizes)
    done = load_brackets()
    todo = [t for t in todo_all if task_key(t[0], t[1], t[2]) not in done]
    say(f"plan: {len(todo_all)} brackets, {len(todo_all) - len(todo)} already done, {len(todo)} to run, {workers} workers [0 of {len(todo)}]")
    if plan:
        cache = make_cache()
        miss = 0
        for c, seed, d in todo[:400]:
            src = src_of(cache, c, seed)
            if src is None:
                print("no calibration for", c[0], seed)
                continue
            j = pa.job_for(c, d, src, "light", seed)
            if job_id(j) not in cache:
                miss += 1
                print("light not cached:", c[0], seed, d)
            p = pa.job_for(c, d, src, "probe", seed)
            if job_id(p) not in cache:
                print("probe not cached:", c[0], seed, d)
        print(len(todo), "to run;", miss, "light runs missing")
        return
    t0, n = time.time(), 0
    pending_cells: dict = {}
    last_beat = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_task, (c, seed, d, wait)): (c, seed, d) for c, seed, d in todo}
        beat = 300
        outstanding = set(futs)
        while outstanding:
            finished = [f for f in list(outstanding) if f.done()]
            for f in finished:
                outstanding.discard(f)
                c, seed, d = futs[f]
                try:
                    r = f.result()
                except Exception as e:  # noqa: BLE001
                    say(f"ERROR {c[0]} seed {seed} {d}: {e!r}")
                    continue
                n += 1
                done[r["key"]] = r
                msg = f"cell {c[0]} seed {seed} {d}: {r['status']} lo {r['lo']} hi {r['hi']}, ${r.get('usd_per_task') or 0:.4f} a task, {r['seconds']:.0f} s"
                ratio = ratio_of(done, c, seed)
                if ratio is not None:
                    msg += f"; speed/capacity {ratio:.2f}x (cell done)"
                say(f"{msg} [{n} of {len(todo)}]")
            if time.time() - last_beat > beat:
                say(f"heartbeat: {n} of {len(todo)} brackets done, {(time.time() - t0) / 60:.0f} min, {len(outstanding)} outstanding")
                last_beat = time.time()
            time.sleep(5)
    say(f"batch finished: {n} brackets in {(time.time() - t0) / 60:.0f} min [{n} of {len(todo)}]")


def main_extend(workers: int, wait: bool, n_max: int, keys: list | None = None, no_ladder: bool = False) -> None:
    """The speed-first brackets that met the target at the 2,560-session ceiling, again with a higher ceiling (the earlier record is kept; the later line of the same key replaces it in the report)."""
    done = load_brackets()
    cells = {c[0]: c for s in ("70b", "8b") for c in cell_order(s)}
    todo = [(cells[r["cell"]], r["seed"], r["design"]) for r in done.values() if r["status"] == "unbracketed" and r.get("n_max", cb.N_MAX) < n_max and (not keys or r["key"] in keys)]
    ld_done = load_brackets(LADDER_BRACKETS)
    ltodo = [(r["scale"], r["design"]) for r in ld_done.values() if r["status"] == "unbracketed" and r.get("n_max", cb.N_MAX) < n_max and not no_ladder and not keys]
    say(f"extend: {len(todo)} map and {len(ltodo)} ladder unbracketed speed-first brackets re-run with a ceiling of {n_max} sessions [0 of {len(todo) + len(ltodo)}]")
    n = 0
    with ProcessPoolExecutor(max_workers=min(workers, 2)) as ex:
        futs = {ex.submit(run_task, (c, seed, d, wait, n_max)): (c, seed, d) for c, seed, d in todo}
        futs.update({ex.submit(run_ladder_task, (sc, d, wait, n_max)): None for sc, d in ltodo})
        for f in as_completed(futs):
            r = f.result()
            n += 1
            r.setdefault("cell", f"ladder KV scale {r.get('scale')}")
            r.setdefault("seed", 1)
            say(f"extend {r['cell']} seed {r['seed']} {r['design']}: {r['status']} lo {r['lo']} hi {r['hi']}, ${r.get('usd_per_task') or 0:.4f} a task, {r['seconds']:.0f} s [{n} of {len(todo) + len(ltodo)}]")


# ───────────────────────────────────────────────── per-stage cross-check ──
def stage_sim(job: dict):
    import stage_fill as sf
    return job_id(job), sf.measure(job)


def run_stage_task(arg: tuple) -> dict:
    """The speed-first design under INV-18's per-stage pipeline, bracketed, at one cell and seed 1 (the capacity-first side is the map's)."""
    import stage_fill as sf
    cell, seed, wait = arg
    cache = make_cache()
    cache.update(load_cache(STAGE_CACHE))
    run = Runner(cache, wait, sim=stage_sim, path=STAGE_CACHE)
    src = src_of(cache, cell, seed)
    base = dict(pa.base_of(cell, "speed", src, seed), **sf.PIPELINE)
    t0 = time.time()
    light = run(dict(sf.light_job(cell[1], src), stage=18))
    res = cb.bisect_capacity(run, base, n_max=1280)
    rec = res["record"]
    out = {"key": task_key(cell, seed, "speed", True), "cell": cell[0], "size": cell[1], "seed": seed, "design": "speed", "model": "per-stage pipeline (INV-18)",
           "light_latency_p50_s": light.get("latency_p50"), "status": res["status"], "lo": res["lo"], "hi": res["hi"], "runs": res["runs"],
           "seconds": round(time.time() - t0, 1)}
    if rec is not None:
        s = mh.score(rec, u_max=min(mh.U_MAX, rec["busy_frac"]), extrapolate=False)
        out.update(usd_per_task=s.get("usd_total") if s["meets_slo"] else None, sessions_per_chip=s.get("sessions_per_chip"),
                   sessions_in_progress=rec.get("concurrent_sessions"), devices=rec.get("devices"), busy_frac=rec.get("busy_frac"),
                   stage_busy_frac_bottleneck=(rec.get("extra") or {}).get("stage_busy_frac_bottleneck"),
                   stage_busy_frac_mean=(rec.get("extra") or {}).get("stage_busy_frac_mean"), meets_target=s["meets_slo"])
    _append(STAGE_BRACKETS, out)
    return out


def main_stages(workers: int, wait: bool) -> None:
    done = load_brackets(STAGE_BRACKETS)
    todo = [c for c in STAGE_CELLS if task_key(c + (None,), 1, "speed", True) not in done]
    say(f"stages: {len(todo)} per-stage brackets to run [0 of {len(todo)}]")
    n = 0
    with ProcessPoolExecutor(max_workers=min(workers, 2)) as ex:
        futs = [ex.submit(run_stage_task, (c + (None,), 1, wait)) for c in todo]
        for f in as_completed(futs):
            r = f.result()
            n += 1
            say(f"stages cell {r['cell']}: {r['status']} lo {r['lo']} hi {r['hi']}, ${r.get('usd_per_task') or 0:.4f} a task, {r['seconds']:.0f} s [{n} of {len(todo)}]")


# ───────────────────────────────────────────────── INV-16's KV ladder ──
LADDER_BRACKETS = HERE / "corrected_map_ladder_brackets.jsonl"


def ladder_src(cache: dict) -> dict:
    """INV-16's one ladder cell: shape t = 0, 90% tool share, seed 1 (its wait is the map's)."""
    return pa.pt(0.0, pa.wait_for(cache, "70b", 0.0, 0.90, 1), 0.90, 1)


def run_ladder_task(arg: tuple) -> dict:
    import model_churn as mc
    scale, design, wait = arg[:3]
    n_max = arg[3] if len(arg) > 3 else cb.N_MAX
    cache = make_cache()
    cache.update(load_cache(HERE / "model_churn_cache.jsonl"))
    run = Runner(cache, wait)
    src = ladder_src(cache)
    base = {k: v for k, v in mc.job_for("dense-gqa", design, src, "probe", scale).items() if k not in ("rate", "n", "stage")}
    t0 = time.time()
    light = run(mc.job_for("dense-gqa", design, src, "light", scale))
    res = cb.bisect_capacity(run, base, n_max=n_max)
    out = {"key": f"ladder|{scale}|{design}", "n_max": n_max, "scale": scale, "design": design, "light_latency_p50_s": light.get("latency_p50"),
           "seconds": round(time.time() - t0, 1), **summarise(res)}
    _append(LADDER_BRACKETS, out)
    return out


def main_ladder(workers: int, wait: bool) -> None:
    import model_churn as mc
    done = load_brackets(LADDER_BRACKETS)
    todo = [(sc, d) for sc in mc.SCALES for d in DESIGNS if f"ladder|{sc}|{d}" not in done]
    say(f"ladder: {len(todo)} KV-ladder brackets to run [0 of {len(todo)}]")
    n = 0
    with ProcessPoolExecutor(max_workers=min(workers, 2)) as ex:
        futs = [ex.submit(run_ladder_task, (sc, d, wait)) for sc, d in todo]
        for f in as_completed(futs):
            r = f.result()
            n += 1
            say(f"ladder KV scale {r['scale']} {r['design']}: {r['status']} lo {r['lo']} hi {r['hi']}, ${r.get('usd_per_task') or 0:.4f} a task, {r['seconds']:.0f} s [{n} of {len(todo)}]")


# ───────────────────────────────────────────────────────── report ──
def gmean(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def cv(xs):
    xs = [x for x in xs if x]
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 / m


LIGHT_KEYS = ("latency_p50", "tool_wait_frac", "tok_s_user_p50", "time_split_s", "chips_per_instance", "tp", "pp", "devices")


def light_of(cache: dict, cell: tuple, design: str, seed: int) -> dict:
    """The light-load run of a cell and design (0.1 sessions per second, 12 sessions): the fields the write-up and the site use."""
    src = src_of(cache, cell, seed)
    r = cache.get(job_id(pa.job_for(cell, design, src, "light", seed))) if src else None
    return {k: r.get(k) for k in LIGHT_KEYS} if r and "error" not in r else {}


def cell_entry(done: dict, cell: tuple, seeds: list[int], cache: dict) -> dict:
    per = {}
    for seed in seeds:
        c, s = done.get(task_key(cell, seed, "capacity")), done.get(task_key(cell, seed, "speed"))
        if not (c and s):
            continue
        c, s = dict(c, light=light_of(cache, cell, "capacity", seed)), dict(s, light=light_of(cache, cell, "speed", seed))
        r = ratio_of(done, cell, seed)
        parity = None
        if s.get("usd_capital") and c.get("usd_per_task") is not None and s.get("usd_energy") is not None:
            parity = (c["usd_per_task"] - s["usd_energy"]) / s["usd_capital"]
        per[str(seed)] = {"capacity": c, "speed": s, "cost_ratio_speed_over_capacity": r, "speed_price_fraction_for_cost_parity": parity,
                          "latency_ratio_speed_over_capacity": (s["light_latency_p50_s"] / c["light_latency_p50_s"]
                                                                if s.get("light_latency_p50_s") and c.get("light_latency_p50_s") else None)}
    rs = [v["cost_ratio_speed_over_capacity"] for v in per.values()]
    ls = [v["latency_ratio_speed_over_capacity"] for v in per.values()]
    ratio = None
    if cell[4]:
        from disagg_sim.workload import AGENT_WORKLOADS
        tk = AGENT_WORKLOADS[cell[4]].tasks()
        ratio = sum(x["new_input_tokens"] + x["prefix_reused_tokens"] for t in tk for x in t["steps"]) / sum(x["output_tokens"] for t in tk for x in t["steps"])
    elif cell[2] is not None:
        from disagg_sim import reasoning as rsn
        ratio = rsn.ratio_of(rsn.reasoning_tasks(cell[2], 48, 1))
    return {"cell": cell[0], "t": cell[2], "share": cell[3], "preset": cell[4], "input_to_output": ratio, "seeds": per,
            "cost_ratio_gmean": gmean(rs), "cost_ratio_min": min([r for r in rs if r], default=None),
            "cost_ratio_max": max([r for r in rs if r], default=None), "cost_ratio_cv": cv(rs),
            "latency_ratio_gmean": gmean(ls), "n_seeds": len(per)}


def build() -> dict:
    done = load_brackets()
    cache = make_cache()
    out = {"meta": {"rung": "R4 (system-level simulation; nothing measured on hardware)", "seeds": SEEDS, "probe": "bracketing probe (capacity_bisect)",
                    "designs": sv.DESIGNS, "stack": mh.STACK, "t_grid": sv.T_GRID, "s_grid": sv.S_GRID, "t_grid_8b": T8, "s_grid_8b": S8,
                    "n_brackets": len(done), "n_not_bracketed": sum(1 for r in done.values() if r["status"] != "bracketed"),
                    "n_extended": sum(1 for r in done.values() if r.get("n_max", cb.N_MAX) > cb.N_MAX),
                    "runs_in_cache": len(cache)}, "sizes": {}}
    for size in ("70b", "8b"):
        cells = cell_order(size)
        if size == "70b":
            cells += [(f"70B `{p}` preset", "70b", None, None, p) for p in PRESETS]
        ents = [cell_entry(done, c, SEEDS if size == "70b" else [1], cache) for c in cells]
        ents = [e for e in ents if e["n_seeds"]]
        if ents:
            out["sizes"][size] = {"cells": ents}
    hist: dict = {}
    for line in BRACKETS.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            hist.setdefault(r["key"], []).append(r)
    drops = [1 - v[-1]["usd_per_task"] / v[0]["usd_per_task"] for v in hist.values() if len(v) > 1 and v[0].get("usd_per_task") and v[-1].get("usd_per_task")]
    out["meta"]["ext_drop"] = [min(drops), max(drops)] if drops else [0.0, 0.0]
    st = load_brackets(STAGE_BRACKETS)
    out["stages"] = list(st.values())
    lad = load_brackets(LADDER_BRACKETS)
    out["ladder"] = list(lad.values())
    OUT.write_text(json.dumps(clean(out), indent=1, sort_keys=True) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="map", choices=["map", "stages", "ladder", "extend"])
    ap.add_argument("--only", default="70b,8b")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--n-max", type=int, default=20480)
    ap.add_argument("--keys", default="", help="extend phase: only these bracket keys (semicolon list), e.g. '70B shape t=0, 90% tool share|2|speed'")
    ap.add_argument("--no-ladder", action="store_true", help="extend phase: leave the KV-ladder brackets alone")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        build()
        return
    if a.phase == "stages":
        main_stages(a.workers, a.wait)
    elif a.phase == "extend":
        main_extend(a.workers, a.wait, a.n_max, [k for k in a.keys.split(";") if k], a.no_ladder)
    elif a.phase == "ladder":
        main_ladder(a.workers, a.wait)
    else:
        main_run(a.only.split(","), min(a.workers, 2), a.wait, a.plan)


if __name__ == "__main__":
    main()
