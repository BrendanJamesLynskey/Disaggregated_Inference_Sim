"""INV-08's design points re-run with the bracketing capacity probe (brief INV-36).

    python examples/inv08_bracketed.py --plan                # what would run: configurations, cached runs, no simulation
    python examples/inv08_bracketed.py --stage a --wait      # the best configuration of each placement and baseline per cell
    python examples/inv08_bracketed.py --stage b --wait      # the other shortlisted configurations (KV placement pairs)
    python examples/inv08_bracketed.py --report              # examples/inv08_bracketed.json from the caches, no simulation
    python examples/inv08_bracketed.py --set inv38 --seed 2 --wait   # INV-38: another seed of the four-stack chip, H100, B200 and the best SRAM placement per cell
    python examples/inv08_bracketed.py --set inv38 --seed 2 --report # examples/inv08_bracketed_seed2.json
    python examples/inv08_bracketed.py --set inv41 --seed 2 --stage all --placements h100,b200,hbm-1 --wait   # INV-41: the remaining placements at another seed
    python examples/inv08_bracketed.py --set inv44 --seed 2 --stage all --wait   # INV-44: the seed-1 no-pass configurations at another seed
    python examples/inv08_bracketed.py --light-only --seed 2 --models llama3-70b --presets agent-measured --wait   # INV-44: light-load runs of seed-2 brackets that have none

Run it only while the machine has room (load under 6, more than 12 GB available; ``--wait`` polls) and under
``systemd-run --user --scope -p MemoryMax=6G nice -n 15``; at most 2 workers.

Method. Rung R4 (the system-level simulator; nothing measured on hardware). INV-08's screen (``memory_hierarchy.py``: 3 models x 2 agent
workloads, seven weight placements of one generic chip family, H100 and B200, INV-06's best software stack on) is not repeated: its
shortlist of the two best configurations of every placement per cell (stage 4's jobs, speculative variants left out) is taken as it is,
and each configuration's capacity is found with INV-19's bracketing probe (``capacity_bisect.bisect_capacity``: the largest session count
that meets the 90% latency target, a measured run on each side, ``score(extrapolate=False)``). The probe starts at INV-08's own session
count (40, or 60 for ``agent-measured``) so that its cached run answers, and its low probes (16, 8, 4) answer where the counts coincide.
Seed 1 (``agentic.SEED``) unless ``--seed N`` is given (INV-38: the ``seed`` key of a job changes the generated tasks and arrival times;
seed 1 keeps the job without the key, so INV-36's cached runs answer). A light-load run of every configuration (0.1 sessions/s, 12 sessions) gives the task latency of the
design when it is not loaded, the latency INV-20 reports.

Stage a is the configuration of each placement that INV-08's probe scored cheapest (the one INV-08 reported; the screen's best when no
probe met the target); stage b is the other shortlisted configuration of each placement, so that matched pairs of KV placement exist.
Every bracket is appended to ``inv08_bracketed_brackets.jsonl`` at once. Opt-in and additive: nothing in ``memory_hierarchy.py`` changes.

INV-38 (``--set inv38 --seed N``): the configurations that decide the four-stack chip against the best GPU, again at another seed: both shortlisted
configurations of the four-stack chip (``hbm-4``), stage a of H100 and B200, and the configuration INV-36 found cheapest of the best SRAM placement
of each cell (``INV38_SRAM``). The light-load run is skipped for a seed other than 1 (``--light`` makes it).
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
import memory_hierarchy_report as rep  # noqa: E402
from agentic import PARETO_N, SEED, clean, job_id, load_cache  # noqa: E402

CACHE = HERE / "inv08_bracketed_cache.jsonl"
BRACKETS = HERE / "inv08_bracketed_brackets.jsonl"
OUT = HERE / "inv08_bracketed.json"
PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv36.log")
PROGRESS_INV41 = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv41.log")
PROGRESS_INV38 = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv38.log")
READ_ONLY = ["memory_hierarchy_cache.jsonl"]
LIGHT_RATE, LIGHT_N = 0.1, 12
HEAVY = ("sram-only", "sram+hbm-kv", "sram+lpddr-kv")      # brackets of hundreds of sessions: minutes a run
# INV-38: the cheapest SRAM placement of each cell in INV-36 (simulator rule) and the configuration that gave it: (placement, sram_gib, kv)
INV38_SRAM = {("llama3-8b", "agent"): ("sram-cache+hbm", 0.25, "native"), ("llama3-8b", "agent-measured"): ("sram-cache+hbm", 0.25, "native"),
              ("llama3-70b", "agent"): ("sram+hbm-kv", 1.0, "native"), ("llama3-70b", "agent-measured"): ("sram+hbm-kv", 1.0, "park-host"),
              ("mixtral-8x7b", "agent"): ("sram-cache+hbm", 0.25, "native"), ("mixtral-8x7b", "agent-measured"): ("sram-cache+hbm", 0.25, "native")}
SEED_NOW = SEED          # the seed of this process (set by --seed)
WHICH_NOW = "all"


def say(msg: str) -> None:
    with open(PROGRESS_INV41 if WHICH_NOW in ("inv41", "inv44") else PROGRESS if SEED_NOW == SEED else PROGRESS_INV41, "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


def make_cache() -> dict:
    cache: dict = {}
    for f in READ_ONLY:
        cache.update(load_cache(HERE / f))
    cache.update(load_cache(CACHE))
    return cache


def plan_cache() -> dict:
    """INV-08's own caches only: the stage of a configuration (a: the one INV-08 reported) must not move as bracketed runs are added."""
    cache: dict = {}
    for f in READ_ONLY:
        cache.update(load_cache(HERE / f))
    return cache


def _append(path: Path, obj: dict) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(obj) + "\n").encode())
    finally:
        os.close(fd)


class Runner:
    """A cached simulation shared by processes through the append-only cache file."""

    def __init__(self, cache: dict, wait: bool):
        self.cache, self.wait, self.recent, self.n_sim = cache, wait, [], 0

    def __call__(self, job: dict) -> dict:
        jid = job_id(job)
        if jid in self.cache:
            return self.cache[jid]
        if self.wait:
            from agentic import wait_for_room
            wait_for_room(6 * 3600, lambda m: None, self.recent)
        _, r = mh.worker(job)
        self.cache[jid] = r
        _append(CACHE, {"id": jid, "result": clean(r)})
        self.recent.append((time.time(), r.get("seconds", 0.0)))
        self.n_sim += 1
        return r


# ───────────────────────────────────────────────────────── the configurations ──
def base_of(job: dict) -> dict:
    return {k: v for k, v in job.items() if k not in ("rate", "n", "stage")}


def plan_configs(cache: dict | None = None) -> list[dict]:
    """[{cell, stage, base, label}]: INV-08's shortlisted configurations (primary software stack), stage a (the one INV-08 reported per
    placement) first. ``base`` is a job without rate, n and stage."""
    cache = cache or make_cache()
    j1 = mh.stage1_jobs(False)
    sl = mh.shortlist(cache, j1, top=2)
    s4 = rep.gather(cache, 4)
    for k, v in rep.gather(cache, 5).items():
        s4.setdefault(k, []).extend(v)
    out = []
    for (model, preset), items in sorted(sl.items()):
        items = [j for j in items if j.get("stack", mh.STACK) == mh.STACK]
        best = rep.best_per_placement(s4, model, preset)          # placement -> (cost, key, rec, score) as INV-08 reported it
        by_plc: dict[str, list[dict]] = {}
        for j in items:
            by_plc.setdefault(j["placement"], []).append(j)
        for plc, js in by_plc.items():
            reported = best.get(plc)
            first = None
            if reported is not None:
                k = reported[1]
                first = next((j for j in js if (j["sram_gib"], j["kv"]) == (k[3], k[4])), None)
            first = first or js[0]
            for j in js:
                out.append(dict(model=model, preset=preset, placement=plc, stage="a" if j is first else "b", base=base_of(j)))
    out.sort(key=lambda c: (c["stage"], c["model"], c["preset"], c["placement"]))
    return out


def label_of(c: dict) -> str:
    b = c["base"]
    sz = f" {b['sram_gib']:g} GiB" if b.get("sram_gib") else ""
    return f"{c['model']}|{c['preset']}|{b['placement']}{sz}|KV {b['kv']}"


def key_of(c: dict) -> str:
    b = c["base"]
    return f"{c['model']}|{c['preset']}|{b['placement']}|{b['sram_gib']}|{b['kv']}" + (f"|s{b['seed']}" if b.get("seed", SEED) != SEED else "")


def with_seed(c: dict, seed: int) -> dict:
    """The configuration with ``seed`` in its job (seed 1 is the job without the key, so the cached runs of INV-36 answer)."""
    return c if seed == SEED else dict(c, base=dict(c["base"], seed=seed))


def in_set(c: dict, which: str) -> bool:
    if which == "all":
        return True
    if which == "inv38":
        b = c["base"]
        if b["placement"] == "hbm-4":
            return True
        if b["placement"] in mh.BASELINES:
            return c["stage"] == "a"
        want = INV38_SRAM.get((c["model"], c["preset"]))
        return want is not None and (b["placement"], b["sram_gib"], b["kv"]) == want
    if which == "inv41":
        # INV-41: every configuration INV-36 bracketed at seed 1 that met the target at some count (the no-pass ones fail at 4 sessions; not repeated);
        # the INV-38 configurations are already done and skipped by key. Narrow with --models, --placements and --stage.
        old = load_brackets().get(key_of(dict(c, base={k: v for k, v in c["base"].items() if k != "seed"})))
        return old is None or old["status"] != "no-pass"
    if which == "inv44":
        # INV-44: the configurations that met the target at no count of 4 sessions or more at seed 1 (INV-41 left them seed 1 only; one run at 4 sessions
        # decides each). The configurations INV-41 and INV-38 ran are not in this set; nothing else is added.
        old = load_brackets().get(key_of(dict(c, base={k: v for k, v in c["base"].items() if k != "seed"})))
        return old is not None and old["status"] == "no-pass"
    raise ValueError(which)


def run_one(arg: tuple) -> dict:
    """One bracket (one configuration), in a worker process; its light-load run is made with it."""
    c, wait, light_run = arg
    cache = make_cache()
    run = Runner(cache, wait)
    t0 = time.time()
    light = run(dict(c["base"], rate=LIGHT_RATE, n=LIGHT_N, stage=1)) if light_run else {"error": "not run"}
    n0 = PARETO_N[c["preset"]]
    res = cb.bisect_capacity(run, c["base"], n0=n0)
    rec = res["record"]
    out = {"key": key_of(c), "seed": c["base"].get("seed", SEED), "stage": c["stage"], "model": c["model"], "preset": c["preset"], "placement": c["base"]["placement"],
           "sram_gib": c["base"]["sram_gib"], "kv": c["base"]["kv"], "n0": n0, "status": res["status"], "lo": res["lo"], "hi": res["hi"],
           "runs": res["runs"], "simulated": run.n_sim, "seconds": round(time.time() - t0, 1),
           "light": {k: light.get(k) for k in ("latency_p50", "latency_p95", "tok_s_user_p50", "success_rate", "slo_attainment")} if "error" not in light else {}}
    _append(BRACKETS, out)
    return out


def light_only(workers: int, wait: bool, seed: int, models: list[str], placements: list[str], presets: list[str], plan: bool) -> None:
    """INV-44: the light-load run (0.1 sessions/s, 12 sessions) of brackets that were made without one (seeds 2 and 3). Each bracket record is appended again
    with its ``light`` filled in (``load_brackets`` keeps the last record of a key); nothing else in it changes."""
    cfgs = {key_of(with_seed(c, seed)): with_seed(c, seed) for c in plan_configs(plan_cache())}
    done = load_brackets()
    todo = [(k, cfgs[k]) for k, b in sorted(done.items())
            if k in cfgs and b.get("seed", SEED) == seed and not b.get("light") and (not models or b["model"] in models)
            and (not placements or b["placement"] in placements) and (not presets or b["preset"] in presets)]
    if plan:
        print(f"{len(todo)} brackets at seed {seed} without a light-load run")
        for k, _ in todo:
            print(" ", k)
        return
    say(f"light-load runs at seed {seed}: {len(todo)} configurations, {workers} workers")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, 2)) as ex:
        futs = {ex.submit(run_light, (c, wait)): k for k, c in todo}
        for i, f in enumerate(as_completed(futs), 1):
            k = futs[f]
            lt = f.result()
            _append(BRACKETS, dict(done[k], light=lt))
            say(f"{k}: light-load run, p50 {lt.get('latency_p50')} s [{i} of {len(todo)}, {time.time() - t0:.0f} s]")


def run_light(arg: tuple) -> dict:
    c, wait = arg
    run = Runner(make_cache(), wait)
    light = run(dict(c["base"], rate=LIGHT_RATE, n=LIGHT_N, stage=1))
    return {k: light.get(k) for k in ("latency_p50", "latency_p95", "tok_s_user_p50", "success_rate", "slo_attainment")} if "error" not in light else {}


def load_brackets() -> dict:
    out = {}
    if BRACKETS.exists():
        for line in BRACKETS.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


def main_run(stage: str, workers: int, wait: bool, plan: bool, models: list[str] | None = None, skip_heavy: bool = False,
             which: str = "all", seed: int = SEED, light_run: bool = True, placements: list[str] | None = None, presets: list[str] | None = None) -> None:
    cache = make_cache()
    cfgs = [with_seed(c, seed) for c in plan_configs(plan_cache()) if stage in ("all", c["stage"]) and (not models or c["model"] in models)
            and not (skip_heavy and c["placement"] in HEAVY) and in_set(c, which) and (not placements or c["placement"] in placements) and (not presets or c["preset"] in presets)]
    done = load_brackets()
    todo = [c for c in cfgs if key_of(c) not in done]
    if plan:
        print(f"{len(cfgs)} configurations (stage {stage}), {len(cfgs) - len(todo)} bracketed, {len(todo)} to run")
        for c in todo[:200]:
            n0 = PARETO_N[c["preset"]]
            cached = [n for n in (4, 8, 16, 40, 60, 20, 30) if job_id(cb.probe_job(c["base"], n, n0)) in cache]
            print(" ", label_of(c), "cached probe counts:", cached)
        return
    say(f"plan stage {stage}: {len(cfgs)} configurations, {len(cfgs) - len(todo)} done, {len(todo)} to run, {workers} workers")
    t0, n, sims = time.time(), 0, 0
    with ProcessPoolExecutor(max_workers=min(workers, 2)) as ex:
        futs = [ex.submit(run_one, (c, wait, light_run)) for c in todo]
        for f in as_completed(futs):
            r = f.result()
            n += 1
            sims += r["simulated"]
            say(f"{r['key']}: {r['status']} lo {r['lo']} hi {r['hi']}, {r['simulated']} new runs, {r['seconds']:.0f} s [{n} of {len(todo)}, {sims} simulator runs so far, {time.time() - t0:.0f} s]")


# ───────────────────────────────────────────────────────── report ──
def record_at(cache: dict, b: dict, n: int) -> dict | None:
    base = dict(model=b["model"], preset=b["preset"], placement=b["placement"], sram_gib=b["sram_gib"], kv=b["kv"])
    if b.get("seed", SEED) != SEED:
        base["seed"] = b["seed"]
    return cache.get(job_id(cb.probe_job(base, n, b["n0"])))


CASES = [(n, kw) for n, kw in rep.CASES if n not in ("busy limit 50%", "busy limit 90%", "ideal pipeline overlap (bound)")]


def row_of_bracket(cache: dict, b: dict) -> dict:
    """The JSON row of one bracket: the measured record at ``lo`` scored with no extrapolation, and the point on the other side."""
    out = {k: b[k] for k in ("key", "stage", "model", "preset", "placement", "sram_gib", "kv", "n0", "status", "lo", "hi", "runs", "simulated")}
    out["light"] = b.get("light") or {}
    if b["lo"] is None:
        out["meets_latency_target"] = False
        out["usd_per_task"] = None
        return out
    rec = record_at(cache, b, b["lo"])
    k = (b["model"], b["preset"], b["placement"], b["sram_gib"], b["kv"], mh.STACK)
    s = mh.score(rec, extrapolate=False)
    row = rep.row_of(k, rec, s)
    row.pop("capacity_scale", None)
    row.update(out)
    row["sessions_at_probe"] = rec["concurrent_sessions"]
    row["probe_sessions_requested"] = b["lo"]
    row["usd_capital_per_task_rule"] = s.get("usd_capital")
    row["recost"] = {}
    for name, kw in CASES:
        sc = mh.score(rec, extrapolate=False, **kw)
        row["recost"][name] = None if math.isnan(sc["usd_total"]) else sc["usd_total"]
    if b["hi"] is not None:
        r2 = record_at(cache, b, b["hi"])
        if r2 is not None and "error" not in r2:
            row["first_miss"] = {"n": b["hi"], "slo": r2["slo_attainment"], "sessions_in_progress": r2["concurrent_sessions"]}
    return row


def build(seed: int = SEED) -> dict:
    cache = make_cache()
    done = {k: b for k, b in load_brackets().items() if b.get("seed", SEED) == seed}
    rows = [row_of_bracket(cache, b) for b in sorted(done.values(), key=lambda b: b["key"])]
    new = {i: r for i, r in load_cache(CACHE).items() if r.get("job", {}).get("seed", SEED) == seed}
    meta = {"rung": "R4 (system-level simulation; nothing measured on hardware)", "seed": seed, "probe": "bracketing probe (capacity_bisect), tolerance "
            f"{cb.TOL:g}, at most {cb.MAX_RUNS} runs per bracket", "stack": mh.STACK, "slo_target": mh.SLO_TARGET, "models": list(mh.MODELS),
            "presets": mh.PRESETS, "placements": mh.PLACEMENTS, "baselines": mh.BASELINES, "n_brackets": len(rows),
            "n_bracketed": sum(1 for r in rows if r["status"] == "bracketed"), "n_unbracketed": sum(1 for r in rows if r["status"] == "unbracketed"),
            "n_no_pass": sum(1 for r in rows if r["status"] == "no-pass"), "new_runs_in_cache": len(new),
            "new_runs_by_stage": {s: sum(1 for r in new.values() if r.get("job", {}).get("stage") == s) for s in (1, 4, 5)},
            "runs_used_per_bracket": {"median": sorted(r["simulated"] for r in rows)[len(rows) // 2] if rows else None,
                                      "max": max((r["simulated"] for r in rows), default=None)},
            "assumptions": rep.ASSUMPTIONS}
    data = {"meta": meta, "rows": rows}
    out = OUT if seed == SEED else OUT.with_name(f"inv08_bracketed_seed{seed}.json")
    out.write_text(json.dumps(clean(data), indent=1, sort_keys=True) + "\n")
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="a", choices=["a", "b", "all"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--models", default="", help="only these models (comma list), e.g. llama3-8b for the cheap KV-pair stage")
    ap.add_argument("--skip-heavy", action="store_true", help="leave out the placements whose brackets run to hundreds of sessions")
    ap.add_argument("--set", default="all", choices=["all", "inv38", "inv41", "inv44"], help="inv44: the no-pass configurations of seed 1, at another seed; inv38: the four-stack chip, H100, B200 and the best SRAM placement per cell; inv41: every configuration that met the target at seed 1")
    ap.add_argument("--seed", type=int, default=SEED, help="workload seed (INV-38); 1 is INV-36's")
    ap.add_argument("--light", action="store_true", help="make the light-load run also for a seed other than 1")
    ap.add_argument("--placements", default="", help="only these placements (comma list)")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--light-only", action="store_true", help="INV-44: only the light-load run of the brackets at --seed that have none (narrow with --models, --placements, --presets)")
    ap.add_argument("--presets", default="", help="only these workload presets (comma list)")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    global SEED_NOW, WHICH_NOW
    SEED_NOW = a.seed
    WHICH_NOW = a.set
    if a.report:
        build(a.seed)
        return
    if a.light_only:
        light_only(a.workers, a.wait, a.seed, [m for m in a.models.split(",") if m], [p for p in a.placements.split(",") if p], [p for p in a.presets.split(",") if p], a.plan)
        return
    stage = "all" if a.set == "inv38" and a.stage == "a" else a.stage
    main_run(stage, a.workers, a.wait, a.plan, [m for m in a.models.split(",") if m], a.skip_heavy, a.set, a.seed,
             a.seed == SEED or a.light, [p for p in a.placements.split(",") if p], [p for p in a.presets.split(",") if p])


if __name__ == "__main__":
    main()
