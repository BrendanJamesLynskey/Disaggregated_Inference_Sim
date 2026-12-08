"""INV-56: how many more sessions the capacity-first chip holds at the latency target when the KV of sessions waiting on tools is parked in host memory, than when every KV stays in HBM.

    python examples/inv56_sessions_held.py --plan [--stage N] | --run [--stage N] [--workers 2] | --bind [--plan] | --report

Rung R4 (system-level simulator; nothing measured on hardware). Capacity-first = three chips of four HBM3e stacks (``tp_force=3``), FP8 weights (W8A8), link at the middle value (0.4 us a ring step), the
job stack ``prefix+adaptive+chunked+kv-fp8`` of INV-51 and INV-52, whose lever sets ``kv_format="fp8"`` (an 8-bit KV cache: 163,840 bytes a token at 70B; checked in ``--report`` by building the
configuration). Two ways of holding the KV over a tool wait, everything else identical:

* ``cap-fp8-mid``: ``kv="native"`` (policy ``keep``: the KV stays pinned in HBM, the oldest kept contexts dropped only when the pool is full). INV-51/52's brackets are read where they exist; the 50% cell is new.
* ``cap-fp8-park-<link>-mid``: ``kv="park-host"`` (policy ``adaptive``, INV-36/INV-45's: keep, swap to host memory over the host link or drop and recompute, chosen per wait by InferCept's waste), host link
  PCIe Gen5 x16 (64 GB/s a chip, the simulator default, the KV sharded over the three chips) in ``def``; ``slow`` is 0.25x of it (16 GB/s a chip) and ``fast`` 4x (256 GB/s a chip, an assumed CXL-class link),
  through the opt-in job key ``host_bw_scale`` (absent from every earlier job; default behaviour bit-identical). Host memory capacity is not limited in the simulator.

Cells: 70B coding shape t=0 at 2%, 50% and 90% tool share, and the measured agent trace; own caches; INV-48/49/51/52's read-only. Same bracketing probe as INV-19 (``capacity_bisect``), SLO as in every
INV-5x study (90% of calls inside 2 s to the first token and 30 ms a token). Run under ``systemd-run --user --scope -p MemoryMax=6G nice -n 15``, at most 2 workers, only while load is under 6 and
more than 12 GB is free.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import corrected_map as cm  # noqa: E402
import inv48_hybrid as h  # noqa: E402
import inv52_sram_fp8 as i52  # noqa: E402  (registers INV-51/52's FP8 designs and points ``h`` at INV-52's files; overridden below)
import memory_hierarchy as mh  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import clean, job_id  # noqa: E402
from disagg_sim.hardware import link_at  # noqa: E402

h.CACHE = HERE / "inv56_cache.jsonl"
h.BRACKETS = HERE / "inv56_brackets.jsonl"
h.OUT = HERE / "inv56_sessions_held.json"
h.PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv56.log")
h.READ_ONLY = list(dict.fromkeys(h.READ_ONLY + ["inv52_cache.jsonl", "inv51_cache.jsonl"]))
BIND = HERE / "inv56_binding.jsonl"
INV51 = HERE / "inv51_brackets.jsonl"
FP8 = dict(weights_fp8=True, weight_fmt="fp8")
_L = link_at("nvlink5", "middle")
HOST_SCALE = {"def": None, "slow": 0.25, "fast": 4.0}
D_NATIVE = "cap-fp8-mid"
for _k, _s in HOST_SCALE.items():
    sv.DESIGNS["70b"][f"cap-fp8-park-{_k}-mid"] = dict(placement="hbm-4", sram_gib=0.0, kv="park-host", tp_force=3, link=_L, **FP8, **({"host_bw_scale": _s} if _s else {}))
    # the same chip with the wait estimate of the adaptive policy matched to the cell's mean wait is added in stage 7 if the default policy is found to keep most contexts (see --report)

C70 = {c[0]: c for c in cm.cell_order("70b")}
C2, C50, C90 = C70["70B shape t=0, 2% tool share"], C70["70B shape t=0, 50% tool share"], C70["70B shape t=0, 90% tool share"]
MEAS = h.PRESET_CELLS[0]
CELLS = [C2, C50, MEAS, C90]
SHORT = {C2[0]: "70B coding, 2% tool share", C50[0]: "70B coding, 50% tool share", MEAS[0]: "70B measured agent trace", C90[0]: "70B coding, 90% tool share"}


def park(k: str) -> str:
    return f"cap-fp8-park-{k}-mid"


def stage_tasks(stage: int) -> list[tuple]:
    """Stages in priority order: 1 default host link, seed 1, four cells, and the native 50% cell; 2 slower and faster host link at 50%, measured and 90%; 3 seeds 2 and 3 at 2% and 90%
    (parked and native, 90% native seeds 2 and 3 are INV-51's if it ran them, else run here)."""
    if stage == 1:
        return [(C2, 1, park("def")), (C50, 1, D_NATIVE), (C50, 1, park("def")), (MEAS, 1, park("def")), (C90, 1, park("def"))]
    if stage == 2:
        return [(c, 1, park(k)) for c in (C90, C50, MEAS) for k in ("slow", "fast")]
    if stage == 3:
        return [(c, s, d) for s in (2, 3) for c in (C2, C90) for d in (park("def"), D_NATIVE)]
    return []


def load_ref() -> dict:
    return h.load_done(INV51)


def todo_of(stage: int) -> list[tuple]:
    done = h.load_done(h.BRACKETS)
    ref = load_ref()
    return [t for t in stage_tasks(stage) if cm.task_key(*t) not in done and not (cm.task_key(*t) in ref and ref[cm.task_key(*t)].get("usd_per_task") is not None)]


def run_all(plan: bool, stage: int, workers: int) -> None:
    todo = todo_of(stage)
    h.say(f"stage {stage}: {len(stage_tasks(stage))} brackets, {len(todo)} to run, {workers} workers")
    if plan:
        for c, s, d in todo:
            print(s, d, c[0])
        print(len(todo), "to run")
        return
    n = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(h.run_task, t): t for t in todo}
        for f in as_completed(futs):
            c, seed, d = futs[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                h.say(f"ERROR {c[0]} seed {seed} {d}: {e!r}")
                continue
            n += 1
            h.say(f"{c[0]} seed {seed} {d}: {r['status']} lo {r['lo']} hi {r['hi']}, sessions {r.get('sessions_in_progress') or 0:.1f}, ${r.get('usd_per_task') or 0:.4f} a task, {r['seconds']:.0f} s [{n} of {len(todo)}]")


def bind_tasks() -> list[tuple]:
    """INV-25's doubling test at the first failing count of the parked brackets at the default host link, and of the native 90% bracket."""
    return [(c, 1, park("def")) for c in (C2, C50, MEAS, C90)] + [(c, 1, D_NATIVE) for c in (C2, C50, MEAS, C90)]


def bind_one(arg: tuple) -> dict:
    import capacity_bisect as cb
    import reference_bottlenecks as rb  # noqa: F401  (installs the ``cf`` counterfactual in ``build_cfg``)
    cell, seed, design = arg
    k = cm.task_key(cell, seed, design)
    b = {**load_ref(), **h.load_done(h.BRACKETS)}[k]
    cache = h.make_cache()
    run = cm.Runner(cache, True, path=h.CACHE)
    src = cm.src_of(cache, cell, seed)
    base = __import__("probe_audit").base_of(cell, design, src, seed)
    hi = b["hi"]
    out = {"key": k, "hi": hi, "slo": {}}
    out["slo"]["base"] = run(cb.probe_job(base, hi)).get("slo_attainment")
    for c in ("kvcap", "bw", "flops"):
        out["slo"][c] = run(dict(cb.probe_job(base, hi), cf=c)).get("slo_attainment")
    cm._append(BIND, out)
    return out


def run_bind(plan: bool, workers: int) -> None:
    done = {json.loads(l)["key"] for l in BIND.read_text().splitlines() if l.strip()} if BIND.exists() else set()
    bk = {**load_ref(), **h.load_done(h.BRACKETS)}
    todo = [t for t in bind_tasks() if cm.task_key(*t) not in done and cm.task_key(*t) in bk]
    h.say(f"binding: {len(todo)} to run")
    if plan:
        for t in todo:
            print(cm.task_key(*t))
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(bind_one, t) for t in todo]):
            try:
                r = f.result()
                h.say(f"binding {r['key']}: {r['slo']}")
            except Exception as e:  # noqa: BLE001
                h.say(f"ERROR binding: {e!r}")


def held_run(cache: dict, cell: tuple, seed: int, design: str, n: int) -> dict | None:
    """The cached run of the bracket's best passing count ``n`` (the one whose sessions in progress the bracket reports)."""
    import capacity_bisect as cb
    import probe_audit as pa
    src = cm.src_of(cache, cell, seed)
    if src is None:
        return None
    base = pa.base_of(cell, design, src, seed)
    return cache.get(job_id(cb.probe_job(base, n)))


def report() -> None:
    """``examples/inv56_sessions_held.json``: every bracket (parked and native) with the policy's choices at the held count, and the check of the KV precision of the job configuration."""
    cache = h.make_cache()
    done = {**load_ref(), **h.load_done(h.BRACKETS)}
    rows = []
    for k, r in done.items():
        if r["design"] not in (D_NATIVE, park("def"), park("slow"), park("fast")) or r["cell"] not in SHORT:
            continue
        cell = next(c for c in CELLS if c[0] == r["cell"])
        run = held_run(cache, cell, r["seed"], r["design"], r["lo"]) or {}
        sched = run.get("scheduler") or {}
        tw = sched.get("tool_wait_kv") or {}
        row = dict(r, tool_wait_policy=tw.get("policy"), waits=tw.get("waits"), resumed_tokens=tw.get("resumed_tokens"), kept_contexts_dropped=tw.get("kept_contexts_dropped"),
                   mean_parked_kv_frac=tw.get("mean_parked_kv_frac"), swap=sched.get("swap"), tool_wait_frac=run.get("tool_wait_frac"), kv_mean_frac=run.get("kv_mean_frac"),
                   held_run_found=bool(run), host_bw_scale=sv.DESIGNS["70b"].get(r["design"], {}).get("host_bw_scale"))
        rows.append(row)
    cfg, _ = mh.build_cfg(dict(sv.job_for("70b", park("def"), {"point": {"t": 0.0, "wait_ms": 47.307, "share": 0.02}}, "probe")))
    prec = {"kv_format_in_job_config": cfg.kv_format, "weight_format": cfg.weight_format, "tool_wait_kv": cfg.tool_wait_kv, "host_link_bw_GBs": cfg.host_link.bandwidth / 1e9}
    out = {"meta": {"rung": "R4", "designs": {d: {k: v for k, v in sv.DESIGNS["70b"][d].items() if k != "link"} for d in (D_NATIVE, park("def"), park("slow"), park("fast"))},
                    "config_check": prec}, "rows": rows}
    h.OUT.write_text(json.dumps(clean(out), indent=1, sort_keys=True) + "\n")
    print(len(rows), "rows ->", h.OUT)


if __name__ == "__main__":
    a = sys.argv[1:]
    stg = int(a[a.index("--stage") + 1]) if "--stage" in a else 1
    wk = int(a[a.index("--workers") + 1]) if "--workers" in a else 2
    if "--bind" in a:
        run_bind("--plan" in a, min(wk, 2))
    elif "--report" in a:
        report()
    else:
        run_all("--plan" in a, stg, min(wk, 2))
