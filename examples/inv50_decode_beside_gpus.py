"""INV-50: a decode-only accelerator beside a customer's GPUs. GPUs (B200) prefill; the KV crosses Ethernet to a decode pool of many-chip instances that hold the waiting sessions.

    python examples/inv50_decode_beside_gpus.py --plan [--stage N] | --run [--stage N] [--workers 2] | --hand | --verify | --report

Reuses (read, not changed): ``inv48_hybrid`` (cells, seeds, the bracketing run ``run_task``), ``inv49_link_default``'s link table (``hardware.link_at``), ``inv51_multichip_dram`` designs (the 16-chip LPDDR5X
decode pool) and their brackets as the "chip alone" and "GPU alone" references (``inv49_brackets.jsonl``, ``inv51_brackets.jsonl``, default 0.4 us scale-up step). New in the simulator
(opt-in, defaults off, ``tests/test_disagg_resident_inv50.py``): ``SimConfig.decode_resident`` (a session's KV stays on the decode pool across a tool wait and the tool-result prefill runs there),
``kv_stream`` (the hand-off streamed layer by layer under the prefill), ``prefill_pool_budget``.

Designs (decode pool = 2 instances, as the colocated baselines use 2 instances; prefill pool = B200 instances, FP8 weights at one GPU each when the decode design is FP8, BF16 at two otherwise):
``hyb`` the INV-48 hybrid (160 chips an instance at 70B: weights in SRAM, KV in one HBM3e stack, BF16), ``lp16`` 16 chips of 8-channel LPDDR5X with weights and KV in DRAM (INV-51's best; FP8 weights),
``cap`` the capacity-first chip (3 chips an instance, four HBM3e stacks, BF16). Suffix ``-res`` (tool-result prefills stay on the decode pool, KV parked there) or ``-stl`` (every step goes back
through the prefill pool and its whole KV crosses again; the decode pool keeps nothing over a tool wait). Hand-off: Ethernet, one port a prefill GPU (400G = 50 GB/s, 800G = 100 GB/s), 0.8 us
(INV-49 Ethernet class middle value), 15 pJ/bit; after the prefill unless ``-s`` (streamed), ``-8`` is 800G.

Sizing. A run uses a generous prefill pool (16 instances, so the pool never limits); the record then prices the prefill pool the utilisation law needs at the capacity the bracket found:
instances = ceil(tasks per second x prefill busy seconds a task / U_MAX), at least one (``measure50``). ``--verify`` re-runs the bracketed count with that pool to check the target still holds.
Run under ``systemd-run --user --scope -p MemoryMax=6G nice -n 15``, at most 2 workers.
"""
from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import capacity_bisect as cb  # noqa: E402
import corrected_map as cm  # noqa: E402
import inv48_hybrid as h  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import probe_audit as pa  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import clean, job_id  # noqa: E402
from disagg_sim.hardware import B200, GB, H100_SXM, LINKS, Link, Parallel, link_at  # noqa: E402
from disagg_sim.workload import AGENT_WORKLOADS  # noqa: E402

h.CACHE = HERE / "inv50_cache.jsonl"
h.BRACKETS = HERE / "inv50_brackets.jsonl"
h.OUT = HERE / "inv50_decode_beside_gpus.json"
h.PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv50.log")
h.READ_ONLY = h.READ_ONLY + ["inv48_hybrid_cache.jsonl", "inv49_cache.jsonl", "inv51_cache.jsonl"]
INV49, INV51 = HERE / "inv49_brackets.jsonl", HERE / "inv51_brackets.jsonl"
L_SCALE = link_at("nvlink5", "middle")            # chip to chip inside a decode instance and between prefill GPUs of one instance: INV-49's default
ETH_US = 0.8                                      # INV-49 Ethernet class, middle value, per hop
ETH_PJ = 15.0                                     # the simulator's Ethernet preset (the lab's range 3 to 18.75 pJ/bit)
P0, ND = 16, 2                                    # prefill instances in a run (generous), decode instances
PORT_GB = {400: 50 * GB, 800: 100 * GB}           # one port a prefill GPU, bytes/s one direction (links_arithmetic.py: 400G = 50 GB/s, 800G = 100 GB/s)
FP8 = dict(weights_fp8=True, weight_fmt="fp8")
_orig_build, _orig_price, _orig_measure = mh.build_cfg, mh.price_of, sv.measure


def handoff_link(job: dict) -> Link:
    gbps = job.get("dg_gbps", 400)
    return Link(f"{gbps} GbE x {job['dg_pf_tp']} ports, per prefill instance", bandwidth=PORT_GB[gbps] * job["dg_pf_tp"], latency=ETH_US * 1e-6,
                channels=job["dg_np"], pj_per_bit=ETH_PJ)


def build_cfg50(job: dict):
    """``memory_hierarchy.build_cfg`` for a job with the key ``disagg``: the decode pool's colocated configuration, turned into a disaggregated one with a GPU prefill pool."""
    if not job.get("disagg"):
        return _orig_build(job)
    jd = {k: v for k, v in job.items() if not (k.startswith("dg_") or k == "disagg")}
    cfg, info = _orig_build(jd)
    selfp = job["dg_pf"] == "self"       # the configurable system: the prefill group is the same chip as the decode group (same hardware, the hand-off links used)
    g = info["chips_per_instance"] if selfp else job["dg_pf_tp"]
    dev = cfg.device if selfp else {"h100": H100_SXM, "b200": B200}[job["dg_pf"]]
    res = bool(job.get("dg_res"))
    cfg = replace(cfg, mode="disagg", n_prefill=job["dg_np"], n_decode=job.get("dg_nd", ND), prefill_device=dev, prefill_devices_per_instance=g,
                  decode_device=cfg.device, decode_devices_per_instance=info["chips_per_instance"],
                  prefill_parallel=(cfg.parallel if selfp else Parallel(tp=g, pp=1, link=L_SCALE) if g > 1 else None), decode_parallel=cfg.parallel, parallel=None,
                  link=handoff_link(job), decode_resident=res, kv_stream=bool(job.get("dg_stream")), prefill_pool_budget=8192, prefill_affinity=True,
                  tool_wait_kv=cfg.tool_wait_kv if res else "discard")
    if g == 1 and not selfp:
        cfg = replace(cfg, prefill_parallel=None)
    return cfg, dict(info, pf_tp=g, pf_dev=job["dg_pf"], decode_instances=cfg.n_decode)


def price_of50(rec: dict, node=None, sram_cost_scale: float = 1.0, **kw) -> float:
    j = rec["job"]
    if not j.get("disagg"):
        return _orig_price(rec, node, sram_cost_scale, **kw)
    pd = mh.usd_per_hour(j["placement"], j.get("sram_gib", 0.0), node or j.get("node", 7), sram_cost_scale, **kw)
    pp = pd if j["dg_pf"] == "self" else mh.usd_per_hour(j["dg_pf"], 0.0, **kw)
    return (rec["dg_pf_dev"] * pp + rec["dg_dc_dev"] * pd) / rec["devices"]


def _pct(xs: list, q: float):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def measure50(job: dict) -> dict:
    """``speed_vs_capacity.measure`` plus, for a disaggregated job: the prefill pool sized by the utilisation law, per-class first-token times, link traffic and hand-off times."""
    if not job.get("disagg") and job.get("ttft") != 2:
        return _orig_measure(job)
    cap = {}
    orig = mh.simulate
    mh.simulate = lambda cfg, reqs: cap.setdefault("res", orig(cfg, reqs))
    try:
        r = _orig_measure(job)
    finally:
        mh.simulate = orig
    if "error" in r or "res" not in cap:
        return r
    res = cap["res"]
    first = [q for q in res.requests if q.finish is not None and q.after is None and q.ttft is not None]
    mid = [q for q in res.requests if q.finish is not None and q.after is not None and q.ttft is not None]
    if not job.get("disagg"):          # ``ttft`` 2 on a colocated reference: only the first-call / tool-result split of the time to first token
        r.update(ttft_first_p50=_pct([q.ttft for q in first], 0.5), ttft_first_p95=_pct([q.ttft for q in first], 0.95), ttft_mid_p50=_pct([q.ttft for q in mid], 0.5),
                 ttft_mid_p95=_pct([q.ttft for q in mid], 0.95), n_first=len(first), n_mid=len(mid))
        return r
    pf = [i for i in res.instances if i.role == "prefill"]
    dc = [i for i in res.instances if i.role == "decode"]
    selfp = job["dg_pf"] == "self"
    g, n_tasks, ok = (pf[0].cost.n_devices if selfp else job["dg_pf_tp"]), max(1, r["n_tasks"]), r["n_ok"]
    tasks_per_s = (r["concurrent_sessions"] / r["latency_mean"] * r["success_rate"]) if r.get("latency_mean") and r["concurrent_sessions"] else 0.0
    pf_busy = sum(i.busy for i in pf)
    n_inst = max(1, math.ceil(tasks_per_s * pf_busy / n_tasks / mh.U_MAX)) if tasks_per_s else len(pf)
    pf_dev = pf[0].cost.device if selfp else {"h100": H100_SXM, "b200": B200}[job["dg_pf"]]
    dc_dev, dc_idle = sum(i.cost.n_devices for i in dc), sum(i.cost.n_devices * i.cost.device.idle_w for i in dc)
    link = res.link
    hop = [q for q in res.requests if q.kv_ready is not None and q.kv_start is not None]
    r.update(devices_run=r["devices"], devices=dc_dev + n_inst * g, dg_pf_dev=n_inst * g, dg_dc_dev=dc_dev, dg_pf_instances=n_inst, dg_pf_instances_run=len(pf),
             idle_w_total=dc_idle + n_inst * g * pf_dev.idle_w, tasks_per_s=tasks_per_s, pf_busy_s_per_task=pf_busy / n_tasks,
             pf_busy_frac_run=pf_busy / (len(pf) * res.horizon), dc_busy_frac=sum(i.busy for i in dc) / (len(dc) * res.horizon),
             dyn_j_ok=r["dyn_j_ok"] + link.energy * ok / n_tasks,
             link_gb_per_task=link.bytes / n_tasks / 1e9, link_gb_s_at_capacity=link.bytes / n_tasks * tasks_per_s / 1e9, link_transfers_per_task=link.transfers / n_tasks,
             link_hidden_s=link.hidden, link_busy_s=link.busy, link_wait_s_mean=link.wait / max(1, link.transfers),
             handoff_s_p50=_pct([q.kv_ready - q.handoff_start for q in hop], 0.5), handoff_s_p95=_pct([q.kv_ready - q.handoff_start for q in hop], 0.95),
             handoff_xfer_s_p50=_pct([q.kv_ready - q.kv_start for q in hop], 0.5), prefill_s_p50=_pct([q.handoff_start - q.prefill_start for q in hop], 0.5),
             ttft_first_p50=_pct([q.ttft for q in first], 0.5), ttft_first_p95=_pct([q.ttft for q in first], 0.95),
             ttft_mid_p50=_pct([q.ttft for q in mid], 0.5), ttft_mid_p95=_pct([q.ttft for q in mid], 0.95),
             ready_first_p50=_pct([q.kv_ready - q.arrival for q in first if q.kv_ready is not None], 0.5),
             prefill_tokens_on_prefill_pool=sum(getattr(i, "computed_tokens", 0) for i in pf), prefill_tokens_on_decode_pool=sum(getattr(i, "computed_tokens", 0) for i in dc),
             resumed_tokens=sum(getattr(i, "resumed_tokens", 0) for i in dc), park_drops=sum(getattr(i, "park_drops", 0) for i in dc), n_first=len(first), n_mid=len(mid))
    return r


mh.build_cfg, mh.price_of, sv.measure = build_cfg50, price_of50, measure50


def design(size: str, d: str, res: bool, gbps: int = 400, stream: bool = False, selfp: bool = False, np: int = P0) -> dict:
    """A job-key dict for decode design ``d`` (hyb, lp16, cap) of ``size``."""
    seven = size == "70b"
    if d == "hyb":
        base = dict(placement="hyb-hbm1", sram_gib=1.0, kv="native", pp_mb=20 if seven else 4, link=L_SCALE)
    elif d == "lp16":
        base = dict(placement="lp8", sram_gib=0.0, kv="native", tp_force=16 if seven else 4, link=L_SCALE, **(FP8 if seven else {}))
    elif d == "cap":
        base = dict(placement="hbm-4", sram_gib=0.0, kv="native", link=L_SCALE)
    else:
        raise KeyError(d)
    pf_tp = 1 if (seven and d == "lp16") or not seven else 2
    return dict(base, disagg=1, dg_pf="self" if selfp else "b200", dg_pf_tp=pf_tp, dg_np=np, dg_nd=ND, dg_res=res, **({"dg_gbps": gbps} if gbps != 400 else {}), **({"dg_stream": True} if stream else {}))


def dname(d: str, res: bool, gbps: int = 400, stream: bool = False, selfp: bool = False, np: int = P0) -> str:
    return f"dg-{d}-{'self-' if selfp else ''}{'res' if res else 'stl'}" + (f"-p{np}" if np != P0 else "") + (f"-{gbps}" if gbps != 400 else "") + ("-s" if stream else "")


for _size in ("70b", "8b"):
    for _d in ("hyb", "lp16", "cap"):
        for _res in (True, False):
            for _g in (400, 800):
                for _s in (False, True):
                    sv.DESIGNS[_size][dname(_d, _res, _g, _s)] = design(_size, _d, _res, _g, _s)
        sv.DESIGNS[_size][dname(_d, True, np=4)] = design(_size, _d, True, np=4)       # a small prefill pool in a run: the same design for the big cells whose runs need many GB
        sv.DESIGNS[_size][dname(_d, True, selfp=True)] = design(_size, _d, True, selfp=True)
        sv.DESIGNS[_size][dname(_d, False, selfp=True)] = design(_size, _d, False, selfp=True)

C70, C8 = h.C70, h.C8
CODING, MEAS, REA = C70[h.CODING[0]], h.PRESET_CELLS[0], C70[h.CELLS70[2]]
C90 = C70[h.CODING[1]]
E8 = C8[h.CELLS8[0]]
PAIR = tuple(dname(d, v) for d in ("hyb", "lp16", "cap") for v in (True, False))
REFS70 = {"hyb": "hyb-hbm1-mid", "lp16": "lp8-n16-mid", "cap": "capacity-mid", "cap-fp8": "cap-fp8-mid", "b200": "b200-mid", "b200-fp8": "b200-fp8-mid"}


def stage_tasks(stage: int) -> list[tuple]:
    """Stages, in priority order (the time allowed cuts the later ones): 1 the 70B coding 2% cell, seed 1, three decode designs, both tool-result policies; 2 the measured preset the same;
    3 the 90% tool share cell for the two many-chip designs (both policies) and the capacity-first with tool results resident; 4 the reasoning cell (many-chip designs, resident);
    5 8B coding (hybrid and 4-chip LPDDR5X, both policies); 6 seeds 2 and 3 of the coding cell for the two many-chip designs (both policies); 7 the capacity-first in the 90% and reasoning cells."""
    dd = lambda ds, vs=(True, False): [dname(d, v) for d in ds for v in vs]
    if stage == 1:
        return [(CODING, 1, n) for n in dd(("hyb", "lp16", "cap"))]
    if stage == 2:
        return [(MEAS, 1, n) for n in dd(("hyb", "lp16", "cap"))]
    if stage == 3:
        return [(C90, 1, n) for n in dd(("hyb", "lp16"))] + [(C90, 1, dname("cap", True))]
    if stage == 4:
        return [(REA, 1, n) for n in dd(("hyb", "lp16"), (True,))] + [(REA, 1, dname("cap", True))]
    if stage == 5:
        return [(E8, 1, n) for n in dd(("hyb", "lp16"))]
    if stage == 6:
        return [(CODING, sd, n) for sd in (2, 3) for n in dd(("hyb", "lp16"))]
    if stage == 8:        # the configurable system: prefill group and decode group of the same chip (hand-off over the chip's own ports), tool results resident
        sf = lambda d: dname(d, True, selfp=True)
        return ([(c, 1, sf(d)) for c in (CODING, MEAS, C90, REA) for d in ("hyb", "lp16")] + [(E8, 1, sf(d)) for d in ("hyb", "lp16")]
                + [(CODING, sd, sf(d)) for sd in (2, 3) for d in ("hyb", "lp16")] + [(CODING, 1, dname(d, False, selfp=True)) for d in ("hyb", "lp16")])
    if stage == 9:        # the order the time allowed: what the verdict needs first, the 90% tool share hybrid (an hour a bracket) last
        order = [(MEAS, 1, dname("hyb", True))] + stage_tasks(8)[:6] + [(C90, 1, dname("lp16", True)), (C90, 1, dname("lp16", False)), (C90, 1, dname("cap", True))] + stage_tasks(4) + stage_tasks(5) \
            + stage_tasks(8)[6:12] + stage_tasks(6) + [(C90, 1, dname("hyb", True))] + stage_tasks(8)[12:] + stage_tasks(7)
        seen, out = set(), []
        for t in order:
            if cm.task_key(*t) not in seen:
                seen.add(cm.task_key(*t))
                out.append(t)
        return out
    if stage in (10, 11):    # 9 split by memory: 10 the SRAM-weights bracket of a big cell (many GB a run: one worker, alone in its scope), 11 the rest
        heavy = lambda t: "hyb" in t[2] and t[0] in (MEAS, C90, REA)
        return [t for t in stage_tasks(9) if heavy(t) == (stage == 10)]
    if stage == 7:
        return [(C90, 1, dname("cap", False)), (REA, 1, dname("hyb", False)), (REA, 1, dname("lp16", False)), (MEAS, 2, dname("hyb", True)), (MEAS, 2, dname("lp16", True))]
    return []


def load_refs() -> dict:
    return {**h.load_done(INV49), **h.load_done(INV51)}


def run_all(plan: bool, stage: int, workers: int) -> None:
    done = h.load_done(h.BRACKETS)
    todo = [t for t in stage_tasks(stage) if cm.task_key(*t) not in done]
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
            h.say(f"{c[0]} seed {seed} {d}: {r['status']} lo {r['lo']} hi {r['hi']}, ${r.get('usd_per_task') or 0:.4f} a task, {r['seconds']:.0f} s [{n} of {len(todo)}]")


# ───────────────────────────────────────────── hand-off sensitivity and verification: one run at the bracketed count ──
HAND = HERE / "inv50_hand.jsonl"
VARIANTS = [(400, False), (400, True), (800, False), (800, True)]


def lo_of(key: str) -> int | None:
    return h.load_done(h.BRACKETS).get(key, {}).get("lo")


def hand_tasks() -> list[tuple]:
    """At the bracketed count (``lo``) of selected brackets: the hand-off at 400G and 800G, after the prefill and streamed (one run each, the same sessions)."""
    sel = [(CODING, 1, d, v) for d in ("hyb", "lp16", "cap") for v in (True, False)] + [(MEAS, 1, d, v) for d in ("hyb", "lp16") for v in (True, False)] + [(C90, 1, "lp16", True), (C90, 1, "hyb", True)]
    return [(c, s, d, v, g, st) for c, s, d, v in sel for g, st in VARIANTS]


def hand_one(arg: tuple) -> dict:
    cell, seed, d, res, gbps, stream = arg
    key = cm.task_key(cell, seed, dname(d, res))
    n = lo_of(key)
    out = {"key": key + f"|{gbps}|{'s' if stream else 'a'}", "bracket": key, "gbps": gbps, "stream": stream, "n": n}
    if not n:
        return out
    cache = h.make_cache()
    run = cm.Runner(cache, True, path=h.CACHE)
    src = cm.src_of(cache, cell, seed)
    base = pa.base_of(cell, dname(d, res, gbps, stream), src, seed)
    rec = run(cb.probe_job(base, n))
    out.update({k: rec.get(k) for k in ("slo_attainment", "success_rate", "latency_mean", "concurrent_sessions", "ttft_first_p50", "ttft_first_p95", "ttft_mid_p50", "ttft_mid_p95", "ready_first_p50",
                                         "handoff_s_p50", "handoff_s_p95", "handoff_xfer_s_p50", "prefill_s_p50", "link_gb_per_task", "link_gb_s_at_capacity", "link_hidden_s", "link_busy_s",
                                         "link_wait_s_mean", "tasks_per_s", "dg_pf_instances", "devices", "n_ok", "error")})
    out["meets"] = cb.meets(rec)
    cm._append(HAND, out)
    return out


def run_hand(plan: bool, workers: int) -> None:
    have = {json.loads(l)["key"] for l in HAND.read_text().splitlines() if l.strip()} if HAND.exists() else set()
    todo = [t for t in hand_tasks() if cm.task_key(t[0], t[1], dname(t[2], t[3])) in h.load_done(h.BRACKETS)
            and f"{cm.task_key(t[0], t[1], dname(t[2], t[3]))}|{t[4]}|{'s' if t[5] else 'a'}" not in have]
    h.say(f"hand-off: {len(todo)} runs to make")
    if plan:
        for t in todo:
            print(t[0][0], t[2], t[3], t[4], t[5])
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(hand_one, t) for t in todo]):
            try:
                r = f.result()
                h.say(f"hand-off {r['key']}: slo {r.get('slo_attainment')} ready {r.get('ready_first_p50')}")
            except Exception as e:  # noqa: BLE001
                h.say(f"ERROR hand-off: {e!r}")


LIGHT = HERE / "inv50_light.jsonl"


def light_tasks() -> list[tuple]:
    """Light-load runs (12 sessions, nothing queues) with the first-call / tool-result split of the time to first token: every paired design and its chip alone and GPU alone, coding 2% and the measured preset."""
    ref = {"hyb": "hyb-hbm1-mid", "lp16": "lp8-n16-mid", "cap": "capacity-mid"}
    out = []
    for c in (CODING, MEAS):
        for d in ("hyb", "lp16", "cap"):
            out += [(c, 1, dname(d, v)) for v in (True, False)] + [(c, 1, ref[d])]
        out += [(c, 1, "b200-mid"), (c, 1, "b200-fp8-mid"), (c, 1, "cap-fp8-mid")]
    out += [(E8, 1, dname("hyb", True)), (E8, 1, dname("lp16", True)), (E8, 1, "hyb-hbm1-mid"), (E8, 1, "lp8-n4-mid"), (E8, 1, "capacity-mid"), (E8, 1, "b200-mid")]
    return out


def light_one(arg: tuple) -> dict:
    cell, seed, design = arg
    import inv51_multichip_dram  # noqa: F401  (registers the references' designs)
    h.CACHE = HERE / "inv50_cache.jsonl"
    cache = h.make_cache()
    run = cm.Runner(cache, True, path=h.CACHE)
    src = cm.src_of(cache, cell, seed)
    rec = run(dict(pa.job_for(cell, design, src, "light", seed), ttft=2))
    out = {"key": cm.task_key(cell, seed, design), "design": design, **{k: rec.get(k) for k in ("latency_p50", "ttft_first_p50", "ttft_first_p95", "ttft_mid_p50", "ttft_mid_p95", "tok_s_user_p50", "n_first", "n_mid",
                                                                                              "ready_first_p50", "handoff_s_p50", "prefill_s_p50", "link_gb_per_task", "error")}}
    cm._append(LIGHT, out)
    return out


def run_light(plan: bool, workers: int) -> None:
    have = {json.loads(l)["key"] for l in LIGHT.read_text().splitlines() if l.strip()} if LIGHT.exists() else set()
    todo = [t for t in light_tasks() if cm.task_key(*t) not in have]
    h.say(f"light: {len(todo)} runs to make")
    if plan:
        for t in todo:
            print(t[0][0], t[2])
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(light_one, t) for t in todo]):
            try:
                r = f.result()
                h.say(f"light {r['key']}: first {r.get('ttft_first_p50')} mid {r.get('ttft_mid_p50')}")
            except Exception as e:  # noqa: BLE001
                h.say(f"ERROR light: {e!r}")


VER = HERE / "inv50_verify.jsonl"


def verify_one(arg: tuple) -> dict:
    """The bracketed count again with the prefill pool the record priced (instances = ``dg_pf_instances``): does the target still hold, and what does the hand-off cost then."""
    cell, seed, d, res = arg
    key = cm.task_key(cell, seed, dname(d, res))
    n = lo_of(key)
    if not n:
        return {"key": key}
    cache = h.make_cache()
    run = cm.Runner(cache, True, path=h.CACHE)
    src = cm.src_of(cache, cell, seed)
    base = pa.base_of(cell, dname(d, res), src, seed)
    rec = run(cb.probe_job(base, n))
    k = rec.get("dg_pf_instances")
    out = {"key": key, "n": n, "instances": k, "slo_run": rec.get("slo_attainment")}
    if k:
        rec2 = run(cb.probe_job(dict(base, dg_np=k), n))
        out.update(slo_sized=rec2.get("slo_attainment"), meets_sized=cb.meets(rec2), ttft_first_p50=rec2.get("ttft_first_p50"), ttft_first_p95=rec2.get("ttft_first_p95"),
                   pf_busy_frac=rec2.get("pf_busy_frac_run"), handoff_s_p95=rec2.get("handoff_s_p95"), link_wait_s_mean=rec2.get("link_wait_s_mean"))
    cm._append(VER, out)
    return out


def run_verify(plan: bool, workers: int) -> None:
    done = h.load_done(h.BRACKETS)
    sel = [(CODING, 1, d, v) for d in ("hyb", "lp16", "cap") for v in (True, False)] + [(MEAS, 1, d, v) for d in ("hyb", "lp16") for v in (True, False)]
    have = {json.loads(l)["key"] for l in VER.read_text().splitlines() if l.strip()} if VER.exists() else set()
    todo = [t for t in sel if cm.task_key(t[0], t[1], dname(t[2], t[3])) in done and cm.task_key(t[0], t[1], dname(t[2], t[3])) not in have]
    h.say(f"verify: {len(todo)} to run")
    if plan:
        print(len(todo))
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(verify_one, t) for t in todo]):
            try:
                r = f.result()
                h.say(f"verify {r['key']}: sized {r.get('instances')} pf instances, slo {r.get('slo_sized')}")
            except Exception as e:  # noqa: BLE001
                h.say(f"ERROR verify: {e!r}")


def report() -> None:
    """examples/inv50_decode_beside_gpus.json from the brackets, the caches and the hand-off runs (no simulation)."""
    import inv51_multichip_dram as m51          # registers the references' designs (capacity-mid, hyb-hbm1-mid, lp8-n16-mid, b200-mid, ...); it points ``h`` at its own files, so restore ours
    h.CACHE, h.BRACKETS, h.OUT = HERE / "inv50_cache.jsonl", HERE / "inv50_brackets.jsonl", HERE / "inv50_decode_beside_gpus.json"
    new, refs = h.load_done(h.BRACKETS), load_refs()
    cache = h.make_cache()
    keep = ("tasks_per_s", "dg_pf_instances", "dg_pf_dev", "dg_dc_dev", "pf_busy_frac_run", "dc_busy_frac", "link_gb_per_task", "link_gb_s_at_capacity", "link_transfers_per_task", "handoff_s_p50",
            "handoff_s_p95", "handoff_xfer_s_p50", "prefill_s_p50", "link_wait_s_mean", "ttft_first_p50", "ttft_first_p95", "ttft_mid_p50", "ttft_mid_p95", "ready_first_p50",
            "prefill_tokens_on_prefill_pool", "prefill_tokens_on_decode_pool", "resumed_tokens", "park_drops", "n_first", "n_mid", "energy_p50", "j_per_success", "latency_p50",
            "tok_s_user_p50", "kv_peak_frac", "devices", "concurrent_sessions", "latency_mean", "idle_w_total", "avg_power_w", "pf_busy_s_per_task", "dyn_j_ok", "n_ok", "success_rate", "n_tasks", "usd_busy")

    def at_lo(r, d):
        src = cm.src_of(cache, (r["cell"], r["size"], r["t"], r["share"], r["preset"]), r["seed"])
        if not (r.get("lo") and src):
            return None
        base = pa.base_of((r["cell"], r["size"], r["t"], r["share"], r["preset"]), r["design"], src, r["seed"])
        return cache.get(job_id(cb.probe_job(base, r["lo"])))
    rows = []
    for k, r in new.items():
        d = sv.DESIGNS[r["size"]].get(r["design"])
        if d is None:
            continue
        rec = at_lo(r, d)
        rows.append(dict(r, decode=d["placement"], sram_gib=d["sram_gib"], dg_res=d.get("dg_res"), fp8=bool(d.get("weights_fp8")), prefill_tp=d["dg_pf_tp"], selfp=d["dg_pf"] == "self",
                         rule_usd_per_hour_decode=mh.usd_per_hour(d["placement"], d["sram_gib"]), tdp_decode_w=mh.make_device(d["placement"], d["sram_gib"]).tdp_w,
                         idle_decode_w=mh.make_device(d["placement"], d["sram_gib"]).idle_w, idle_prefill_w=(mh.make_device(d["placement"], d["sram_gib"]).idle_w if d["dg_pf"] == "self" else B200.idle_w), tdp_prefill_w=(mh.make_device(d["placement"], d["sram_gib"]).tdp_w if d["dg_pf"] == "self" else B200.tdp_w),
                         **({k2: rec.get(k2) for k2 in keep} if rec else {})))
    ref_rows = []
    for k, r in refs.items():
        d = sv.DESIGNS[r["size"]].get(r["design"])
        if d is None or not r["design"].endswith("-mid") or r["design"] not in set(REFS70.values()) | {"speed-mid", "lp8-n4-mid"}:
            continue
        rec = at_lo(r, d)
        ref_rows.append(dict(r, decode=d["placement"], sram_gib=d["sram_gib"], fp8=bool(d.get("weights_fp8")), rule_usd_per_hour_decode=mh.usd_per_hour(d["placement"], d["sram_gib"]),
                             tdp_decode_w=mh.make_device(d["placement"], d["sram_gib"]).tdp_w if d["placement"] not in ("b200", "h100") else B200.tdp_w,
                             **({k2: rec.get(k2) for k2 in ("devices", "concurrent_sessions", "latency_mean", "kv_peak_frac", "energy_p50", "tok_s_user_p50", "latency_p50", "idle_w_total") if rec.get(k2) is not None} if rec else {})))
    light = [json.loads(l) for l in LIGHT.read_text().splitlines() if l.strip()] if LIGHT.exists() else []
    hand = [json.loads(l) for l in HAND.read_text().splitlines() if l.strip()] if HAND.exists() else []
    ver = [json.loads(l) for l in VER.read_text().splitlines() if l.strip()] if VER.exists() else []
    out = {"meta": {"port_gb_s": {str(k): v / GB for k, v in PORT_GB.items()}, "eth_us": ETH_US, "eth_pj_per_bit": ETH_PJ, "prefill_instances_in_runs": P0, "decode_instances": ND,
                    "u_max": mh.U_MAX, "scale_up_link": L_SCALE, "b200_usd_per_hour": mh.USD_PER_HOUR_FIXED["b200"], "b200_tdp_w": B200.tdp_w}, "rows": rows, "hand": hand, "verify": ver, "light": light,
           "references": ref_rows}
    h.OUT.write_text(json.dumps(clean(out), indent=1, sort_keys=True) + "\n")
    print(len(rows), "rows,", len(ref_rows), "references,", len(hand), "hand-off runs,", len(ver), "verify ->", h.OUT)


if __name__ == "__main__":
    a = sys.argv[1:]
    stg = int(a[a.index("--stage") + 1]) if "--stage" in a else 1
    wk = min(int(a[a.index("--workers") + 1]) if "--workers" in a else 2, 2)
    if "--report" in a:
        report()
    elif "--light" in a:
        run_light("--plan" in a, wk)
    elif "--hand" in a:
        run_hand("--plan" in a, wk)
    elif "--verify" in a:
        run_verify("--plan" in a, wk)
    else:
        run_all("--plan" in a, stg, wk)
