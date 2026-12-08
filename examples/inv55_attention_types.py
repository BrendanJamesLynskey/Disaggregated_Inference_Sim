"""INV-55: other attention types (latent, sliding-window, hybrid with constant-state layers) and what they do to the memory limit, at 8-bit weights.

    python examples/inv55_attention_types.py --multiples | --plan [--stage N] | --run [--stage N] [--workers 2] | --report

Rung R4 (system-level simulator; nothing measured on hardware). The simulator's ``kv_scale`` (INV-16, default 1.0, bit-identical) is the KV-bytes override: KV bytes per token as a multiple of the dense grouped-query formula of the 70B shape.
It changes the bytes a token stores, moves and reads and nothing else; the step cost keeps 4 x layers x d_model x context FLOPs of attention. The reference rows showed that arithmetic
matters here (at 48K tokens of context the doubling of compute regains the target as well as bandwidth does), so this study adds the arithmetic options named below.

Two versions of each type are run. The main runs (``mla``, ``sw8k``, ...) set the KV bytes AND the attention arithmetic of the type through two simulator options (``kv_scale`` and
``attn_flops_scale`` / ``attn_prefill_scale``, brief INV-55, default 1.0, bit-identical); the ``_b`` runs set the KV bytes only (the arithmetic stays dense), the first runs of the study, kept as
the sensitivity. The arithmetic multiples: a window or a hybrid does its KV multiple of the dense work (decode and prompt), absorbed latent attention does 4.25 times the dense
multiply-adds a cached position at decode and 1.25 times at prefill (analytic table in the lab's write-up).

Attention types (all on the Llama-3-70B body, FP8 weights, FP8 KV from INV-06's stack, so only the KV differs from the reference):
``gqa`` the reference (kv_scale unset: the same job as INV-51 and INV-52, so their cached runs answer); ``mla`` 80 layers x (512 + 64) values against 80 x 2 x 8 x 128 (0.28125);
``sw8k`` and ``sw32k`` every layer keeps at most 8,192 or 32,768 tokens; ``h4`` and ``h8`` one layer in four or eight keeps full attention, the rest keep a constant state.
A window is not a multiple of context, so its multiple is, per workload, the decode-read-weighted mean of min(context, window) / context over the workload's steps (computed here
from the same task lists the simulator runs, seed 1; ``--multiples``). The hybrid multiple is the attention fraction plus the constant state expressed as tokens of the same
workload's mean context. Both are approximations of a per-session cap, stated in the write-up.

Designs (INV-51 and INV-52's): ``cap`` capacity-first (three chips of four HBM3e stacks, FP8 weights), ``spd`` speed-first (112 chips of 1 GiB SRAM, KV in HBM, 0.4 us a ring
step), and on commodity GPUs ``b200`` and ``h100`` (8 GPUs a node, FP8 weights, KV parked to host over PCIe, INV-25's setup but with 8-bit weights so every run here is at one precision).
Own caches; every earlier cache is read-only. Run under ``systemd-run --user --scope -p MemoryMax=6G nice -n 15``, at most 2 workers, only while load is under 6 and more than 12 GB is free.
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
import memory_hierarchy as mh  # noqa: E402
import inv52_sram_fp8 as i52  # noqa: E402  (registers INV-51/52's FP8 designs and points ``h`` at INV-52's files; overridden below)
import speed_vs_capacity as sv  # noqa: E402
from agentic import clean  # noqa: E402
from disagg_sim.workload import AGENT_WORKLOADS  # noqa: E402

h.CACHE = HERE / "inv55_cache.jsonl"
h.BRACKETS = HERE / "inv55_brackets.jsonl"
h.OUT = HERE / "inv55_attention_types.json"
h.PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv55.log")
h.READ_ONLY = list(dict.fromkeys(h.READ_ONLY + ["inv52_cache.jsonl"]))
MULT = HERE / "inv55_multiples.json"
FP8 = dict(weights_fp8=True, weight_fmt="fp8")

# ── shapes (Llama-3-70B body) ──
L, H_KV, D_HEAD = 80, 8, 128
KV_VALUES = 2 * H_KV * D_HEAD                       # values a token stores in one dense layer: K and V
MLA_SCALE = 576 / KV_VALUES                          # DeepSeek-V3 config.json: kv_lora_rank 512 + qk_rope_head_dim 64 values per token per layer
STATE_VALUES = 2 * 8192 * 16                         # one constant-state layer, Mamba-style: expand 2 x d_model 8192 x state 16 (Jamba's Mamba layer, arXiv:2403.19887; ASSUMPTION for this body)
STATE_BYTES, KV_BYTE = 2.0, 1.0                      # state held in 16 bits; the KV is FP8 in INV-06's stack
WINDOWS = {"sw8k": 8192, "sw32k": 32768}
HYBRIDS = {"h4": 4, "h8": 8}
VARIANTS = ("gqa", "mla", "sw8k", "sw32k", "h4", "h8")              # KV bytes and attention arithmetic both follow the attention type
VARIANTS_B = tuple(v + "_b" for v in VARIANTS[1:])                  # KV bytes only (the first runs of this study, kept as the sensitivity: the arithmetic stays that of dense attention)
MLA_ARITH, MLA_ARITH_PREFILL = 2 * (576 + 512) / (4 * D_HEAD), 2 * ((128 + 64) + 128) / (4 * D_HEAD)   # absorbed decode 4.25x; non-absorbed prompt (192-wide scores, 128-wide values) 1.25x of dense GQA

CODING = h.C70[h.CODING[0]]
C90 = h.C70[h.CODING[1]]
REA = h.C70[h.CELLS70[2]]
MEAS = h.PRESET_CELLS[0]
PUB = ("70B `agent-public` preset", "70b", None, None, "agent-public")
CELLS = {"coding": CODING, "tool90": C90, "reasoning": REA, "measured": MEAS, "public": PUB}


def cell_tasks(cell: tuple) -> list[dict]:
    if cell[4]:
        return AGENT_WORKLOADS[cell[4]].tasks()
    return sv.point_tasks({"t": cell[2], "wait_ms": 1.0, "seed": 1})      # the tasks do not depend on the tool wait


def step_contexts(cell: tuple) -> list[tuple[int, int]]:
    """(context at the first decode token of a step, output tokens) for every step of every task of the workload."""
    out = []
    for t in cell_tasks(cell):
        for s in t["steps"]:
            out.append((int(s["prefix_reused_tokens"] + s["new_input_tokens"]), int(s["output_tokens"])))
    return out


def context_stats(cell: tuple) -> dict:
    sc = [(c, o) for c, o in step_contexts(cell) if o > 0]
    tot = sum(o for _, o in sc)
    mean = sum(c * o for c, o in sc) / tot
    cs = sorted(sc)
    acc, q = 0, {}
    for c, o in cs:
        acc += o
        for p in (0.1, 0.5, 0.9):
            q.setdefault(p, c) if acc >= p * tot else None
    return {"decode_tokens": tot, "steps": len(sc), "mean_context_read_weighted": mean, "p10": q[0.1], "p50": q[0.5], "p90": q[0.9], "max": cs[-1][0]}


def window_multiple(cell: tuple, w: int) -> float:
    sc = [(c, o) for c, o in step_contexts(cell) if o > 0]
    return sum(o * min(c, w) for c, o in sc) / sum(o * c for c, o in sc)


def hybrid_multiple(cell: tuple, n: int) -> float:
    mean = context_stats(cell)["mean_context_read_weighted"]
    att = 1.0 / n
    state = (1 - att) * STATE_VALUES * STATE_BYTES / (KV_VALUES * KV_BYTE * mean)
    return att + state


def multiples() -> dict:
    out = {}
    for k, c in CELLS.items():
        out[k] = {"cell": c[0], "context": context_stats(c), "mla": MLA_SCALE, "gqa": 1.0,
                  **{v: window_multiple(c, w) for v, w in WINDOWS.items()}, **{v: hybrid_multiple(c, n) for v, n in HYBRIDS.items()}}
    return out


def scale_of(cell_key: str, variant: str) -> float | None:
    """The kv_scale of a variant in a cell, rounded to four places so the job identity is stable (None for the reference)."""
    if variant == "gqa":
        return None
    return round(multiples_cached()[cell_key][variant], 4)


_M: dict = {}


def multiples_cached() -> dict:
    if not _M:
        _M.update(json.loads(MULT.read_text()) if MULT.exists() else multiples())
    return _M


# ── designs ──
BASES = {"cap": sv.DESIGNS["70b"]["cap-fp8-mid"], "spd": sv.DESIGNS["70b"]["spd-fp8-mid"],
         "b200": dict(placement="b200", sram_gib=0.0, kv="park-host", **FP8), "h100": dict(placement="h100", sram_gib=0.0, kv="park-host", **FP8)}
BASES["cap1"] = dict(BASES["cap"], tp_force=1)       # fewer chips than INV-51's three: the chip rule's own count at 8-bit weights (the floor), one and two chips
BASES["cap2"] = dict(BASES["cap"], tp_force=2)       # (the chip rule's floor at 8-bit weights is two chips, so one and two give the same run)
BASES["cap4"] = dict(BASES["cap"], tp_force=4)       # more chips than INV-51's three, for bandwidth
BASES["cap6"] = dict(BASES["cap"], tp_force=6)
GPU = ("b200", "h100")


def dname(base: str, variant: str, cell_key: str) -> str:
    """The design name of (base, attention type) in a cell. The reference of cap and spd keeps INV-51's and INV-52's name so their brackets answer.
    The bytes-only runs keep the names they were first run under; the runs with attention arithmetic end in ``-ar``."""
    if variant == "gqa" and base in ("cap", "spd"):
        return {"cap": "cap-fp8-mid", "spd": "spd-fp8-mid"}[base]
    byt = variant.endswith("_b")
    v = variant[:-2] if byt else variant
    stem = f"{base}-mla" if v == "mla" else f"{base}-{v}-{cell_key}"      # one multiple of MLA for every workload
    return stem if (byt or v == "gqa") else stem + "-ar"


def register() -> None:
    for ck in CELLS:
        for b, d in BASES.items():
            for v in VARIANTS + VARIANTS_B:
                name = dname(b, v, ck)
                dd = dict(d)
                v0 = v[:-2] if v.endswith("_b") else v
                s = scale_of(ck, v0)
                if s is not None:
                    dd["kv_scale"] = s
                    if not v.endswith("_b"):                  # the attention arithmetic of the type: a window or a hybrid does its KV multiple of the work, latent attention more
                        dd["attn_flops_scale"], dd["attn_prefill_scale"] = (round(MLA_ARITH, 4), round(MLA_ARITH_PREFILL, 4)) if v == "mla" else (s, s)
                sv.DESIGNS["70b"][name] = dd


register()


def T(cell_key: str, seed: int, base: str, variant: str) -> tuple:
    return (CELLS[cell_key], seed, dname(base, variant, cell_key))


def stage_tasks(stage: int) -> list[tuple]:
    """Stages in priority order (each is a list of (cell, seed, design) brackets).
    1 coding cell, capacity-first, every attention type, seed 1 (cheap); 2 coding cell, speed-first, mla, sw8k and h8, seed 1; 3 capacity-first in the measured, public, reasoning and
    90% tool share cells, seed 1; 4 coding cell seeds 2 and 3, capacity-first; 5 commodity GPUs (B200 then H100) in the measured, public and reasoning cells, reference and mla, sw8k, h8, seed 1;
    6 coding cell speed-first seeds 2 and 3 (mla, h8); 7 speed-first in the other cells (mla, h8), seed 1; 8 sw32k and h4 speed-first, coding cell, seed 1; 9 capacity-first on one and two chips, coding cell, gqa, mla, h8; 10 the same on four and six chips; 11 capacity-first at 90% tool share."""
    V = VARIANTS
    out: list[tuple] = []
    if stage == 1:
        out += [T("coding", 1, "cap", v) for v in V]
    elif stage == 2:
        out += [T("coding", 1, "spd", v) for v in ("mla", "h8", "sw8k")]
    elif stage == 3:
        out += [T(c, 1, "cap", v) for c in ("measured", "public", "reasoning") for v in V]
    elif stage == 4:
        out += [T("coding", s, "cap", v) for s in (2, 3) for v in V]
    elif stage == 5:
        out += [T(c, 1, "b200", v) for c in ("measured", "public", "reasoning") for v in ("gqa", "mla", "sw8k", "h8")]
        out += [T("measured", 1, "h100", v) for v in ("gqa", "mla", "sw8k", "h8")]
    elif stage == 6:
        out += [T("coding", s, "spd", v) for s in (2, 3) for v in ("gqa", "mla", "h8")]       # the reference rows are INV-52's
    elif stage == 7:
        out += [T(c, 1, "spd", v) for c in ("measured", "reasoning") for v in ("mla", "h8")]
    elif stage == 8:
        out += [T("coding", 1, "spd", v) for v in ("sw32k", "h4")]
    elif stage == 11:                     # the 90% tool share case, capacity-first (KV held over long waits: the case where KV capacity bound)
        out += [T("tool90", 1, "cap", v) for v in V]
    elif stage == 10:                     # and on four and six chips, coding cell
        out += [T("coding", 1, b, v) for b in ("cap4", "cap6") for v in ("gqa", "mla", "h8")]
    elif stage == 9:                      # does the best chip count a copy move? capacity-first on one and two chips (three is stage 1), coding cell
        out += [T("coding", 1, b, v) for b in ("cap2",) for v in ("gqa", "mla", "h8")]
    return out


def run_all(plan: bool, stage: int, workers: int) -> None:
    done = h.load_done(h.BRACKETS)
    ref = {**cm.load_brackets(), **i52.load_ref(), **h.load_done(i52.h.BRACKETS if False else HERE / "inv52_brackets.jsonl")}
    todo = [t for t in stage_tasks(stage) if cm.task_key(*t) not in done and not (cm.task_key(*t) in ref and ref[cm.task_key(*t)].get("usd_per_task") is not None)]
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


BIND = HERE / "inv55_binding.jsonl"


def bind_tasks() -> list[tuple]:
    """INV-25's doubling test at the first failing count of the variants' brackets (memory capacity, memory bandwidth, compute, and a no-link-latency run), as INV-51 and INV-52 ran it
    on the reference rows (their records are read, not re-run)."""
    out = [T("coding", 1, "cap", v) for v in ("mla", "sw8k", "h8")] + [T("coding", 1, "spd", "h8")]
    out += [T(c, 1, "cap", v) for c in ("measured", "reasoning") for v in ("mla", "h8")]
    out += [T(c, 1, "b200", v) for c in ("measured", "reasoning") for v in ("gqa", "mla", "h8")]              # commodity GPUs (GPU brackets are quick)
    return out


def bind_one(arg: tuple) -> dict:
    import capacity_bisect as cb
    import reference_bottlenecks as rb  # noqa: F401  (installs the ``cf`` counterfactual in ``build_cfg``)
    from dataclasses import replace
    import disagg_sim.hardware as hw
    cell, seed, design = arg
    b = h.load_done(h.BRACKETS)[cm.task_key(cell, seed, design)]
    cache = h.make_cache()
    run = cm.Runner(cache, True, path=h.CACHE)
    src = cm.src_of(cache, cell, seed)
    base = __import__("probe_audit").base_of(cell, design, src, seed)
    hi = b["hi"]
    out = {"key": cm.task_key(cell, seed, design), "hi": hi, "slo": {}}
    out["slo"]["base"] = run(cb.probe_job(base, hi)).get("slo_attainment")
    for c in ("kvcap", "bw", "flops"):
        out["slo"][c] = run(dict(cb.probe_job(base, hi), cf=c)).get("slo_attainment")
    if design.startswith("spd"):                     # the link term only exists for the many-chip design
        lk = base.get("link") or "nvlink5"
        nl = "nolink:" + lk
        if nl not in hw.LINKS:
            hw.LINKS[nl] = replace(hw.LINKS[lk], latency=1e-9)
        out["slo"]["link"] = run(cb.probe_job(dict(base, link=nl), hi)).get("slo_attainment")
    cm._append(BIND, out)
    return out


def run_bind(plan: bool, workers: int) -> None:
    done = {json.loads(l)["key"] for l in BIND.read_text().splitlines() if l.strip()} if BIND.exists() else set()
    bk = h.load_done(h.BRACKETS)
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


def report() -> None:
    """examples/inv55_attention_types.json: every bracket of this study and the reference rows it is compared with, with the multiples used."""
    done = h.load_done(h.BRACKETS)
    ref = {**cm.load_brackets(), **i52.load_ref(), **h.load_done(HERE / "inv52_brackets.jsonl")}
    rows = []
    for ck, cell in CELLS.items():
        for seed in (1, 2, 3):
            for base in BASES:
                for v in VARIANTS + VARIANTS_B:
                    k = cm.task_key(cell, seed, dname(base, v, ck))
                    r = done.get(k) or (ref.get(k) if v == "gqa" else None)
                    if r is not None and r.get("design") != dname(base, v, ck):      # a name shared by two keys cannot occur; guard anyway
                        continue
                    if r is None:
                        continue
                    d = sv.DESIGNS["70b"][dname(base, v, ck)]
                    rows.append(dict(r, cell_key=ck, base=base, variant=v, kv_scale=d.get("kv_scale", 1.0), attn_flops_scale=d.get("attn_flops_scale", 1.0), attn_prefill_scale=d.get("attn_prefill_scale", 1.0), placement=d["placement"], sram_gib=d["sram_gib"], rule_usd_per_hour=mh.usd_per_hour(d["placement"], d["sram_gib"]), from_reference=k not in done))
    bind = {}
    if BIND.exists():
        bind = {json.loads(l)["key"]: json.loads(l) for l in BIND.read_text().splitlines() if l.strip()}
    for f in ("inv51_binding.jsonl", "inv52_binding.jsonl"):          # the reference rows' own doubling runs
        for l in (HERE / f).read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r["key"].endswith(("|cap-fp8-mid", "|spd-fp8-mid")):
                    bind.setdefault(r["key"], r)
    out = {"meta": {"multiples": multiples_cached(), "mla_scale": MLA_SCALE, "mla_arith_decode": round(MLA_ARITH, 4), "mla_arith_prefill": round(MLA_ARITH_PREFILL, 4), "state_values_per_layer": STATE_VALUES, "state_bytes": STATE_BYTES, "windows": WINDOWS,
                    "hybrids": HYBRIDS, "n_max": h.N_MAX}, "rows": rows, "binding": bind}
    h.OUT.write_text(json.dumps(clean(out), indent=1, sort_keys=True) + "\n")
    print(len(rows), "rows ->", h.OUT)


if __name__ == "__main__":
    a = sys.argv[1:]
    stg = int(a[a.index("--stage") + 1]) if "--stage" in a else 1
    wk = int(a[a.index("--workers") + 1]) if "--workers" in a else 2
    if "--bind" in a:
        run_bind("--plan" in a, min(wk, 2))
    elif "--multiples" in a:
        m = multiples()
        MULT.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
        print(json.dumps(m, indent=1))
    elif "--report" in a:
        report()
    else:
        run_all("--plan" in a, stg, min(wk, 2))
