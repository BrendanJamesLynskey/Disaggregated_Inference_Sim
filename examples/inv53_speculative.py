"""INV-53: speculative decoding on INV-52's like-for-like designs (8-bit weights, 8-bit KV cache), at the evidenced link latency per ring step (middle, 0.4 us).

    python examples/inv53_speculative.py --plan [--stage N] | --run [--stage N] [--workers 2] | --report | --check | --cutoff | --placement

Same job identity, cells and bracketing probe as ``inv52_sram_fp8.py``. The designs are INV-52's: ``spd`` speed-first (112 chips a copy at 70B, 10 at 8B), ``hyb`` hybrid (80 and 10),
``cap`` capacity-first (three HBM chips at 70B, ``cap8`` one chip at 8B). Each is run with a speculative setting, named in the design key between the weight tag and the link level:
``hdKaNN`` a draft head on the target's own chips (``draft="mtp"``, one layer of the target) with k drafted tokens and acceptance NN per cent a drafted token; ``lk279`` / ``lk380`` the
prompt-lookup drafter (k = 4) at repeated-4-gram shares 0.1791 and 0.4791, which the INV-22 curve maps to 2.79 and 3.80 tokens a verify step (INV-22c's replay of real agent turns; the
L4 run and the curve at INV-22c's measured share 0.48); ``sm4a70`` a separate draft model (Llama-3-8B, spread over the same chips, 70B target only), k = 4, acceptance 0.7. The job keys
``spec_k``, ``spec_alpha``, ``spec_draft``, ``spec_drafter``, ``spec_share`` are opt-in in ``memory_hierarchy.build_cfg`` (absent from every earlier job); they switch on
``Speculative.on_parallel``, which allows pipeline parallelism with speculation and prices the draft on the target's layout. Acceptance is an assumption (a parameter) everywhere except
the lookup shares. The no-speculation reference of every cell is INV-52's / INV-51's bracket of the same design, read from their files. Own caches; earlier INVs' read-only. Run under
``systemd-run --user --scope -p MemoryMax=6G nice -n 15``, at most 2 workers. ``--cutoff`` is arithmetic on the cost model (no simulation): the decode-batch size at which a verify
pass stops paying, per design.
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
import inv52_sram_fp8 as i52  # noqa: E402   (registers INV-52's designs in speed_vs_capacity.DESIGNS)
import memory_hierarchy as mh  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import clean  # noqa: E402
from disagg_sim.hardware import LINK_LATENCY_US, LINK_LEVELS  # noqa: E402

h.CACHE = HERE / "inv53_cache.jsonl"
h.BRACKETS = HERE / "inv53_brackets.jsonl"
h.OUT = HERE / "inv53_speculative.json"
h.PROGRESS = Path("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv53.log")
h.READ_ONLY = h.READ_ONLY + ["inv48_hybrid_cache.jsonl", "inv49_cache.jsonl", "inv51_cache.jsonl", "inv52_cache.jsonl"]
INV49, INV51, INV52 = HERE / "inv49_brackets.jsonl", HERE / "inv51_brackets.jsonl", HERE / "inv52_brackets.jsonl"
SHARE_279, SHARE_380 = 0.1791, 0.4791          # repeated-4-gram share (INV-22 power curve, k = 4) giving 2.79 and 3.80 tokens a verify step
ALPHAS, KS = (50, 70, 90), (2, 4, 8)

BASES = {"70b": {"spd": "spd-fp8", "hyb": "hyb-fp8", "cap": "cap-fp8"}, "8b": {"spd": "spd-fp8", "hyb": "hyb-fp8", "cap": "cap8-fp8"}}


def spec_keys(code: str) -> dict:
    """The job keys of a speculative setting code."""
    if code.startswith("hd"):
        k, a = code[2:].split("a")
        return dict(spec_k=int(k), spec_alpha=int(a) / 100, spec_draft="mtp")
    if code == "lk279":
        return dict(spec_k=4, spec_drafter="lookup", spec_share=SHARE_279)
    if code == "lk380":
        return dict(spec_k=4, spec_drafter="lookup", spec_share=SHARE_380)
    if code == "sm4a70":
        return dict(spec_k=4, spec_alpha=0.7, spec_draft="llama3-8b")
    raise ValueError(code)


CODES = [f"hd{k}a{a}" for k in KS for a in ALPHAS] + ["lk279", "lk380", "sm4a70"]
for _size, _bases in BASES.items():
    for _b in _bases.values():
        for _c in CODES:
            if _c == "sm4a70" and _size == "8b":
                continue
            _base = sv.DESIGNS[_size][f"{_b}-mid"]
            sv.DESIGNS[_size][f"{_b}-{_c}-mid"] = dict(_base, **spec_keys(_c))

C70, C8 = h.C70, h.C8
CODING, MEAS, REA = C70[h.CODING[0]], h.PRESET_CELLS[0], C70[h.CELLS70[2]]
C90 = C70[h.CODING[1]]
E8 = C8[h.CELLS8[0]]
ALL_CELLS = (CODING, MEAS, REA, C90, E8)
MAIN = "hd4a70"


def dn(kind: str, size: str, code: str | None) -> str:
    b = BASES[size][kind]
    return f"{b}-{code}-mid" if code else f"{b}-mid"


def stage_tasks(stage: int) -> list[tuple]:
    """Stages in priority order (trimmed to fit the time: outside 70B coding 2% only acceptance 0.7). 1: 70B coding 2% seed 1, capacity-first: the head grid (k 2, 4, 8 x acceptance
    0.5, 0.7, 0.9), both lookups and the separate draft; 2: speed-first and hybrid at the main point (head, k 4, acceptance 0.7) and lookup 2.79, then seeds 2 and 3 of the main point for
    the three designs; 3: the other cells at acceptance 0.7: the main point for the three designs and capacity-first at k 2 and 8; 4: the cross of the head grid for speed-first and hybrid in
    coding (k 2 and 8 at 0.7, acceptance 0.5 and 0.9 at k 4); 5: the separate draft and lookup 3.80 for speed-first and hybrid, lookup 2.79 in the measured trace and 8B coding."""
    out = []
    S = ("spd", "hyb", "cap")
    if stage == 1:
        out += [(CODING, 1, dn("cap", "70b", c)) for c in [MAIN] + [f"hd{k}a{a}" for k in KS for a in ALPHAS if f"hd{k}a{a}" != MAIN] + ["lk279", "lk380", "sm4a70"]]
    elif stage == 2:
        out += [(CODING, 1, dn(k, "70b", c)) for c in (MAIN, "lk279") for k in ("hyb", "spd")]
        out += [(CODING, sd, dn(k, "70b", MAIN)) for sd in (2, 3) for k in S]
    elif stage == 3:
        for c in (C90, MEAS, REA):
            out += [(c, 1, dn(k, "70b", MAIN)) for k in S]
            out += [(c, 1, dn("cap", "70b", f"hd{k}a70")) for k in (2, 8)]
        out += [(E8, 1, dn(k, "8b", MAIN)) for k in S] + [(E8, 1, dn("cap", "8b", f"hd{k}a70")) for k in (2, 8)]
    elif stage == 4:
        out += [(CODING, 1, dn(k, "70b", f"hd{kk}a{a}")) for k in ("spd", "hyb") for kk, a in ((2, 70), (8, 70), (4, 50), (4, 90))]
    elif stage == 5:
        out += [(CODING, 1, dn(k, "70b", c)) for c in ("sm4a70", "lk380") for k in ("spd", "hyb")]
        out += [(MEAS, 1, dn(k, "70b", "lk279")) for k in S] + [(E8, 1, dn(k, "8b", "lk279")) for k in S]
    elif stage == 6:      # two more seeds of the main point (the speculative cost of capacity-first varied threefold between seeds 1 to 3)
        out += [(CODING, sd, dn(k, "70b", MAIN)) for sd in (4, 5) for k in S]
    return out


def load_ref() -> dict:
    return {**h.load_done(INV49), **h.load_done(INV51), **h.load_done(INV52)}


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


def built_sim(size: str, design: str, cell=None):
    """The built simulation of a design's job (not a default): ``build_cfg`` then ``Simulation``."""
    from disagg_sim.sim import Simulation
    cell = cell or {"70b": CODING, "8b": E8}[size]
    src = {"point": {"t": cell[2], "wait_ms": 4000.0}}
    job = sv.job_for(size, design, src, "light")
    cfg, info = mh.build_cfg(job)
    return Simulation(cfg, []), info


def check_precision() -> dict:
    """Build the main-point simulation of every design and read what it will use: weights, KV cache, chips, the speculative setting."""
    out = {}
    for size in ("70b", "8b"):
        for kind in ("spd", "hyb", "cap"):
            for code in (None, MAIN, "lk279", "sm4a70"):
                if code == "sm4a70" and size == "8b":
                    continue
                d = dn(kind, size, code)
                sim, info = built_sim(size, d)
                m, sp = sim.cfg.model, sim.cfg.speculative
                out[f"{size}|{d}"] = {"weight_bytes": m.weight_bytes, "kv_bytes": m.kv_bytes, "weight_format": sim.cfg.weight_format, "kv_format": sim.cfg.kv_format,
                                      "chips": info["chips_per_instance"], "tp": info["tp"], "pp": info["pp"], "pp_microbatches": sim.cfg.parallel.pp_microbatches,
                                      "speculative": None if sp is None else dict(draft=sp.draft, gamma=sp.gamma, alpha=sp.alpha, drafter=sp.drafter, ngram_share=sp.ngram_share,
                                                                                   on_parallel=sp.on_parallel)}
    return out


# ------------------------------------------------------------------------------------------ the batch cutoff (arithmetic, no simulation)
CUT_B = (1, 2, 4, 8, 16, 32, 64, 128, 256)
CUT_CTX = (4096, 16384)


def cutoff() -> dict:
    """Per design and setting: time of one decode step with and without a verify pass, and the speed-up of one row's token rate = expected tokens a pass x t_plain / t_spec, at decode
    batch b rows each holding ``ctx`` tokens of context. The same b rows on the same chips, so the per-chip token rate moves by the same factor. The simulator's own step costs
    (``decode_sum`` and ``spec_cost``), no queueing, no prefill in the step. Crossing = the first b where the factor is under 1."""
    from disagg_sim.speculative import expected_tokens, lookup_expected_tokens
    out = {}
    for size, cells in (("70b", CODING), ("8b", E8)):
        for kind in ("spd", "hyb", "cap"):
            for code in (MAIN, "hd4a50", "hd4a90", "hd8a70", "hd2a70", "lk279", "lk380") + (("sm4a70",) if size == "70b" else ()):
                d = dn(kind, size, code)
                sim, info = built_sim(size, d)
                inst = sim.instances[0] if hasattr(sim, "instances") else None
                if inst is None:
                    raise RuntimeError("no instance to price steps on")
                sp = sim.cfg.speculative
                et = lookup_expected_tokens(sp.ngram_share, sp.gamma, sp.curve) if sp.drafter == "lookup" else expected_tokens(sp.alpha, sp.gamma)
                rows = {}
                for ctx in CUT_CTX:
                    r = []
                    for b in CUT_B:
                        tp_ = inst.cost.decode_sum(ctx * b, b).time
                        ts = inst.spec_cost(ctx * b, b, []).time
                        r.append(dict(b=b, plain_s=tp_, spec_s=ts, factor=et * tp_ / ts))
                    cross = next((x["b"] for x in r if x["factor"] < 1.0), None)
                    rows[str(ctx)] = dict(rows=r, crossing_b=cross)
                out[f"{size}|{d}"] = dict(size=size, kind=kind, code=code, expected_tokens=et, chips=info["chips_per_instance"], by_ctx=rows)
    return out


# ------------------------------------------------------------------------------------------ a draft on one extra chip (arithmetic, not simulated)
RTT_US = (0.4, 2.0, 10.0, 50.0)       # ring-step class, then a host round trip (2 to 50 us)


def placement() -> dict:
    """The 70B target's draft model (Llama-3-8B, 8-bit) on ONE extra capacity-first chip, reached by a round trip, against the draft head on the target's own chips. Per decode step of
    b rows of ``ctx`` tokens: the target's verify pass (``step_spec``, no draft), k draft passes on the extra chip (the same cost model, one device, nothing parallel: the chip runs its k
    passes back to back without leaving it), and one round trip (the drafted tokens out, the verified tokens back). The factor is expected tokens x plain step time / this step time, as
    ``cutoff``. Not simulated: no queueing, the chip's own KV for the draft and its capacity for every session of the instance are not charged, so the factor is an upper bound."""
    from dataclasses import replace as rep
    from disagg_sim.hardware import MODELS, CostModel
    from disagg_sim.speculative import expected_tokens
    out = {}
    capsim = built_sim("70b", dn("cap", "70b", None))[0]
    dm = rep(MODELS["llama3-8b"], weight_bytes=1.0, kv_bytes=1.0)
    dc = CostModel(dm, capsim.cfg.device, 1, 0.0)
    k, a, ctx = 4, 0.7, 4096
    et = expected_tokens(a, k)
    for kind in ("spd", "hyb", "cap"):
        inst = built_sim("70b", dn(kind, "70b", MAIN))[0].instances[0]
        for b in (1, 8, 32):
            plain = inst.cost.decode_sum(ctx * b, b).time
            verify = inst.cost.step_spec(ctx * b, b, k + 1).time
            head = inst.spec_cost(ctx * b, b, []).time
            draft1 = sum(dc.decode_sum(ctx * b + j * b, b).time for j in range(k))
            out[f"{kind}|b{b}"] = dict(kind=kind, b=b, ctx=ctx, k=k, alpha=a, expected_tokens=et, plain_s=plain, verify_s=verify, head_step_s=head, head_factor=et * plain / head,
                                       draft_one_chip_s=draft1, extra_chip={f"{r}": dict(step_s=verify + draft1 + r * 1e-6, factor=et * plain / (verify + draft1 + r * 1e-6)) for r in RTT_US})
    return out


def report() -> None:
    mine = h.load_done(h.BRACKETS)
    done = {**load_ref(), **mine}
    rows = []
    keep_ref = {"cap-fp8", "spd-fp8", "hyb-fp8", "cap8-fp8"}
    cell_names = {c[0] for c in ALL_CELLS}
    for r in done.values():
        base, lv = r["design"].rsplit("-", 1)
        if lv != "mid" or r["cell"] not in cell_names:
            continue
        spec = r["key"] in mine
        if not spec and base not in keep_ref:
            continue
        d = sv.DESIGNS[r["size"]].get(r["design"])
        if d is not None:
            rows.append(dict(r, placement=d["placement"], sram_gib=d["sram_gib"], tp_force=d.get("tp_force"), fp8=True, spec=spec,
                             rule_usd_per_hour=mh.usd_per_hour(d["placement"], d["sram_gib"])))
        else:
            rows.append(dict(r, fp8=bool(r.get("fp8", True)), spec=False))
    out = {"meta": {"levels_us_per_step": {k: dict(zip(LINK_LEVELS, v)) for k, v in LINK_LATENCY_US.items()}, "class": "scale-up-switch", "precision_check": check_precision(),
                    "cutoff": cutoff(), "placement": placement(), "lookup_shares": {"2.79": SHARE_279, "3.80": SHARE_380}}, "rows": rows}
    h.OUT.write_text(json.dumps(clean(out), indent=1, sort_keys=True) + "\n")
    print(len(rows), "rows ->", h.OUT)


if __name__ == "__main__":
    a = sys.argv[1:]
    stg = int(a[a.index("--stage") + 1]) if "--stage" in a else 1
    wk = int(a[a.index("--workers") + 1]) if "--workers" in a else 2
    if "--check" in a:
        print(json.dumps(check_precision(), indent=1))
    elif "--placement" in a:
        print(json.dumps(placement(), indent=1))
    elif "--cutoff" in a:
        print(json.dumps(cutoff(), indent=1))
    elif "--report" in a:
        report()
    else:
        run_all("--plan" in a, stg, min(wk, 2))
