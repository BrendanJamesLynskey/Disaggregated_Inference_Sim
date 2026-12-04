"""Model churn (brief INV-16): does a smaller KV per token, or a mixture of experts, move INV-08's and INV-15's memory answers?

    python examples/model_churn.py --phase shapes --wait    # 3x3 maps, the three measured presets and the winner check, per shape
    python examples/model_churn.py --phase scale --wait     # KV-per-token multiplier at the cell nearest a crossover
    python examples/model_churn.py --phase seed2 --wait     # INV-15's 70B map, second seed
    python examples/model_churn.py --report                 # examples/model_churn.json from the caches, no simulation

Run it only while the machine has room (load under 6, more than 12 GB available; ``--wait`` polls) and under
``systemd-run --user --scope -p MemoryMax=8G nice``.

Method. Rung R4 (the system-level simulator; nothing measured on hardware). The simulator gets one opt-in model option,
``ModelSpec.kv_scale`` (KV bytes per token as a multiple of the dense GQA formula; 1.0 = off, bit-identical). Each published KV
design is expressed as the multiple that reproduces its published KV size, and its arithmetic is in ``SHAPES`` below:

* ``dense-gqa``: Llama-3-70B as in INV-08 and INV-15 (80 layers, 8 KV heads of 128 values, K and V): 2 x 80 x 8 x 128 values.
* ``mla``: the same 70B body with the KV of multi-head latent attention as configured in DeepSeek-V3 (a 512-value latent plus 64
  rotary values per layer, shared by all heads, so 576 values per token per layer): 80 x 576 values.
* ``hybrid-window``: the same 70B body with the layer pattern of Gemma 3 (5 sliding-window layers of 1,024 tokens to each global
  layer): one layer in six keeps the whole context, the rest keep at most 1,024 tokens. A multiple of context length is not an
  exact model of a capped layer, so the multiple is the trace-weighted average over the ``agent`` preset (ASSUMPTION; 0.177 to 0.204
  over the three measured presets).
* ``moe-gqa``: Mixtral-8x22B (56 layers, 8 experts, top-2, GQA with 8 KV heads), the nearest published open mixture of experts to a
  70B-class active compute that the simulator expresses (39B active; no open model of about 70B active parameters was found).
* ``moe-mla``: a DeepSeek-V3 shape (256 experts, top-8, one shared, MLA), FP8 weights; the speed-first design does not fit in 640 chips.

The workload axes, the two designs, INV-06's software stack, the light-load run, the capacity probe and the scoring are exactly
INV-15's (``speed_vs_capacity.py``); the grid is 3 x 3 (``T_GRID`` 0, 0.6, 1 and ``S_GRID`` 0.02, 0.30, 0.90 of INV-15's). The
winner check adds INV-08's placements ``hbm-1`` and ``sram-only`` (1 GiB) to the two designs and the GPUs, at the three measured
presets. The dense shape's jobs are INV-15's and INV-08's own, so their cached runs are reused.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import memory_hierarchy as mh  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import job_id, load_cache  # noqa: E402
from disagg_sim.hardware import MODELS  # noqa: E402

CACHE = HERE / "model_churn_cache.jsonl"
OUT = HERE / "model_churn.json"
LOG = HERE / "model_churn.log"
INV15_CACHE = HERE / "speed_vs_capacity_cache.jsonl"

T_GRID = [0.0, 0.6, 1.0]
S_GRID = [0.02, 0.30, 0.90]
SCALES = [1.0, 0.5, 0.25, 0.125, 0.0625]          # the KV multiplier ladder, down to 1/16 of dense GQA
GEMMA_PATTERN, GEMMA_WINDOW = 6, 1024              # Gemma 3: one global layer in six, 1,024-token windows (config.json)

SHAPES = {
    "dense-gqa": dict(model="llama3-70b", kv_scale=None,
                      label="dense GQA (Llama-3-70B)", kv_values="2 x 80 layers x 8 KV heads x 128 = 163,840 values",
                      source="Llama-3-70B config (80 layers, 8 KV heads, head dim 128); INV-08, INV-15"),
    "mla": dict(model="llama3-70b", kv_scale=576 / (2 * 8 * 128),
                label="latent attention (70B body, MLA KV)", kv_values="80 layers x (512 + 64) = 46,080 values",
                source="DeepSeek-V3 config.json: kv_lora_rank 512, qk_rope_head_dim 64; arXiv:2405.04434 (MLA; 'reduces the KV cache by 93.3%' for DeepSeek-V2 against its dense 67B)"),
    "hybrid-window": dict(model="llama3-70b", kv_scale=0.19,
                          label="sliding-window hybrid (70B body, 5 local : 1 global, 1,024 window)",
                          kv_values="(80/6 global + 80 x 5/6 local capped at 1,024 tokens) x 2 x 8 x 128 = 0.19 of dense on the agent trace",
                          source="Gemma 3 config.json (sliding_window 1024, sliding_window_pattern 6); arXiv:2503.19786 (5:1 local to global, 1,024 span)"),
    "moe-gqa": dict(model="mixtral-8x22b", kv_scale=None,
                    label="mixture of experts, GQA (Mixtral-8x22B shape, 39B active)", kv_values="2 x 56 layers x 8 KV heads x 128 = 114,688 values",
                    source="Mixtral-8x22B-v0.1 config.json (56 layers, 8 experts, top-2, 8 KV heads, d_model 6144, expert width 16,384)"),
    "moe-mla": dict(model="deepseek-v3-shape", kv_scale=None, weights_fp8=True,
                    label="mixture of experts, latent attention (DeepSeek-V3 shape, 37B active)", kv_values="61 layers x 576 = 35,136 values",
                    source="arXiv:2412.19437 and DeepSeek-V3 config.json (61 layers, 256 routed experts top-8 + 1 shared, MLA 512 + 64)"),
}
DESIGNS = {"capacity": dict(placement="hbm-4", sram_gib=0.0, kv="native"),
           "speed": dict(placement="sram+hbm-kv", sram_gib=1.0, kv="native"),          # pp_mb = pp of the shape, added below
           "h100": dict(placement="h100", sram_gib=0.0, kv="native"),
           "b200": dict(placement="b200", sram_gib=0.0, kv="native")}
EXTRA = {"hbm1": dict(placement="hbm-1", sram_gib=0.0, kv="native"),                    # the winner check, measured presets only
         "sram_only": dict(placement="sram-only", sram_gib=1.0, kv="native")}
SEEDS_SECOND = 2


def model_of(shape: str):
    sh = SHAPES[shape]
    m = MODELS[sh["model"]]
    if sh.get("kv_scale"):
        m = replace(m, kv_scale=sh["kv_scale"])
    if sh.get("weights_fp8"):
        m = replace(m, weight_bytes=1.0)
    return m


def chips_of(shape: str, placement: str = "sram+hbm-kv", sram_gib: float = 1.0):
    """(tp, pp) of the shape on that placement, or None when it needs more than ``mh.MAX_CHIPS`` chips."""
    return mh.choose_chips(model_of(shape), placement, sram_gib)


def job_for(shape: str, design: str, src: dict, kind: str, scale: float | None = None, seed: int = 1) -> dict:
    sh = SHAPES[shape]
    d = dict(DESIGNS.get(design) or EXTRA[design])
    if design in ("speed", "sram_only"):
        tp_pp = chips_of(shape, d["placement"], d["sram_gib"])
        if tp_pp is None:
            raise ValueError(f"{shape}: {design} needs over {mh.MAX_CHIPS} chips")
        d["pp_mb"] = tp_pp[1]
    job = dict(model=sh["model"], stack=mh.STACK, **d, **src)
    job.setdefault("preset", "agent")
    ks = scale if scale is not None else sh.get("kv_scale")
    if ks:
        job["kv_scale"] = ks
    if sh.get("weights_fp8"):
        job["weights_fp8"] = True
    if seed != 1:
        job["seed"] = seed
    if kind == "light":
        return dict(job, rate=sv.LIGHT_RATE, n=sv.LIGHT_N, stage=1)
    if kind == "probe":
        return dict(job, rate=mh.PROBE_RATE, n=sv.PROBE_N, stage=4)
    return dict(job, rate=mh.PROBE_RATE, n=int(kind[3:]), stage=5)


def pt(t: float, wait_ms: float, share: float | None = None, seed: int = 1) -> dict:
    d = {"t": t, "wait_ms": wait_ms}
    if share is not None:
        d["share"] = share
    if seed != 1:
        d["seed"] = seed
    return {"point": d}


def cal_job(shape: str, t: float, seed: int = 1, scale: float | None = None) -> dict:
    return job_for(shape, "capacity", pt(t, sv.CAL_WAIT_MS, seed=seed), "light", scale, seed)


def wait_for_share(cache: dict, shape: str, t: float, share: float, seed: int = 1) -> float | None:
    r = cache.get(job_id(cal_job(shape, t, seed)))
    if r is None or "error" in r or not r.get("tool_wait_frac"):
        return None
    f0 = r["tool_wait_frac"]
    return round(sv.CAL_WAIT_MS * (1 - f0) / f0 * share / (1 - share), 3)


def designs_for(shape: str, src: dict, extra: bool) -> list[str]:
    out = [d for d in DESIGNS if d != "speed" or chips_of(shape) is not None]
    return out + (list(EXTRA) if extra else [])


def point_jobs(shape: str, src: dict, seed: int = 1, extra: bool = False, kinds=("light", "probe"), scale=None) -> list[dict]:
    out = []
    for d in designs_for(shape, src, extra):
        try:
            out += [job_for(shape, d, src, k, scale, seed) for k in kinds]
        except ValueError:
            pass
    return out


def low_jobs(cache: dict, shape: str, src: dict, seed: int = 1, extra: bool = False, scale=None) -> list[dict]:
    out = []
    for d in designs_for(shape, src, extra):
        try:
            p = cache.get(job_id(job_for(shape, d, src, "probe", scale, seed)))
        except ValueError:
            continue
        if p is not None and "error" not in p and (p["slo_attainment"] is None or p["slo_attainment"] < mh.SLO_TARGET):
            out += [job_for(shape, d, src, f"low{n}", scale, seed) for n in mh.LOW_PROBES]
    return out


def grid_srcs(cache: dict, shape: str, ts, ss, seed: int = 1) -> list[dict]:
    out = []
    for t in ts:
        for s in ss:
            w = wait_for_share(cache, shape, t, s, seed)
            if w is not None:
                out.append(pt(t, w, s, seed))
    return out


def stage(jobs: list[dict], cache: dict, a, log) -> None:
    sv.run_jobs(jobs, cache, CACHE, a.workers, a.wait, log)


def phase_shapes(a, cache, log, shapes) -> None:
    for shape in shapes:
        log(f"shape {shape}: calibration")
        stage([cal_job(shape, t) for t in T_GRID], cache, a, log)
        grid = grid_srcs(cache, shape, T_GRID, S_GRID)
        presets = [{"preset": p} for p in sv.PRESETS]
        stage([j for s in grid for j in point_jobs(shape, s)] + [j for s in presets for j in point_jobs(shape, s, extra=True)], cache, a, log)
        stage([j for s in grid for j in low_jobs(cache, shape, s)] + [j for s in presets for j in low_jobs(cache, shape, s, extra=True)], cache, a, log)
        log(f"shape {shape}: done")


def best_cell(cache: dict) -> dict | None:
    """The dense-GQA 3 x 3 cell with the smallest speed-over-capacity cost ratio (the cell nearest a crossover)."""
    import model_churn_report as rep
    best = None
    for src in grid_srcs(cache, "dense-gqa", T_GRID, S_GRID):
        r = rep.point_record(cache, "dense-gqa", src).get("cost", {}).get("speed_over_capacity")
        if r is not None and (best is None or r < best[0]):
            best = (r, src)
    return best[1] if best else None


def phase_scale(a, cache, log) -> None:
    src = best_cell(cache)
    log(f"scale ladder at {src}")
    for sc in SCALES[1:]:
        stage(point_jobs("dense-gqa", src, scale=sc), cache, a, log)
        stage(low_jobs(cache, "dense-gqa", src, scale=sc), cache, a, log)
        import model_churn_report as rep
        r = rep.point_record(cache, "dense-gqa", src, scale=sc)
        log(f"scale {sc}: cost ratio speed/capacity = {r.get('cost', {}).get('speed_over_capacity')}")


def phase_seed2(a, cache, log) -> None:
    sd = SEEDS_SECOND
    ts, ss = sv.T_GRID, sv.S_GRID
    log("seed 2: calibration")
    stage([cal_job("dense-gqa", t, sd) for t in ts], cache, a, log)
    grid = grid_srcs(cache, "dense-gqa", ts, ss, sd)
    presets = [{"preset": p} for p in sv.PRESETS]
    stage([j for s in grid + presets for j in point_jobs("dense-gqa", s, sd)], cache, a, log)
    stage([j for s in grid + presets for j in low_jobs(cache, "dense-gqa", s, sd)], cache, a, log)
    log("seed 2: done")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="shapes", choices=["shapes", "scale", "seed2"])
    ap.add_argument("--shapes", default=",".join(SHAPES))
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    cache = load_cache(INV15_CACHE)
    cache.update(load_cache(CACHE))
    logf = open(LOG, "a")

    def log(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    if a.report:
        import model_churn_report as rep
        rep.build(cache)
        return
    if a.phase == "shapes":
        phase_shapes(a, cache, log, a.shapes.split(","))
    elif a.phase == "scale":
        phase_scale(a, cache, log)
    else:
        phase_seed2(a, cache, log)


if __name__ == "__main__":
    main()
