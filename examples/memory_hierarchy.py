"""The memory-hierarchy sweep (brief INV-08): where the weights and the KV cache live in a token-in, token-out inference
system for agent workloads, for one generic accelerator family built from the ``sram-asic`` structure and INV-05's node
table, against H100 and B200 at the same software stack.

    python examples/memory_hierarchy.py                 # stages 1 and 2 -> examples/memory_hierarchy.json (about 1 hour, 2 workers)
    python examples/memory_hierarchy.py --stage 3       # the tool-wait sensitivity re-runs (adds to the same cache)
    python examples/memory_hierarchy.py --quick         # a small grid, to test the script (not recorded)
    python examples/memory_hierarchy.py --report        # tables, JSON and PNGs from the cache, no simulation

Run it only while the machine has room (load under 6 and more than 12 GB free: ``--wait`` polls for that, bounded) and under
``systemd-run --user --scope -p MemoryMax=8G nice``.

Method. Rung R4 (the system-level simulator; nothing measured on a chip or a GPU). Every point is ``agentic.py``'s run (two
colocated instances of one model; ``agent`` and ``agent-measured`` workloads; per-task metrics) on one system with INV-06's
software stack on: prefix caching, adaptive tool-wait KV policy (or keep, see the KV placement), chunked prefill, FP8 KV.
Speculative decoding is NOT in the primary stack, because the simulator does not model it with pipeline parallelism and the
all-on-chip configurations need pipeline stages; the baselines are also run with it (``spec`` rows) to show what it adds.

A screen, not a factorial (stated in the JSON ``meta``). Stage 1: every device configuration of ``configs()`` at the reference
load (0.1 sessions/s), 2 workloads x 3 models. Stage 2: the best configuration of every weight placement per cell (by busy cost per
successful task, latency target met first) and the baselines at five offered loads (0.1 to 10 sessions/s; with 40 or 60 sessions per
run the in-progress sessions saturate near 35, so these runs show tokens/s/user against tokens/s/device (the Pareto chart) and NOT
capacity). Stage 4 (the capacity probe): the best TWO configurations of every placement and the baselines (and the speculative-decoding variant of every single-stage
configuration, the only kind the simulator can run with it), one run each with the
sessions arriving at 3 per second; ``score`` extrapolates the probe's concurrency to the sessions the instances could hold at the
latency target by the utilisation law (busy time and KV occupancy), then applies Little's law to get capital cost and static energy
per successful task. The capacity is therefore an extrapolation from one probe, labelled as such, not a simulated saturation. Stage 5: the configurations that miss
the target at the full probe are probed again with 16, 8 and 4 sessions, and the highest concurrency that meets it is the one scored.
Stage 3: the probes with every tool wait x0.25 and x4. Every other sensitivity (SRAM cost per MB, static power, node, electricity price, the
utilisation limit and the cost of a pipeline that overlaps steps) is an exact re-scoring of the same runs and needs no simulation.

The device family (``make_device``): one logic die, 1,000 TFLOP/s BF16 (INV-02's rule from INV-05's 7 nm whole-chip anchor), the
same for every placement, plus: on-chip SRAM of 0.25, 0.5 or 1 GiB (bandwidth 40 TB/s per GiB, INV-02's CACTI-based rule;
INV-05 ``sram_large_read_bit`` 0.273 pJ/bit), and no DRAM, one HBM3e stack (24 GB, 1.2 TB/s, INV-05 ``hbm3_hbm3e_bit`` 4.2
pJ/bit), four stacks, or an LPDDR5X pool (64 GB, 0.6 TB/s, INV-05 ``lpddr5_bit`` 5 pJ/bit). Everything marked ASSUMPTION below is
an input with a range, not a source figure.

Weight placements: ``sram-only`` (all weights in SRAM, spread over N chips, KV in SRAM beside them), ``sram+hbm-kv`` and
``sram+lpddr-kv`` (weights in SRAM over N chips, KV in the attached DRAM), ``sram-cache+hbm`` and ``sram-cache+lpddr`` (weights
fill the SRAM first and spill to DRAM: the simulator's static two-level placement, fewer chips), ``hbm-1`` and ``hbm-4`` (no
SRAM). KV placements: ``native`` (wherever the device puts it, pinned over tool waits), ``park-host`` (adaptive policy, parked in
host DRAM over PCIe Gen5 x16, 64 GB/s per chip) and ``park-lpddr`` (adaptive, a local LPDDR5X pool at 0.6 TB/s per chip).

Chips per model, the capacity rule (``choose_chips``): the smallest tensor x pipeline split (tp up to 8, pp a divisor of the layer
count) in which every pipeline stage's weights fit in a share of its chips' weight memory: 65% where the SRAM also holds the KV, 90%
where the KV is elsewhere, 65% of SRAM + DRAM where weights spill. The simulator puts the embedding table in the first stage and the
LM head in the last, so the first and last stages are the heaviest.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
import agentic  # noqa: E402
from agentic import (PARETO_N, N_SESSIONS, SAMPLE_DT, SEED, REF_RATE, _spans, clean, job_id, load_cache, mean_wait,  # noqa: E402
                     steady_window, wait_for_room)
from disagg_sim.agent_metrics import summarise_tasks, task_table  # noqa: E402
from disagg_sim.hardware import (B200, H100_SXM, LINKS, LLAMA3_70B, LLAMA3_8B, MIXTRAL_8X7B, TB, Accelerator, Link,  # noqa: E402
                                 Parallel, QUANT_FORMATS)
from disagg_sim.metrics import summarise  # noqa: E402
from disagg_sim.sim import SimConfig, simulate  # noqa: E402
from disagg_sim.workload import AGENT_WORKLOADS  # noqa: E402
from disagg_sim.hardware import MODELS as HW_MODELS  # noqa: E402

OUT = HERE / "memory_hierarchy.json"
CACHE = HERE / "memory_hierarchy_cache.jsonl"
LOG = HERE / "memory_hierarchy.log"
INV05 = Path.home() / "Claude_sandbox/Decoder_Architecture_Explorer/results/investigation/inv05_node_energy.json"
GiB = 2 ** 30

# ───────────────────────────────────────────────────────── inputs (source or ASSUMPTION) ──
# INV-05 values at 7 nm by source key (results/investigation/inv05_node_energy.json of the Inference Architecture Lab);
# ``check_inv05`` compares them with the file when it is present. Illustrative: INV-05 gives ranges, kept in INV05_RANGE.
INV05_PJ_PER_BIT = {"sram_large_read_bit": 0.273, "hbm3_hbm3e_bit": 4.2, "lpddr5_bit": 5.0}
INV05_RANGE = {"sram_large_read_bit": (0.146, 0.495), "hbm3_hbm3e_bit": (3.0, 5.74), "lpddr5_bit": (5.0, 6.6)}
PJ_FLOP = 0.28                    # INV-02's rule: 0.559 pJ/MAC (INV-05 chip anchor rapid_hfp8_7nm) / 2, rounded
PEAK_FLOPS = 1000 * TB            # INV-02's rule: 300 W of dynamic power over PJ_FLOP, rounded down
SRAM_BW_PER_GIB = 40 * TB         # INV-02: CACTI 7.0 22 nm 1 MiB macro, 512-bit port, 1,024 macros per GiB
HBM_STACK = dict(gb=24, bw=1.2 * TB, pj_byte=INV05_PJ_PER_BIT["hbm3_hbm3e_bit"] * 8, idle_w=8.0, rc=3.0)   # idle_w, rc: ASSUMPTION
LPDDR_POOL = dict(gb=64, bw=0.6 * TB, pj_byte=INV05_PJ_PER_BIT["lpddr5_bit"] * 8, idle_w=4.0, rc=2.0)       # 512-bit @ 9.6 GT/s; idle_w, rc: ASSUMPTION
LOGIC_IDLE_W = 20.0               # ASSUMPTION: logic, clocks and I/O static power, 10 to 40 W
SRAM_STATIC_W_PER_GIB = 25.0      # ASSUMPTION: CACTI 22 nm spans 0.26 W/GiB (low-standby cells) to 303 W/GiB (high-performance), INV-02; range here 6 to 100
COMPUTE_W = 300.0                 # dynamic compute budget (INV-02)
# Area and cost proxy. SRAM: 6T cell 0.027 um2 at 7 nm (INV-02's rule), 0.021 um2 at 5 nm (ASSUMPTION: a published N5 high-density
# figure, not in INV-05's table), 50% array efficiency (INV-02's rule). Logic allowance ASSUMPTION: 350 mm2 at 7 nm (range 250 to 450).
CELL_UM2 = {7: 0.027, 5: 0.021}
ARRAY_EFF = 0.5
LOGIC_MM2 = {7: 350.0, 5: 350.0 * 0.7}      # ASSUMPTION: 5 nm logic 0.7x the area for the same compute
NODE_COST = {7: 1.0, 5: 1.4, "4n": 1.5}     # ASSUMPTION: relative cost per mm2 of processed die (wafer cost and yield together)
RC_PER_100MM2 = 1.0                         # relative-cost unit: 100 mm2 of 7 nm die
RC_PACKAGE = 1.0                            # ASSUMPTION: package and board per chip
H100_RC = 814 / 100 * NODE_COST["4n"] + 80 / 24 * HBM_STACK["rc"] + RC_PACKAGE     # H100: 814 mm2, 80 GB HBM3
USD_PER_RC_HOUR = 3.00 / H100_RC            # the rule: a device-hour costs k x relative cost, k set so an H100 is $3.00 (agentic.py's price)
USD_PER_HOUR_FIXED = {"h100": 3.00, "b200": 5.00}   # baselines keep the earlier sweeps' prices
USD_PER_KWH = 0.08                          # ASSUMPTION, range 0.05 to 0.15
PUE = 1.3                                   # ASSUMPTION, range 1.1 to 1.5
U_MAX = 0.70                                # ASSUMPTION: a device is loaded to 70% busy time at the highest load that still meets the target (range 0.5 to 0.9)
KV_MAX = 0.90                               # KV pool occupancy the capacity estimate allows (the simulator's own watermark region)
SCALE_CAP = 30.0                            # the capacity estimate extrapolates the probe's concurrency by at most this factor
SLO_TARGET = 0.90                           # ASSUMPTION: the latency target is met when 90% of model calls meet the preset's TTFT and TPOT SLOs
WEIGHT_SHARE_KV_IN_SRAM = 0.65              # ASSUMPTION: the rest of the SRAM is left for KV
WEIGHT_SHARE_OTHER = 0.90
WEIGHT_SHARE_SPILL = 0.65
MAX_CHIPS = 640                             # the largest instance this screen builds (80 layers x 8)
EXPERT_IMBALANCE = 1.2                      # ASSUMPTION for the mixture-of-experts model: busiest chip's expert load over the mean (range 1.0 to 1.6)
STACK = "prefix+adaptive+chunked+kv-fp8"    # agentic.LEVERS key of the primary software stack
STACK_SPEC = "all"                          # the same plus speculative decoding (baselines only)
MODELS = {"llama3-8b": LLAMA3_8B, "llama3-70b": LLAMA3_70B, "mixtral-8x7b": MIXTRAL_8X7B}
PARAMS_B = {"llama3-8b": 8.03, "llama3-70b": 70.6, "mixtral-8x7b": 46.7}
PRESETS = ["agent", "agent-measured"]
SRAM_SIZES = [0.25, 0.5, 1.0]
PLACEMENTS = ["sram-only", "sram+hbm-kv", "sram+lpddr-kv", "sram-cache+hbm", "sram-cache+lpddr", "hbm-1", "hbm-4"]
BASELINES = ["h100", "b200"]
RATES = [0.1, 0.3, 1.0, 3.0, 10.0]
HOST_LINK = LINKS["pcie5"]
PARK_LPDDR_BW = LPDDR_POOL["bw"]


def check_inv05(path: Path = INV05) -> bool:
    """Compare the constants above with INV-05's file (when present): the source keys at 7 nm."""
    if not path.exists():
        return False
    d = json.loads(path.read_text())
    for row in d["rows"]:
        if row["id"] in INV05_PJ_PER_BIT:
            c = row["cells"]["7"]
            assert abs(c["value"] - INV05_PJ_PER_BIT[row["id"]]) < 1e-9, row["id"]
            assert (c["low"], c["high"]) == INV05_RANGE[row["id"]], row["id"]
    return True


# INV-26: capacity-first chips without HBM. Opt-in placements (absent from every earlier job, so every earlier number is unchanged).
# Unit figures are the author's Hardware System Design Explorer catalogue (DRAMS in index.html, read 5 Dec 2026): LPDDR5X-9600, x16
# channel, 4 GB, 19.2 GB/s, 1.4 mm2 of PHY, 0.06 W background; DDR5-6400, 64-bit channel, 64 GB (a DIMM), 51.2 GB/s, 5.0 mm2, 2.0 W.
# Energy per bit: INV-05's LPDDR5 5 pJ/bit (the catalogue's 4 is inside its range 5.0 to 6.6 only at the low end: not used) and the
# catalogue's 12 pJ/bit for DDR5 (system energy: core, I/O, PHY; INV-05 has no DDR5 row). Cost per GB is an ASSUMPTION in relative
# units, 0.125 per GB for HBM3e (3.0 per 24 GB stack, as above), 0.031 for LPDDR5X (2.0 per 64 GB, INV-08's pool), 0.025 for DDR5;
# ``dram_scale`` 0.5 to 2 covers it. A "channel" of the LPDDR variants is x128 (eight x16 units, 32 GB, 153.6 GB/s).
LP_UNIT = dict(gb=4, bw=19.2e9, pj_bit=INV05_PJ_PER_BIT["lpddr5_bit"], bg_w=0.06, phy_mm2=1.4, rc_gb=2.0 / 64)
DDR5_UNIT = dict(gb=64, bw=51.2e9, pj_bit=12.0, bg_w=2.0, phy_mm2=5.0, rc_gb=0.025)
HBM_PHY_ALLOWANCE_MM2 = 4 * 13.0           # the 350 mm2 logic allowance already holds four HBM3e PHYs (catalogue 13 mm2 each): ASSUMPTION
# INV-51: a GDDR6 many-chip chip from public figures (vendor spec page, read 7 Dec 2026: 32 chips, 1 TB GDDR6 at 16 TB/s, 6.2 GB SRAM, 23 PFLOP/s block FP8, 10 x 400 GbE per chip):
# per chip 32 GB at 512 GB/s (eight 4 GB devices at 64 GB/s) and 190 MB of SRAM in front (sram_gib 0.177). Energy per bit (7 pJ), background power (0.3 W a device), PHY area
# (2.5 mm2 a device) and cost per GB (0.031, as LPDDR5X) are ASSUMPTIONS: no GDDR6 row exists in INV-05 or INV-33.
GDDR6_UNIT = dict(gb=4, bw=64e9, pj_bit=7.0, bg_w=0.3, phy_mm2=2.5, rc_gb=2.0 / 64)
NOHBM = {"lp2": (LP_UNIT, 16), "lp4": (LP_UNIT, 32), "lp8": (LP_UNIT, 64), "ddr5-8": (DDR5_UNIT, 8), "lp4-sram": (LP_UNIT, 32), "gddr6": (GDDR6_UNIT, 8)}
SRAM_FRONT = ("lp4-sram", "gddr6")


# INV-48 (RQ-31): the hybrid design point, opt-in placements (absent from every earlier job, so every earlier number is unchanged). Weights in SRAM
# over N chips, KV only in the attached DRAM tier (the device is INV-08's ``sram+hbm-kv`` / ``sram+lpddr-kv`` chip, ``sram_holds_kv`` False), but the
# chip count follows ``choose_chips_hybrid``: sized by SRAM capacity with the embedding table in the DRAM tier (a row gather per token, no stream),
# instead of INV-08's rule that counts the embedding table and the LM head in the heaviest stage. KV tier per chip: one, two or four HBM3e stacks
# (24 GB and 1.2 TB/s each, 3.0 relative cost, 8 W idle each) or the LPDDR5X pool of INV-08.
HYB = {"hyb-hbm1": ("hbm", 1), "hyb-hbm2": ("hbm", 2), "hyb-hbm4": ("hbm", 4), "hyb-lpddr": ("lpddr", 1)}


def hyb_dram(placement: str) -> dict:
    kind, n = HYB[placement]
    if kind == "lpddr":
        return LPDDR_POOL
    return dict(HBM_STACK, gb=HBM_STACK["gb"] * n, bw=HBM_STACK["bw"] * n, idle_w=HBM_STACK["idle_w"] * n, rc=HBM_STACK["rc"] * n)


def nohbm_dram(placement: str) -> dict:
    u, n = NOHBM[placement]
    return dict(gb=u["gb"] * n, bw=u["bw"] * n, pj_byte=u["pj_bit"] * 8, idle_w=u["bg_w"] * n, rc=u["rc_gb"] * u["gb"] * n,
                phy_mm2=u["phy_mm2"] * n, units=n)


def no_sram(placement: str) -> bool:
    return placement.startswith("hbm") or (placement in NOHBM and placement not in SRAM_FRONT)


# ───────────────────────────────────────────────────────── the device family and its cost ──
def dram_of(placement: str) -> dict | None:
    if placement in NOHBM:
        return nohbm_dram(placement)
    if placement in HYB:
        return hyb_dram(placement)
    if placement in ("sram+hbm-kv", "sram-cache+hbm", "hbm-1"):
        return HBM_STACK
    if placement == "hbm-4":
        return dict(HBM_STACK, gb=96, bw=4.8 * TB, idle_w=32.0, rc=12.0)
    if placement in ("sram+lpddr-kv", "sram-cache+lpddr"):
        return LPDDR_POOL
    return None


def make_device(placement: str, sram_gib: float, sram_w_gib: float = SRAM_STATIC_W_PER_GIB) -> Accelerator:
    """One chip of the generic family. ``sram_gib`` is ignored for the placements without SRAM."""
    s = 0.0 if no_sram(placement) else sram_gib * GiB
    d = dram_of(placement)
    dram_b, dram_bw, dram_pj, dram_idle = (d["gb"] * 1e9, d["bw"], d["pj_byte"], d["idle_w"]) if d else (0.0, 1e9, 0.0, 0.0)
    sram_bw = SRAM_BW_PER_GIB * (s / GiB)
    sram_pj = INV05_PJ_PER_BIT["sram_large_read_bit"] * 8
    idle = LOGIC_IDLE_W + sram_w_gib * s / GiB + dram_idle
    tdp = idle + COMPUTE_W + 0.8 * (sram_bw * sram_pj + (dram_bw if d else 0.0) * dram_pj) * 1e-12      # the rule: compute budget + memory at full bandwidth
    return Accelerator(f"gen-{placement}-{sram_gib:g}GiB", peak_flops=PEAK_FLOPS, mem_bw=dram_bw, mem_capacity=s + dram_b,
                       tdp_w=tdp, idle_w=idle, pj_per_flop=PJ_FLOP, pj_per_byte=dram_pj,
                       native_formats=(("fp8", 2.0), ("int8", 2.0)), scale_up="nvlink5", sram_bytes=s, sram_bw=sram_bw,
                       sram_pj_per_byte=sram_pj, sram_holds_kv=not (placement.endswith("-kv") or placement in HYB) or d is None)


def extra_phy_mm2(placement: str) -> float:
    """INV-26: DRAM PHY area beyond the four-HBM3e PHYs inside the logic allowance (0 for every earlier placement)."""
    return max(0.0, nohbm_dram(placement)["phy_mm2"] - HBM_PHY_ALLOWANCE_MM2) if placement in NOHBM else 0.0


def area_mm2(placement: str, sram_gib: float, node: int = 7, logic_scale: float = 1.0) -> float:
    s_mb = 0.0 if no_sram(placement) else sram_gib * 1024
    mm2_per_mb = 8 * 1024 * 1024 * CELL_UM2[node] / ARRAY_EFF * 1e-6          # um2 -> mm2
    return LOGIC_MM2[node] * logic_scale + s_mb * mm2_per_mb + extra_phy_mm2(placement)


def relative_cost(placement: str, sram_gib: float, node: int = 7, sram_cost_scale: float = 1.0, logic_scale: float = 1.0,
                  dram_scale: float = 1.0) -> float:
    """Relative cost per chip (ASSUMPTION): die area x node cost, plus DRAM, plus package. ``sram_cost_scale`` scales the SRAM
    part of the die only (the sensitivity of the winner to the cost of SRAM); ``logic_scale`` scales the logic allowance and ``dram_scale``
    the DRAM cost."""
    s_mb = 0.0 if no_sram(placement) else sram_gib * 1024
    mm2_per_mb = 8 * 1024 * 1024 * CELL_UM2[node] / ARRAY_EFF * 1e-6
    die = (LOGIC_MM2[node] * logic_scale + s_mb * mm2_per_mb * sram_cost_scale + extra_phy_mm2(placement)) * NODE_COST[node] / 100 * RC_PER_100MM2
    d = dram_of(placement)
    return die + (d["rc"] * dram_scale if d else 0.0) + RC_PACKAGE


def usd_per_hour(system: str, sram_gib: float = 0.0, node: int = 7, sram_cost_scale: float = 1.0, logic_scale: float = 1.0,
                 dram_scale: float = 1.0, flat_price: float | None = None) -> float:
    if system in USD_PER_HOUR_FIXED:
        return USD_PER_HOUR_FIXED[system]
    if flat_price is not None:              # the sensitivity "every generic chip costs the same per hour as an H100"
        return flat_price
    return USD_PER_RC_HOUR * relative_cost(system, sram_gib, node, sram_cost_scale, logic_scale, dram_scale)


# ───────────────────────────────────────────────────────── chips per model: the capacity rule ──
def stage_weight_bytes(model, pp: int, s: int) -> float:
    layers = model.n_layers // pp
    per_layer = (model.moe_fixed_params_per_layer + model.n_experts * model.expert_params) if model.is_moe else model.params_per_layer
    params = layers * per_layer + (model.vocab * model.d_model if s == 0 else 0) + (model.vocab * model.d_model if s == pp - 1 else 0)
    return params * model.weight_bytes


def choose_chips(model, placement: str, sram_gib: float) -> tuple[int, int] | None:
    """(tp, pp) of the smallest split whose heaviest stage fits its chips' weight budget; None when over ``MAX_CHIPS``."""
    dev = make_device(placement, sram_gib)
    if placement == "sram-only":
        budget = dev.sram_bytes * 0.9 * WEIGHT_SHARE_KV_IN_SRAM
    elif placement.endswith("-kv"):
        budget = dev.sram_bytes * 0.9 * WEIGHT_SHARE_OTHER
    else:
        budget = dev.mem_capacity * 0.9 * WEIGHT_SHARE_SPILL
    best = None
    for pp in [p for p in range(1, model.n_layers + 1) if model.n_layers % p == 0]:
        for tp in range(1, 9):
            if tp * pp > MAX_CHIPS or (best and tp * pp >= best[0]):
                continue
            if max(stage_weight_bytes(model, pp, s) for s in {0, pp - 1, min(1, pp - 1)}) / tp <= budget:
                best = (tp * pp, tp, pp)
    return None if best is None else (best[1], best[2])


def stage_weight_bytes_hybrid(model, pp: int, s: int) -> float:
    """INV-48: one stage's SRAM-resident weights: its layers, plus the LM head in the last stage; the embedding table is in the DRAM tier."""
    layers = model.n_layers // pp
    per_layer = (model.moe_fixed_params_per_layer + model.n_experts * model.expert_params) if model.is_moe else model.params_per_layer
    return (layers * per_layer + (model.vocab * model.d_model if s == pp - 1 else 0)) * model.weight_bytes


def choose_chips_hybrid(model, placement: str, sram_gib: float) -> tuple[int, int] | None:
    """INV-48: (tp, pp) of the smallest split in which the heaviest *layer* stage fits 90% of 90% of its chips' SRAM and the whole
    SRAM-resident weight set (layers and LM head) fits the same share of all the chips' SRAM. The simulator times every stage alike
    (uniform stages), so the LM head is taken as spread over the chips' spare SRAM; its gather across them is the simulator's own
    tensor-parallel cost."""
    dev = make_device(placement, sram_gib)
    budget = dev.sram_bytes * 0.9 * WEIGHT_SHARE_OTHER
    total = sum(stage_weight_bytes_hybrid(model, 1, 0) for _ in (0,))
    best = None
    for pp in [p for p in range(1, model.n_layers + 1) if model.n_layers % p == 0]:
        for tp in range(1, 9):
            if tp * pp > MAX_CHIPS or (best and tp * pp >= best[0]):
                continue
            if max(stage_weight_bytes_hybrid(model, pp, s) - (model.vocab * model.d_model * model.weight_bytes if s == pp - 1 else 0.0)
                   for s in {0, pp - 1, min(1, pp - 1)}) / tp <= budget and total <= budget * tp * pp:
                best = (tp * pp, tp, pp)
    return None if best is None else (best[1], best[2])


def configs() -> list[dict]:
    """Every device configuration of the screen, per model: a dict of placement, SRAM size, KV placement."""
    out = []
    for p in PLACEMENTS:
        sizes = [0.0] if p.startswith("hbm") else SRAM_SIZES
        for sz in sizes:
            kvs = {"sram-only": ["native", "park-host", "park-lpddr"],
                   "sram+hbm-kv": ["native", "park-host"], "sram+lpddr-kv": ["native", "park-host"]}.get(p, ["native", "park-host", "park-lpddr"])
            for kv in kvs:
                out.append(dict(placement=p, sram_gib=sz, kv=kv))
    return out


# ───────────────────────────────────────────────────────── one run ──
def build_cfg(job: dict) -> tuple[SimConfig, dict]:
    model = MODELS[job["model"]] if job["model"] in MODELS else HW_MODELS[job["model"]]    # INV-16: shapes outside the INV-08 screen
    if job.get("weights_fp8"):
        model = replace(model, weight_bytes=1.0)
    if job.get("weights_fp4"):                          # INV-54 (opt-in, absent from every earlier job): block-scaled 4-bit weights, 4.25 bits a weight (QUANT_FORMATS["fp4"])
        model = replace(model, weight_bytes=QUANT_FORMATS["fp4"])
    if job.get("weight_read_scale"):                    # INV-54 (opt-in): weight traffic per step times this factor (the derated gain of a narrower format); residency unchanged
        model = replace(model, weight_read_scale=job["weight_read_scale"])
    if job.get("kv_scale"):                             # INV-16: absent from every earlier job
        model = replace(model, kv_scale=job["kv_scale"])
    if job.get("attn_flops_scale"):                     # INV-55: absent from every earlier job
        model = replace(model, attn_flops_scale=job["attn_flops_scale"], attn_prefill_scale=job.get("attn_prefill_scale", job["attn_flops_scale"]))
    placement, preset = job["placement"], job["preset"]
    w = AGENT_WORKLOADS[preset]
    if placement in BASELINES:
        dev = {"h100": H100_SXM, "b200": B200}[placement]
        tp_pp = None
        for tp in (1, 2, 4, 8):                         # the same capacity rule: weights at most 65% of the usable HBM
            if stage_weight_bytes(model, 1, 0) / tp <= dev.mem_capacity * 0.9 * 0.65:
                tp_pp = (tp, 1)
                break
        if tp_pp is None:
            raise ValueError("no tp up to 8 holds the weights")
        if job.get("tp_force"):                         # INV-26 (opt-in, absent from every earlier job): the chips of the BF16 rule when the weights shrink
            tp_pp = (max(tp_pp[0], job["tp_force"]), 1)
        sram = 0.0
    else:
        dev = make_device(placement, job["sram_gib"], job.get("sram_w", SRAM_STATIC_W_PER_GIB))
        tp_pp = choose_chips_hybrid(model, placement, job["sram_gib"]) if placement in HYB else choose_chips(model, placement, job["sram_gib"])
        sram = job["sram_gib"]
        if tp_pp is None:
            raise ValueError(f"over {MAX_CHIPS} chips per instance")
        if job.get("tp_force") and tp_pp[1] == 1:       # INV-26 (opt-in, absent from every earlier job): more chips than the capacity rule, for bandwidth
            tp_pp = (max(tp_pp[0], job["tp_force"]), 1)
            if job.get("pp_force"):                     # INV-51 (opt-in, absent from every earlier job): a pipeline of pp_force stages of tp_force chips
                tp_pp = (tp_pp[0], job["pp_force"])
    tp, pp = tp_pp
    ep = tp if (model.is_moe and tp > 1) else 1
    par = Parallel(tp=tp, pp=pp, ep=ep, expert_imbalance=job.get("imbalance", EXPERT_IMBALANCE) if model.is_moe else 1.0,
                   link=job.get("link"), pp_microbatches=job.get("pp_mb", 1),     # INV-10: absent from every INV-08 job
                   **({"pipeline": job["pipeline"], "pipeline_mb_rows": job.get("mb_rows", 0),
                       "pipeline_launch_s": job.get("launch_s", 0.0)} if "pipeline" in job else {}))   # INV-18: absent from every earlier job
    n_chips = tp * pp
    over = dict(agentic.LEVERS[job.get("stack", STACK)][2])
    kv = job["kv"]
    host = HOST_LINK
    if kv == "native":
        over.pop("tool_wait_kv", None)
        over["tool_wait_kv"] = "keep"
    elif kv == "park-lpddr":
        host = Link("LPDDR5X pool (per chip)", bandwidth=PARK_LPDDR_BW, latency=1e-6, pj_per_bit=INV05_PJ_PER_BIT["lpddr5_bit"])
    if kv != "native":
        host = replace(host, bandwidth=host.bandwidth * n_chips)       # ASSUMPTION: the KV is sharded over the chips, one link each
        if job.get("host_bw_scale"):                                    # INV-56 (opt-in, absent from every earlier job): the host link's bandwidth times this factor
            host = replace(host, bandwidth=host.bandwidth * job["host_bw_scale"])
    cfg = SimConfig(model=model, device=dev, devices_per_instance=n_chips, mode="colocated", n_colocated=2, kv_policy="paged",
                    max_num_batched_tokens=8192, ttft_slo=w.ttft_slo, tpot_slo=w.tpot_slo, sample_dt=SAMPLE_DT,
                    tool_wait_estimate=mean_wait(preset) * job.get("wait_scale", 1.0), host_link=host, parallel=par)
    cfg = replace(cfg, **over)
    if job.get("weight_fmt") == "fp4":                  # INV-54 (opt-in): FP4 matmul units on the generic chip, `fp4_x` times the BF16 rate (default 4.0, twice FP8 as on the B200 listing)
        cfg = replace(cfg, device=replace(cfg.device, native_formats=cfg.device.native_formats + (("fp4", job.get("fp4_x", 4.0)),)))
    if job.get("weight_fmt"):                           # INV-26 (opt-in, absent from every earlier job): weights and compute in this format (W8A8 for "fp8")
        cfg = replace(cfg, weight_format=job["weight_fmt"], compute_format=job["weight_fmt"])
    if "spec_k" in job:                                 # INV-53 (opt-in, absent from every earlier job): speculative decoding on the job's own parallel layout (pipeline allowed)
        from disagg_sim.speculative import Speculative
        cfg = replace(cfg, speculative=Speculative(job.get("spec_draft", "mtp"), job["spec_k"], job.get("spec_alpha", 0.7), job.get("seed", SEED),
                                                   drafter=job.get("spec_drafter", "head"), ngram_share=job.get("spec_share", 0.0), on_parallel=True))
    if "max_batch" in job:                              # INV-18: the running-row limit of an instance (default 256)
        cfg = replace(cfg, max_decode_batch=job["max_batch"])
    return cfg, dict(tp=tp, pp=pp, ep=ep, chips_per_instance=n_chips, sram_gib=sram, node=job.get("node", 7))


def _pct(xs: list, q: float):
    """INV-48 (opt-in via the job key ``ttft``): the q-quantile of a list (nearest rank), None when empty."""
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def measure(job: dict) -> dict:
    t0 = time.perf_counter()
    key = {k: job[k] for k in ("model", "placement", "sram_gib", "kv", "preset", "rate")}
    try:
        cfg, info = build_cfg(job)
    except ValueError as e:
        return {**key, "job": job, "error": str(e)}
    preset = job["preset"]
    w = replace(AGENT_WORKLOADS[preset], wait_scale=job.get("wait_scale", 1.0))
    n = job.get("n", N_SESSIONS[preset])
    reqs = w.generate(job["rate"], n, seed=job.get("seed", SEED))   # INV-16: `seed` absent from every earlier job
    try:
        res = simulate(cfg, reqs)
    except ValueError as e:
        return {**key, "job": job, **info, "error": str(e)}
    m = summarise(res)
    rows = task_table(res, seed=job.get("seed", SEED))
    tasks = summarise_tasks(res, seed=job.get("seed", SEED))
    devices = sum(i.cost.n_devices for i in res.instances)
    lo, hi = steady_window(list(_spans(res)))
    window = "steady"
    if hi - lo < 20.0:
        lo, hi, window = 0.0, res.horizon, "whole run"
    toks = sum(r.output_len for r in reqs if r.finish is not None and lo <= r.finish <= hi)
    tp_ = sorted(1.0 / r.tpot for r in reqs if r.finish is not None and r.tpot)
    inprog = sum(max(0.0, min(x["_end"], hi) - max(x["_start"], lo)) for x in _spans(res)) / (hi - lo)
    ok = [x for x in rows if not x["failed"]]
    tool_frac = sum(x["tool_s"] for x in rows) / sum(x["latency_no_retry_s"] for x in rows) if rows else math.nan
    sched = m.get("scheduler", {})
    kv = [v for row in res.samples for k, v in row.items() if k.endswith(".kv")]
    return {**key, "job": job, **info, "devices": devices, "latency_mean": tasks["latency_s"]["mean"],
            "busy_frac": sum(i.busy for i in res.instances) / len(res.instances) / res.horizon,
            "kv_mean_frac": sum(kv) / len(kv) if kv else 0.0, "kv_peak_frac": max(kv) if kv else 0.0,
            "idle_w_total": devices * cfg.device.idle_w, "window": window, "sessions": n, "horizon_s": res.horizon,
            "rejected": len(res.rejected), "n_tasks": tasks["tasks"], "n_ok": len(ok), "success_rate": tasks["success_rate"],
            "dev_s_all": sum(x["device_s"] for x in rows), "dyn_j_ok": sum(x["dynamic_j"] for x in ok),
            "static_j_ok": sum(x["static_j"] for x in ok),
            "latency_p50": tasks["latency_s"]["p50"], "latency_p95": tasks["latency_s"]["p95"],
            "energy_p50": tasks["energy_j"]["p50"], "j_per_success": tasks["j_per_successful_task"],
            "tok_s_user_p50": tp_[len(tp_) // 2] if tp_ else None, "tok_s_device": toks / (hi - lo) / devices,
            **({"ttft_p50": _pct([r.ttft for r in reqs if r.finish is not None and r.ttft is not None], 0.5),
                "ttft_p95": _pct([r.ttft for r in reqs if r.finish is not None and r.ttft is not None], 0.95)} if job.get("ttft") else {}),
            **({"spec_tokens_per_verify": m["scheduler"]["speculative"]["tokens_per_verify"], "spec_draft_time_frac": m["scheduler"]["speculative"]["draft_time_frac"]}
               if job.get("spec_k") and "speculative" in m.get("scheduler", {}) else {}),
            "slo_attainment": m["throughput"]["slo_attainment"], "concurrent_sessions": inprog, "tool_wait_frac": tool_frac,
            "avg_power_w": m["energy"]["avg_power_W"],
            **({"stage_busy_frac": sum(i.stage_busy for i in res.instances) / (sum(i.busy for i in res.instances) * info["pp"])}
               if job.get("pp_mb", 1) > 1 and info["pp"] > 1 else {}),
            "scheduler": {k: sched[k] for k in ("preemptions", "recompute_tokens", "prefix_cache", "tool_wait_kv", "swap")
                          if k in sched}, "seconds": time.perf_counter() - t0}


def worker(job: dict) -> tuple[str, dict]:
    return job_id(job), measure(job)


# ───────────────────────────────────────────────────────── scoring ──
def price_of(rec: dict, node: int | None = None, sram_cost_scale: float = 1.0, **kw) -> float:
    j = rec["job"]
    return usd_per_hour(j["placement"], j.get("sram_gib", 0.0), node or j.get("node", 7), sram_cost_scale, **kw)


def score(rec: dict, *, sram_cost_scale: float = 1.0, node: int | None = None, static_scale: float = 1.0,
          overlap: float = 1.0, usd_kwh: float = USD_PER_KWH, u_max: float = U_MAX, logic_scale: float = 1.0,
          dram_scale: float = 1.0, flat_price: float | None = None, extrapolate: bool = True) -> dict:
    """Cost and energy of one run, re-priced (every re-scoring is exact given the run, except the capacity extrapolation).

    ``usd_busy``: the simulator's definition, device-seconds the task's steps used, at ``price``; idle capacity not charged.
    Capacity estimate (a utilisation-law extrapolation of ONE probe run, not a simulated load): the probe held ``concurrent_sessions``
    sessions at ``busy_frac`` busy time and ``kv_peak_frac`` KV occupancy; the sessions the instances could hold at the latency target
    are the probe's times the smaller of ``u_max / busy_frac`` and ``KV_MAX / kv_peak_frac`` (at most ``SCALE_CAP``), provided the probe
    itself met the target. Little's law then gives tasks per second (sessions over the mean task latency), so the capital cost per
    successful task is the cluster's cost per second over that rate, and the static energy per task its idle power over that rate.
    ``extrapolate=False`` (INV-19, opt-in; the default is the behaviour above, bit-identical) takes the probe's own concurrency as the
    capacity (scale 1, no utilisation-law extrapolation): for a probe that is a measured point at the latency target.
    ``static_scale`` scales static power; ``overlap`` is the pipeline-overlap factor (1 = as simulated; ``pp`` = an ideal pipeline that
    overlaps successive steps, a bound, ASSUMPTION): it divides busy time per device.
    """
    price = price_of(rec, node, sram_cost_scale, logic_scale=logic_scale, dram_scale=dram_scale, flat_price=flat_price)
    ok = rec["n_ok"]
    dev_h = rec["devices"] * price / 3600
    usd_busy = rec["dev_s_all"] / overlap * price / 3600 / ok if ok else math.nan
    meets = rec["slo_attainment"] is not None and rec["slo_attainment"] >= SLO_TARGET and rec["success_rate"] > 0
    if "busy_frac" not in rec:                    # a stage-1/2 run recorded before the capacity fields existed: busy cost only
        return {"usd_busy": usd_busy, "price_per_hour": price, "meets_slo": meets}
    conc = rec["concurrent_sessions"]
    u, kv = rec["busy_frac"] / overlap, rec["kv_peak_frac"]
    scale = min(SCALE_CAP, u_max / u if u > 0 else SCALE_CAP, KV_MAX / kv if kv > 0 else SCALE_CAP)
    scale = max(scale, 0.0)
    if not extrapolate:
        scale = 1.0
    s_cap = conc * scale
    out = {"usd_busy": usd_busy, "price_per_hour": price, "meets_slo": meets, "scale": scale, "limit": (
        "KV" if kv > 0 and KV_MAX / kv < min(SCALE_CAP, u_max / u if u > 0 else SCALE_CAP) else "busy" if u > 0 and u_max / u < SCALE_CAP else "cap"),
        "sessions_at_probe": conc}
    if not extrapolate:
        out["limit"] = "measured"
    if meets and s_cap > 0:
        lat = rec["latency_mean"]
        tasks_per_s = s_cap / lat * rec["success_rate"]
        j_dyn = rec["dyn_j_ok"] / ok
        j_static = rec["idle_w_total"] * static_scale * lat / s_cap / rec["success_rate"]
        out.update(usd_capital=dev_h / tasks_per_s, energy_j=j_dyn + j_static, sessions_per_chip=s_cap / rec["devices"],
                   tok_s_device=rec["tok_s_device"] * scale)
        out["usd_energy"] = out["energy_j"] * PUE * usd_kwh / 3.6e6
        out["usd_total"] = out["usd_capital"] + out["usd_energy"]
    else:
        out.update(usd_capital=math.nan, energy_j=math.nan, sessions_per_chip=0.0, tok_s_device=rec["tok_s_device"], usd_energy=math.nan,
                   usd_total=math.nan)
    return out


# ───────────────────────────────────────────────────────── jobs ──
def cfg_key(c: dict) -> tuple:
    return (c["placement"], c["sram_gib"], c["kv"])


def stage1_jobs(quick: bool) -> list[dict]:
    jobs = []
    models = ["llama3-8b"] if quick else list(MODELS)
    presets = ["agent"] if quick else PRESETS
    for model in models:
        for preset in presets:
            n = 6 if quick else N_SESSIONS[preset]
            cs = configs()
            if quick:
                cs = [c for c in cs if c["sram_gib"] in (0.0, 0.5)][:6]
            for c in cs:
                jobs.append(dict(model=model, preset=preset, rate=REF_RATE, n=n, stage=1, **c))
            for b in BASELINES:
                for kv in ("native", "park-host"):
                    jobs.append(dict(model=model, preset=preset, rate=REF_RATE, n=n, stage=1, placement=b, sram_gib=0.0, kv=kv))
                jobs.append(dict(model=model, preset=preset, rate=REF_RATE, n=n, stage=1, placement=b, sram_gib=0.0, kv="park-host",
                                 stack=STACK_SPEC))
    return jobs


def shortlist(results: dict, jobs1: list[dict], top: int = 1) -> dict:
    """(model, preset) -> list of configuration keys (placement, sram_gib, kv, stack) to take to stage 2: the lowest busy cost per
    successful task of each weight placement among the configurations that meet the latency target at the reference load (all of them
    when none does), and every baseline configuration."""
    by = {}
    for j in jobs1:
        r = results.get(job_id(j))
        if r is None or "error" in r:
            continue
        by.setdefault((j["model"], j["preset"]), []).append((j, r))
    out = {}
    for cell, items in by.items():
        pick, ranked = {}, {}
        for j, r in items:
            if j["placement"] in BASELINES:
                pick[(j["placement"], j["kv"], j.get("stack", STACK))] = j
                continue
            s = score(r)
            k = (not (r["slo_attainment"] is not None and r["slo_attainment"] >= SLO_TARGET), s["usd_busy"])   # meets the latency target first
            if not math.isnan(s["usd_busy"]):
                ranked.setdefault(j["placement"], []).append((k, j))
        out[cell] = [v for v in pick.values() if isinstance(v, dict)]
        for plc, lst in ranked.items():
            out[cell] += [j for _, j in sorted(lst, key=lambda x: x[0])[:top]]
    return out


def stage2_jobs(results: dict, jobs1: list[dict], quick: bool) -> list[dict]:
    jobs = []
    for (model, preset), items in shortlist(results, jobs1).items():
        for j in items:
            for rate in ([0.3, 1.0] if quick else RATES):
                d = {k: v for k, v in j.items() if k not in ("rate", "n", "stage")}
                jobs.append(dict(d, rate=rate, n=8 if quick else PARETO_N[preset], stage=2))
    return jobs


PROBE_RATE = 3.0
LOW_PROBES = (16, 8, 4)      # stage 5: sessions per probe for the configurations that miss the latency target at the full probe


def probe_jobs(results: dict, jobs1: list[dict], stage: int = 4, wait_scales=(1.0,), quick: bool = False) -> list[dict]:
    """One probe run per shortlisted configuration (the best two of each placement, every baseline): 40 or 60 sessions arriving at 3
    per second, so that most are in progress together; the capacity estimate of ``score`` extrapolates from it. Stage 3 repeats the
    probes with every tool wait x0.25 and x4 (agent preset)."""
    jobs = []
    for (model, preset), items in shortlist(results, jobs1, top=2).items():
        if stage == 3 and preset != "agent":
            continue
        for j in items:
            r1 = results.get(job_id(j))
            variants = [None]
            if j["placement"] not in BASELINES and r1 is not None and r1.get("pp") == 1:
                variants.append(STACK_SPEC)        # speculative decoding is modelled without pipeline parallelism only
            for stk in variants:
                for ws in wait_scales:
                    d = {k: v for k, v in j.items() if k not in ("rate", "n", "stage")}
                    if stk:
                        d["stack"] = stk
                    extra = {"wait_scale": ws} if ws != 1.0 else {}
                    jobs.append(dict(d, rate=PROBE_RATE, n=8 if quick else PARETO_N[preset], stage=stage, **extra))
    return jobs


def low_probe_jobs(results: dict, jobs1: list[dict], probes: list[dict]) -> list[dict]:
    """Stage 5: the shortlisted configurations whose stage-4 probe missed the latency target are probed again with fewer sessions
    (16, 8 and 4), so that every configuration that can meet the target at some concurrency gets a measured one."""
    jobs = []
    for p in probes:
        r = results.get(job_id(p))
        if r is None or "error" in r:
            continue
        if r["slo_attainment"] is None or r["slo_attainment"] < SLO_TARGET:
            jobs += [dict(p, n=n, stage=5) for n in LOW_PROBES]
    return jobs


def run_jobs(jobs: list[dict], cache: dict, cache_path: Path, workers: int, wait: bool, log) -> None:
    todo = [j for j in jobs if job_id(j) not in cache]
    log(f"{len(jobs)} jobs, {len(jobs) - len(todo)} cached, {len(todo)} to run")
    recent, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex, cache_path.open("a") as f:
        pending = list(todo)
        while pending:
            if wait:
                wait_for_room(3600, log, recent)
            batch, pending = pending[:workers * 2], pending[workers * 2:]
            for jid, r in ex.map(worker, batch):
                cache[jid] = r
                f.write(json.dumps({"id": jid, "result": clean(r)}) + "\n")
                f.flush()
                recent.append((time.time(), r.get("seconds", 0.0)))
            log(f"{len(cache)} done ({time.time() - t0:.0f} s)")
    # no return: the cache holds everything


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=0, help="0: stages 1, 2 and 4; 3: the tool-wait sensitivity")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    cache_path = HERE / ("memory_hierarchy_quick_cache.jsonl" if args.quick else CACHE.name)
    logf = open(LOG if not args.quick else HERE / "memory_hierarchy_quick.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    cache = load_cache(cache_path)
    j1 = stage1_jobs(args.quick)
    if not args.report:
        if args.stage in (0, 1):
            run_jobs(j1, cache, cache_path, args.workers, args.wait, log)
        if args.stage in (0, 2):
            run_jobs(stage2_jobs(cache, j1, args.quick), cache, cache_path, args.workers, args.wait, log)
        if args.stage in (0, 4):
            p4 = probe_jobs(cache, j1, 4, quick=args.quick)
            run_jobs(p4, cache, cache_path, args.workers, args.wait, log)
            run_jobs(low_probe_jobs(cache, j1, p4), cache, cache_path, args.workers, args.wait, log)
        if args.stage == 3:
            run_jobs(probe_jobs(cache, j1, 3, (0.25, 4.0)), cache, cache_path, args.workers, args.wait, log)
    if args.report or args.stage == 0:
        import memory_hierarchy_report as rep
        rep.build(cache, j1, quick=args.quick)


if __name__ == "__main__":
    main()
