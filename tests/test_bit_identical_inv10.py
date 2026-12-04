"""Brief INV-10 (2026-12-04): with the new option off (``Parallel.pp_microbatches`` 1, the default) every earlier simulator
number is unchanged and bit-identical, pipeline-parallel runs included.

``inv10_golden.json`` holds digests of pipeline-parallel runs (``pp`` above 1, plain and two-tier devices, a mixture-of-experts
model, an explicit ``microbatches``) computed on commit 50e3d37 (before INV-10) by ``WRITE_GOLDEN=1 pytest
tests/test_bit_identical_inv10.py`` on that commit's source (stated here because the fixture is the claim). The 14 cases of
``inv02_golden.json`` and the 4 of ``inv08_golden.json`` are re-checked by their own test files, which this change leaves intact.
"""

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from disagg_sim.agent_metrics import summarise_tasks
from disagg_sim.hardware import DEVICE_PRESETS, LLAMA3_8B, LLAMA3_70B, MIXTRAL_8X7B, Parallel
from disagg_sim.metrics import summarise
from disagg_sim.sim import SimConfig, simulate
from disagg_sim.workload import AGENT_WORKLOADS

FIXTURE10 = Path(__file__).parent / "fixtures" / "inv10_golden.json"


def _agent(system, model, n_dev, **kw):
    w = AGENT_WORKLOADS["agent-measured"]
    cfg = SimConfig(model=model, device=DEVICE_PRESETS[system], devices_per_instance=n_dev, mode="colocated", n_colocated=2,
                    kv_policy="paged", ttft_slo=w.ttft_slo, tpot_slo=w.tpot_slo, **kw)
    return cfg, w.generate(0.1, 6, seed=1)


CASES10 = {
    "sram_asic_8b_pp4": lambda: _agent("sram-asic", LLAMA3_8B, 4, parallel=Parallel(tp=1, pp=4), prefix_caching=True),
    "sram_asic_8b_pp8_mb2": lambda: _agent("sram-asic", LLAMA3_8B, 16, parallel=Parallel(tp=2, pp=8, microbatches=2),
                                           prefix_caching=True, tool_wait_kv="adaptive"),
    "sram_asic_70b_tp4_pp16_chunked": lambda: _agent("sram-asic", LLAMA3_70B, 64, parallel=Parallel(tp=4, pp=16),
                                                     batch_policy="chunked", max_num_batched_tokens=2048, tool_wait_kv="keep"),
    "h100_70b_tp2_pp2": lambda: _agent("h100", LLAMA3_70B, 4, parallel=Parallel(tp=2, pp=2), prefix_caching=True),
    "b200_mixtral_tp2_pp2_ep2": lambda: _agent("b200", MIXTRAL_8X7B, 4, parallel=Parallel(tp=2, pp=2, ep=2, expert_imbalance=1.2),
                                               prefix_caching=True),
}


def digest10(name: str, mutate=None) -> str:
    cfg, reqs = CASES10[name]()
    if mutate:
        cfg = mutate(cfg)
    res = simulate(cfg, reqs)
    blob = {"requests": [[r.rid, r.arrival, r.prefill_start, r.first_token, r.decode_start, r.finish, r.tokens_out, list(r.itls)]
                         for r in reqs],
            "instances": [[i.name, i.busy, i.steps, i.compute_j, i.memory_j, i.batch_sum, i.comm_time, i.comm_j] for i in res.instances],
            "summary": summarise(res), "tasks": summarise_tasks(res, seed=1)}
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=repr).encode()).hexdigest()


def test_write_or_skip():
    if os.environ.get("WRITE_GOLDEN") == "1":
        FIXTURE10.write_text(json.dumps({n: digest10(n) for n in CASES10}, indent=1, sort_keys=True) + "\n")
    assert FIXTURE10.exists()


@pytest.mark.parametrize("name", sorted(CASES10))
def test_pipeline_parallel_cases_are_bit_identical(name):
    assert digest10(name) == json.loads(FIXTURE10.read_text())[name], f"{name}: INV-10 changed a number while off"


@pytest.mark.parametrize("name", sorted(CASES10))
def test_explicit_one_equals_omitted(name):
    """``pp_microbatches=1`` spelled out is the same run as the default."""
    def spell(cfg):
        return replace(cfg, parallel=replace(cfg.parallel, pp_microbatches=1))
    assert digest10(name, spell) == json.loads(FIXTURE10.read_text())[name]
