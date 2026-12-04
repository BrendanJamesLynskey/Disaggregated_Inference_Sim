"""Brief INV-08 (2026-12-04): with the two new options off (``Accelerator.sram_holds_kv`` True, the default, and no parallelism on a
two-tier device) every earlier simulator number is unchanged and bit-identical.

The digests of ``inv02_golden.json`` (commit ac1846a) cover every case that existed before agent sessions. The two-tier memory is
newer than that file, so ``inv08_golden.json`` holds digests of its runs computed on commit cd00617 (before INV-08), by
``WRITE_GOLDEN=1 pytest tests/test_bit_identical_inv08.py`` on that commit's source (stated here because the fixture is the claim).
"""

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from disagg_sim.agent_metrics import summarise_tasks
from disagg_sim.hardware import DEVICE_PRESETS, LLAMA3_8B, LLAMA3_70B, Parallel
from disagg_sim.metrics import summarise
from disagg_sim.sim import SimConfig, simulate
from disagg_sim.workload import AGENT_WORKLOADS
from test_bit_identical_inv02 import CASES, FIXTURE, digest

FIXTURE8 = Path(__file__).parent / "fixtures" / "inv08_golden.json"


def _agent(system, model, n_dev, **kw):
    w = AGENT_WORKLOADS["agent-measured"]
    cfg = SimConfig(model=model, device=DEVICE_PRESETS[system], devices_per_instance=n_dev, mode="colocated", n_colocated=2,
                    kv_policy="paged", ttft_slo=w.ttft_slo, tpot_slo=w.tpot_slo, **kw)
    return cfg, w.generate(0.1, 6, seed=1)


CASES8 = {
    "sram_asic_8b_discard": lambda: _agent("sram-asic", LLAMA3_8B, 8),
    "sram_asic_8b_prefix_adaptive": lambda: _agent("sram-asic", LLAMA3_8B, 8, prefix_caching=True, tool_wait_kv="adaptive"),
    "sram_asic_70b_chunked_keep": lambda: _agent("sram-asic", LLAMA3_70B, 64, batch_policy="chunked",
                                                 max_num_batched_tokens=2048, tool_wait_kv="keep"),
    "h100_tp4_70b_parallel": lambda: _agent("h100", LLAMA3_70B, 4, parallel=Parallel(tp=4), prefix_caching=True),
}


def digest8(name: str) -> str:
    cfg, reqs = CASES8[name]()
    res = simulate(cfg, reqs)
    blob = {"requests": [[r.rid, r.arrival, r.prefill_start, r.first_token, r.decode_start, r.finish, r.tokens_out, list(r.itls)]
                         for r in reqs],
            "instances": [[i.name, i.busy, i.steps, i.compute_j, i.memory_j, i.batch_sum] for i in res.instances],
            "summary": summarise(res), "tasks": summarise_tasks(res, seed=1)}
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=repr).encode()).hexdigest()


def test_write_or_skip():
    if os.environ.get("WRITE_GOLDEN") == "1":
        FIXTURE8.write_text(json.dumps({n: digest8(n) for n in CASES8}, indent=1, sort_keys=True) + "\n")
    assert FIXTURE8.exists()


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_earlier_case_is_bit_identical(name):
    assert digest(name) == json.loads(FIXTURE.read_text())[name]


@pytest.mark.parametrize("name", sorted(CASES8))
def test_two_tier_and_parallel_cases_are_bit_identical(name):
    assert digest8(name) == json.loads(FIXTURE8.read_text())[name], f"{name}: the INV-08 options changed a number while off"


def test_no_preset_turns_the_option_on():
    assert all(d.sram_holds_kv for d in DEVICE_PRESETS.values())


def test_explicit_default_equals_omitted():
    cfg, reqs = CASES8["sram_asic_8b_prefix_adaptive"]()
    cfg2 = replace(cfg, device=replace(cfg.device, sram_holds_kv=True))
    a, b = simulate(cfg, reqs), simulate(cfg2, AGENT_WORKLOADS["agent-measured"].generate(0.1, 6, seed=1))
    assert [r.finish for r in a.requests] == [r.finish for r in b.requests]
