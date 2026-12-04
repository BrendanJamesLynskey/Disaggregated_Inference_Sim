"""Brief INV-02 (2026-12-03): with every agent option off, every earlier number is unchanged and bit-identical.

``GOLDEN`` holds the SHA-256 of each case's whole result (every request's timestamps and inter-token latencies, every
instance's busy time, steps and energy, and the full ``summarise`` output) computed on commit ac1846a, before agent
sessions, the tool-wait KV policies, the sram-asic preset or the two-tier memory cost were added. The test reruns the
cases on the current code and compares the digests. Regenerate only on purpose: ``WRITE_GOLDEN=1 pytest
tests/test_bit_identical_inv02.py`` rewrites the fixture, which would break the claim.
"""

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from disagg_sim.hardware import (A100_40G, B200, H100_SXM, LINKS, LLAMA3_8B, LLAMA3_8B_CED, LLAMA3_70B, MIXTRAL_8X7B,
                                 OPT_13B, KV_PRESETS, Parallel)
from disagg_sim.metrics import summarise
from disagg_sim.sim import SimConfig, simulate
from disagg_sim.speculative import Speculative
from disagg_sim.workload import WORKLOADS, LengthDist, chat_sessions, poisson_workload

FIXTURE = Path(__file__).parent / "fixtures" / "inv02_golden.json"
C8 = SimConfig(mode="colocated", model=LLAMA3_8B, devices_per_instance=1)


def _poisson(n=120, rate=5.0, seed=2):
    return poisson_workload(rate, n, LengthDist(1500, 0.6), LengthDist(96, 0.6), seed=seed)


def _chat(n=120, seed=3):
    return chat_sessions(1.0, n, LengthDist(384, 0.19, lo=256, hi=512), LengthDist(6, 0.19, lo=4, hi=8), seed=seed,
                         turns=4, think=1.0, system_prompts=4, system_len=1024)


CASES = {
    "disagg_70b_default": (SimConfig(), _poisson),
    "disagg_fast": (SimConfig(fast_forward=True), _poisson),
    "disagg_hetero_compress": (SimConfig(model=LLAMA3_8B, devices_per_instance=1, decode_device=B200,
                                         kv_compression=KV_PRESETS["fp8"]), _poisson),
    "colocated_8b": (C8, _poisson),
    "colocated_power_cap_dvfs": (replace(C8, power_cap_w=300.0, dvfs=True), _poisson),
    "ced_decode": (SimConfig(model=LLAMA3_8B_CED, devices_per_instance=1, mode="disagg"), _poisson),
    "chunked_paged_prefix": (replace(C8, batch_policy="chunked", max_num_batched_tokens=512, kv_policy="paged",
                                     prefix_caching=True), _chat),
    "paged_swap_opt13b": (SimConfig(mode="colocated", model=OPT_13B, device=A100_40G, devices_per_instance=1,
                                    n_colocated=1, kv_policy="paged", preemption="swap", host_link=LINKS["pcie4"]),
                          lambda: poisson_workload(6.0, 150, LengthDist(161, 1.0, hi=1024), LengthDist(338, 1.0, hi=1024),
                                                   seed=1)),
    "disagg_levers_prefix": (SimConfig(model=LLAMA3_8B, devices_per_instance=1, kv_policy="paged", prefix_caching=True,
                                       batch_policy="chunked", max_num_batched_tokens=1024), _chat),
    "speculative_mtp": (replace(C8, speculative=Speculative("mtp", 3, 0.7)), _poisson),
    "quantised_tp4": (SimConfig(mode="colocated", model=LLAMA3_70B, n_colocated=1, parallel=Parallel(tp=4),
                                weight_format="fp8", compute_format="fp8", kv_format="fp8"), _poisson),
    "moe_ep": (SimConfig(mode="colocated", model=MIXTRAL_8X7B, n_colocated=1, devices_per_instance=2,
                         parallel=Parallel(tp=2, ep=2, expert_imbalance=1.2)), _poisson),
    "workload_chat_preset": (SimConfig(mode="colocated", model=LLAMA3_8B, devices_per_instance=1, kv_policy="paged",
                                       prefix_caching=True), lambda: WORKLOADS["chat"].generate(2.0, 150, seed=4)),
    "workload_coding_agent_preset": (SimConfig(mode="disagg", model=LLAMA3_8B, devices_per_instance=1, kv_policy="paged",
                                               prefix_caching=True),
                                     lambda: WORKLOADS["coding-agent"].generate(0.5, 120, seed=5)),
}


def digest(name: str) -> str:
    cfg, make = CASES[name]
    reqs = make()
    res = simulate(cfg, reqs)
    blob = {
        "requests": [[r.rid, r.arrival, r.prefill_start, r.first_token, r.decode_start, r.finish, r.tokens_out,
                      list(r.itls)] for r in reqs],
        "instances": [[i.name, i.busy, i.steps, i.compute_j, i.memory_j, i.batch_sum] for i in res.instances],
        "rejected": [r.rid for r in res.rejected],
        "summary": summarise(res),
    }
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=repr).encode()).hexdigest()


def test_write_or_skip():
    if os.environ.get("WRITE_GOLDEN") == "1":
        FIXTURE.write_text(json.dumps({n: digest(n) for n in CASES}, indent=1, sort_keys=True) + "\n")
    assert FIXTURE.exists()


@pytest.mark.parametrize("name", sorted(CASES))
def test_earlier_numbers_are_bit_identical(name):
    golden = json.loads(FIXTURE.read_text())
    assert digest(name) == golden[name], f"{name}: a number that agent sessions must not change has changed"
