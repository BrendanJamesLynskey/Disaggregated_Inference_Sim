"""Brief INV-15 (2026-12-04): the parametric generation-heavy agent workload (`disagg_sim.reasoning`) and the proof that adding
it changed no earlier number. It is new code that no earlier path calls: the earlier trace files are byte-identical, the preset
registry is unchanged, and every case of tests/fixtures/inv02_golden.json is re-checked."""

import hashlib
import json

import pytest

from disagg_sim import reasoning as rs
from disagg_sim.workload import AGENT_WORKLOADS, DATA, agent_sessions
from test_bit_identical_inv02 import CASES, FIXTURE, digest

SHA = {"agent_trace_realistic.jsonl": "267d7902eced3bc39fbac073e9e2f2c0b6ae37296dcf4c738f894404abb89412",
       "agent_trace_measured.jsonl": "227842f9d1e1c8c0fc0462af103b2e21a45b252689e5919f8237ceda01538c56"}


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_earlier_case_is_bit_identical_with_the_reasoning_module_added(name):
    assert digest(name) == json.loads(FIXTURE.read_text())[name]


@pytest.mark.parametrize("fname", sorted(SHA))
def test_earlier_trace_files_are_byte_identical(fname):
    assert hashlib.sha256((DATA / fname).read_bytes()).hexdigest() == SHA[fname]


def test_registry_is_unchanged():
    assert list(AGENT_WORKLOADS)[:3] == ["agent", "agent-measured", "agent-public"]   # INV-24 appended three presets


def test_generator_is_deterministic():
    assert rs.reasoning_tasks(0.5, 8, 1) == rs.reasoning_tasks(0.5, 8, 1)
    assert rs.reasoning_tasks(0.5, 8, 1) != rs.reasoning_tasks(0.5, 8, 2)


def test_ratio_falls_from_coding_shape_to_reasoning_shape():
    r = [rs.ratio_of(rs.reasoning_tasks(t, 48, 1)) for t in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]
    assert r == sorted(r, reverse=True)
    assert 250 < r[0] < 350 and 1.5 < r[-1] < 3.5          # the grid of the sweep: about 300 to 1 down to about 2 to 1


def test_bisection_hits_the_target():
    t = rs.t_for_ratio(30.0)
    assert rs.ratio_of(rs.reasoning_tasks(t, 48, 1)) == pytest.approx(30.0, rel=0.02)


def test_tasks_are_valid_agent_sessions_and_respect_the_context_limit():
    tasks = rs.reasoning_tasks(1.0, 6, 1, 250.0)
    for t in tasks:
        assert t["parent"] is None and t["steps"][-1]["tool_wait_ms"] == 0.0
        for s in t["steps"]:
            assert s["new_input_tokens"] + s["prefix_reused_tokens"] + s["output_tokens"] <= rs.MAX_CONTEXT
    reqs = agent_sessions(tasks, 0.1, 6, 1)
    assert len(reqs) == sum(len(t["steps"]) for t in tasks)


def test_tool_wait_median_is_the_parameter():
    import statistics
    for med in (100.0, 2000.0):
        w = [s["tool_wait_ms"] for t in rs.reasoning_tasks(0.2, 48, 1, med) for s in t["steps"] if s["tool_wait_ms"] > 0]
        assert statistics.median(w) == pytest.approx(med, rel=0.15)
