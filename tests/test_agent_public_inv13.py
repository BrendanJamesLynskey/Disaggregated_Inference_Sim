"""Brief INV-13 (2026-12-04): the `agent-public` workload preset, built from `fit_params.agent_public` of the Inference
Architecture Lab's INV-11 file. The tests pin the preset (the trace file, the statistics the fit sets, the borrowed tool
waits and the stated max_context) and prove that adding it changed no earlier workload: the two earlier trace files are
byte-identical (SHA-256), the preset registry still holds them unchanged, and every case of tests/fixtures/inv02_golden.json
is re-checked."""

import hashlib
import json
import math
import statistics
from dataclasses import replace
from pathlib import Path

import pytest

from disagg_sim.workload import AGENT_WORKLOADS, DATA
from test_bit_identical_inv02 import CASES, FIXTURE, digest

W = AGENT_WORKLOADS["agent-public"]
SHA = {"agent_trace_realistic.jsonl": "267d7902eced3bc39fbac073e9e2f2c0b6ae37296dcf4c738f894404abb89412",
       "agent_trace_measured.jsonl": "227842f9d1e1c8c0fc0462af103b2e21a45b252689e5919f8237ceda01538c56",
       "agent_trace_public.jsonl": None}      # the new file is pinned by its statistics below


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_earlier_case_is_bit_identical_with_the_public_preset_added(name):
    assert digest(name) == json.loads(FIXTURE.read_text())[name]


@pytest.mark.parametrize("fname", [f for f, h in SHA.items() if h])
def test_earlier_trace_files_are_byte_identical(fname):
    assert hashlib.sha256((DATA / fname).read_bytes()).hexdigest() == SHA[fname]


def test_registry_keeps_the_earlier_presets_unchanged():
    assert list(AGENT_WORKLOADS)[:3] == ["agent", "agent-measured", "agent-public"]   # INV-24 appended three presets
    for k in ("agent", "agent-measured"):
        w = AGENT_WORKLOADS[k]
        assert (w.ttft_slo, w.tpot_slo, w.wait_scale, w.tools, w.structured_all) == (2.0, 0.03, 1.0, None, False)


def test_preset_slos_match_the_other_agent_presets():
    assert (W.ttft_slo, W.tpot_slo, W.system_variants, W.wait_scale, W.tools) == (2.0, 0.03, 1, 1.0, None)


def test_trace_statistics_are_pinned():
    tasks = W.tasks()
    steps = [s for t in tasks for s in t["steps"]]
    assert (len(tasks), len(steps)) == (48, 1493)
    assert all(t["parent"] is None for t in tasks)                      # fanout_prob is 0 in the fit: no sub-agents
    assert {t["shared_prefix_tokens"] for t in tasks} == {1119}         # system_tokens of the fit, tool_def_tokens 0
    assert max(s["new_input_tokens"] + s["prefix_reused_tokens"] for t in tasks for s in t["steps"]) <= 131072   # stated max_context
    assert max(len(t["steps"]) for t in tasks) <= 101                   # steps_max of the fit
    structured = sum(s["structured"] for s in steps) / len(steps)
    assert structured == pytest.approx(0.913, abs=0.03)                 # p_short of the fit
    meta = json.loads((DATA / "agent_traces.meta.json").read_text())["agent_trace_public.jsonl"]
    assert meta["stats"]["steps"] == 1493 and "BORROWED" not in meta["assumptions"] and "borrowed" in meta["assumptions"]


def test_tool_waits_are_the_stated_borrowed_lognormal():
    waits = [s["tool_wait_ms"] for t in W.tasks() for s in t["steps"] if s["tool_wait_ms"] > 0]
    assert statistics.median(waits) == pytest.approx(1116.0, rel=0.1)
    assert statistics.pstdev(math.log(w) for w in waits) == pytest.approx(1.78, rel=0.1)


@pytest.mark.parametrize("scale", [0.25, 4.0])
def test_wait_sensitivity_scales_every_wait(scale):
    a = W.generate(0.1, 6, seed=3)
    b = replace(W, wait_scale=scale).generate(0.1, 6, seed=3)
    ta = [r.think for r in a if r.think]
    tb = [r.think for r in b if r.think]
    assert len(ta) == len(tb) > 0
    assert all(y == pytest.approx(x * scale) for x, y in zip(ta, tb))


def test_generate_is_deterministic():
    f = lambda: [(r.arrival, r.prompt_len, r.output_len) for r in W.generate(0.1, 5, seed=2)]  # noqa: E731
    assert f() == f()
