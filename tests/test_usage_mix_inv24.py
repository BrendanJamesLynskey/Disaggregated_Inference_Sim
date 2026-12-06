"""Brief INV-24 (2026-12-05): three workload presets (`agent-timed-public-interactive`, `agent-timed-public-unattended`,
`agent-measured-subagent`) and the weighted usage mixes of `examples/usage_mix.py`. The presets are additive (new registry keys, new trace
files): every earlier case of tests/fixtures/inv02_golden.json and both older trace files are re-checked, and the new trace files are pinned
by their statistics and by the observed shape they were drawn from."""

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import pytest

from disagg_sim.workload import AGENT_WORKLOADS, DATA
from test_bit_identical_inv02 import CASES, FIXTURE, digest

EX = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EX))
import usage_mix as um  # noqa: E402

SHA = {"agent_trace_realistic.jsonl": "267d7902eced3bc39fbac073e9e2f2c0b6ae37296dcf4c738f894404abb89412",
       "agent_trace_measured.jsonl": "227842f9d1e1c8c0fc0462af103b2e21a45b252689e5919f8237ceda01538c56"}
BASE_KEYS = set(AGENT_WORKLOADS)


@pytest.fixture(autouse=True, scope="module")
def _restore_registry():
    """Registering the mixes adds keys to the shared registry; take them out again so other tests see the six presets."""
    yield
    for k in set(AGENT_WORKLOADS) - BASE_KEYS:
        del AGENT_WORKLOADS[k]


META = json.loads((DATA / "agent_traces.meta.json").read_text())


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_earlier_case_is_bit_identical_with_the_timed_presets_added(name):
    assert digest(name) == json.loads(FIXTURE.read_text())[name]


@pytest.mark.parametrize("fname", sorted(SHA))
def test_earlier_trace_files_are_byte_identical(fname):
    assert hashlib.sha256((DATA / fname).read_bytes()).hexdigest() == SHA[fname]


def test_registry_appends_three_presets_and_keeps_the_rest():
    keys = list(AGENT_WORKLOADS)
    assert keys[:3] == ["agent", "agent-measured", "agent-public"]
    assert keys[3:6] == [um.INT, um.UNA, um.SUB]
    for k in (um.INT, um.UNA, um.SUB):
        w = AGENT_WORKLOADS[k]
        assert (w.ttft_slo, w.tpot_slo, w.wait_scale, w.tools, w.structured_all) == (2.0, 0.03, 1.0, None, False)


@pytest.mark.parametrize("key,fname,tasks,steps", [(um.INT, "agent_trace_timed_interactive.jsonl", 246, 1157),
                                                   (um.UNA, "agent_trace_timed_unattended.jsonl", 43, 2311),
                                                   (um.SUB, "agent_trace_measured_subagent.jsonl", 41, 981)])
def test_trace_files_are_pinned_by_their_statistics(key, fname, tasks, steps):
    t = AGENT_WORKLOADS[key].tasks()
    stats = META[fname]["stats"]
    assert (len(t), sum(len(x["steps"]) for x in t)) == (tasks, steps) == (stats["tasks"], stats["steps"])
    assert max(s["new_input_tokens"] + s["prefix_reused_tokens"] + s["output_tokens"] for x in t for s in x["steps"]) <= 131072
    assert sum(1 for x in t if x["parent"] is None) == stats["parent_tasks"]


def test_waits_follow_the_observed_quantiles_not_a_lognormal():
    """Median close to the observed median and the mean within 15% of the observed mean (a lognormal with the observed median would miss by a factor of 2 to 4)."""
    for key, med, mean in ((um.INT, 155.0, 12289.7), (um.UNA, 56.0, 7471.9), (um.SUB, 867.0, 35995.0)):
        w = [s["tool_wait_ms"] for t in AGENT_WORKLOADS[key].tasks() for s in t["steps"] if s["tool_wait_ms"] > 0]
        assert statistics.median(w) == pytest.approx(med, rel=0.5)
        assert statistics.fmean(w) == pytest.approx(mean, rel=0.15)


def test_every_wait_is_inside_the_stated_support():
    for key, top in ((um.INT, 960_000), (um.UNA, 810_000), (um.SUB, 1_240_000)):
        w = [s["tool_wait_ms"] for t in AGENT_WORKLOADS[key].tasks() for s in t["steps"] if s["tool_wait_ms"] > 0]
        assert 0 < min(w) and max(w) <= top


def test_last_step_has_no_wait_and_sessions_are_the_inv01_format():
    for key in (um.INT, um.UNA, um.SUB):
        for t in AGENT_WORKLOADS[key].tasks():
            assert t["steps"][-1]["tool_wait_ms"] == 0.0
            for s in t["steps"]:
                assert set(s) == {"new_input_tokens", "prefix_reused_tokens", "output_tokens", "tool_wait_ms", "structured"}


def test_generate_is_deterministic():
    for key in (um.INT, um.UNA, um.SUB):
        f = lambda: [(r.arrival, r.prompt_len, r.output_len) for r in AGENT_WORKLOADS[key].generate(0.1, 5, seed=2)]  # noqa: E731
        assert f() == f()


# ── the mixes ──────────────────────────────────────────────────────────────
def test_mix_share_follows_tracelab_ratio():
    assert um.interactive_share("mix-today") == pytest.approx(1273 / (1273 + 4030))
    assert um.interactive_share("mix-unatt80") == 0.20 and um.interactive_share("mix-int80") == 0.80
    # the call-weighted mix puts 76% of model calls on the interactive preset
    f = um.interactive_share("mix-calls")
    ci, cu = um.calls_per_session(um.INT), um.calls_per_session(um.UNA)
    assert f * ci / (f * ci + (1 - f) * cu) == pytest.approx(232699 / (232699 + 72004), rel=1e-9)


@pytest.mark.parametrize("mix", sorted(um.MIXES))
def test_mix_trace_is_well_formed(mix):
    tasks = um.build_mix(mix)
    ids = [t["task"] for t in tasks]
    assert len(ids) == len(set(ids)) and ids == sorted(ids)
    parents = [t for t in tasks if t["parent"] is None]
    assert len(parents) == um.MIX_LEN
    assert all(t["parent"] in set(ids) for t in tasks if t["parent"] is not None)
    # an interactive parent is recognisable by its system prefix (the unattended and sub-agent presets have different ones)
    i_shared = {t["shared_prefix_tokens"] for t in AGENT_WORKLOADS[um.INT].tasks() if t["parent"] is None}
    n_int = sum(1 for t in parents if t["shared_prefix_tokens"] in i_shared)
    assert n_int / um.MIX_LEN == pytest.approx(um.interactive_share(mix), abs=0.02)


def test_mix_build_is_deterministic_and_register_is_idempotent():
    assert um.build_mix("mix-today") == um.build_mix("mix-today")
    um.register_mixes()
    um.register_mixes()
    assert len(AGENT_WORKLOADS["mix-today"].tasks()) == len(um.build_mix("mix-today"))


def test_bracket_plan_is_complete_and_unique():
    t = um.bracket_tasks()
    keys = [um.key_of(*x) for x in t]
    assert len(keys) == len(set(keys)) == 44
    assert {x[0] for x in t} >= {um.INT, um.UNA, um.SUB, um.AUTHOR, "mix-today", "mix-calls"}
    assert sum(1 for x in t if x[0] in um.TIMED and x[1] == "70b") == 2 * 2 * 2          # two presets, two seeds, two designs
    assert sum(1 for x in t if x[1] == "8b") == 6


def test_decisive_cell_plan():
    assert len(um.s6_jobs(um.INT)) == len(um.s6_jobs(um.UNA)) == 6 * len(um.LEVERS)
    assert len(um.s6_jobs(um.SUB)) == 6 * len(um.LEVERS_SUB)
    assert all(j["preset"] in AGENT_WORKLOADS for p in (um.INT, um.SUB) for j in um.s6_jobs(p))


def test_whole_run_kv_demand_inv30():
    """INV-30: ``demand_run`` weights the context a waiting session holds over every wait of the run, not over a steady window, and counts a session's
    life from its first arrival to its last finish. Two sessions of two steps: contexts 1,000 and 3,000 tokens, waits of 10 s and 30 s."""
    from types import SimpleNamespace as NS
    model = NS(kv_bytes_per_token=1000.0)
    res = NS(cfg=NS(model=model), requests=[
        NS(rid=0, task=0, arrival=0.0, finish=5.0, prompt_len=900, output_len=100, after=None),
        NS(rid=1, task=0, arrival=15.0, finish=20.0, prompt_len=1900, output_len=100, after=0),     # waited 10 s after a 1,000-token context
        NS(rid=2, task=1, arrival=0.0, finish=5.0, prompt_len=2900, output_len=100, after=None),
        NS(rid=3, task=1, arrival=35.0, finish=40.0, prompt_len=3900, output_len=100, after=2)])    # waited 30 s after a 3,000-token context
    d = um.demand_run(res)
    assert d["waiting_context_tokens"] == pytest.approx((1000 * 10 + 3000 * 30) / 40)
    assert d["gb_per_waiting_session"] == pytest.approx(2500 * 1000.0 / 1e9)
    assert d["waiting_share_of_session_time"] == pytest.approx(40 / (20 + 40))
    assert d["waiting_gb_per_100_sessions"] == pytest.approx(100 * (40 / 60) * 2500 * 1000.0 / 1e9)
    assert d["sessions"] == 2
