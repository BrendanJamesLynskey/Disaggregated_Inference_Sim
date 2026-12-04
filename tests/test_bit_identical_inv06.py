"""Brief INV-06 (2026-12-04): with ``idle_gate_saving`` off (its default, 0.0) every earlier simulator number is unchanged and
bit-identical.

The digests are the ones of tests/fixtures/inv02_golden.json (commit ac1846a, before agent sessions, the two-tier memory, the
fitted device model or the idle-gating option existed). The new option touches the static-energy accounting only, so with it
on nothing about timing may change either: that is tested too, and the saving is checked against its closed form.
"""

import json
from dataclasses import replace

import pytest

from disagg_sim.agent_metrics import summarise_tasks, task_table
from disagg_sim.hardware import DEVICE_PRESETS, LLAMA3_8B
from disagg_sim.metrics import summarise
from disagg_sim.sim import SimConfig, simulate
from disagg_sim.workload import AGENT_WORKLOADS
from test_bit_identical_inv02 import CASES, FIXTURE, digest


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_earlier_case_is_bit_identical_with_idle_gating_off(name):
    golden = json.loads(FIXTURE.read_text())
    assert digest(name) == golden[name], f"{name}: the idle-gating option changed a number while off"


def _agent(**kw):
    w = AGENT_WORKLOADS["agent-measured"]
    cfg = SimConfig(model=LLAMA3_8B, device=DEVICE_PRESETS["h100"], devices_per_instance=1, mode="colocated", n_colocated=2,
                    kv_policy="paged", prefix_caching=True, ttft_slo=w.ttft_slo, tpot_slo=w.tpot_slo, **kw)
    return simulate(cfg, w.generate(0.1, 6, seed=1))


def test_default_equals_explicit_zero_for_agent_metrics():
    a, b = _agent(), _agent(idle_gate_saving=0.0)
    assert json.dumps(summarise(a), sort_keys=True, default=str) == json.dumps(summarise(b), sort_keys=True, default=str)
    assert task_table(a, seed=1) == task_table(b, seed=1)
    assert summarise_tasks(a, seed=1) == summarise_tasks(b, seed=1)


def test_idle_gating_changes_static_energy_only_and_matches_the_closed_form():
    off, on = _agent(), _agent(idle_gate_saving=0.6)
    assert [r.finish for r in off.requests] == [r.finish for r in on.requests]      # timing untouched
    assert off.horizon == on.horizon
    e0, e1 = summarise(off)["energy"], summarise(on)["energy"]
    expect = sum(i.cost.idle_w * 0.6 * (off.horizon - i.busy) for i in off.instances)
    s0 = e0["breakdown"]["static"] * e0["total_J"]
    s1 = e1["breakdown"]["static"] * e1["total_J"]
    assert s0 - s1 == pytest.approx(expect, rel=1e-9)
    assert e1["total_J"] < e0["total_J"]
    t0, t1 = summarise_tasks(off, seed=1), summarise_tasks(on, seed=1)
    assert t1["energy_j"]["p50"] < t0["energy_j"]["p50"]
    assert t1["latency_s"] == t0["latency_s"]
