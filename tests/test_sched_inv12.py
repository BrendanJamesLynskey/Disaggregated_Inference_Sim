"""Brief INV-12 (2026-12-04): scheduling placement (``SimConfig.sched``). With the option off (the default) every earlier
simulator number is bit-identical: the digests are those of tests/fixtures/inv02_golden.json, plus a field-by-field comparison
of default against explicit-off and a check that the new per-instance counters stay zero. Then the ordering each mode implies,
and a hand-computed decision time and step time."""

import json
from dataclasses import replace

import pytest

from disagg_sim.agent_metrics import task_table
from disagg_sim.hardware import DEVICE_PRESETS, LLAMA3_8B
from disagg_sim.metrics import sched_report, summarise
from disagg_sim.sim import SimConfig, simulate
from disagg_sim.workload import AGENT_WORKLOADS, Request
from test_bit_identical_inv02 import CASES, FIXTURE, digest

RTT, BASE = 10e-6, 20e-6


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_earlier_case_is_bit_identical_with_sched_off(name):
    golden = json.loads(FIXTURE.read_text())
    assert digest(name) == golden[name], f"{name}: the sched option changed a number while off"


def _cfg(**kw):
    w = AGENT_WORKLOADS["agent-measured"]
    base = dict(model=LLAMA3_8B, device=DEVICE_PRESETS["h100"], devices_per_instance=1, mode="colocated", n_colocated=2,
                kv_policy="paged", prefix_caching=True, tool_wait_kv="adaptive", ttft_slo=w.ttft_slo, tpot_slo=w.tpot_slo)
    base.update(kw)
    return SimConfig(**base)


def _run(n=8, **kw):
    return simulate(_cfg(**kw), AGENT_WORKLOADS["agent-measured"].generate(0.05, n, seed=1))


def _json(res):
    return json.dumps(summarise(res), sort_keys=True, default=str) + json.dumps(task_table(res, seed=1), sort_keys=True)


def _host(**kw):
    return dict(sched="host", sched_rtt_s=RTT, sched_host_base_s=BASE, **kw)


def _lat(res):
    return task_table(res, seed=1)


def test_default_equals_explicit_off_and_counters_are_zero():
    a, b = _run(), _run(sched="none", sched_rtt_s=0.0, sched_onchip_cycles=200)
    assert _json(a) == _json(b)
    r = sched_report(a)
    assert r["decisions"] == 0 and r["exposed_s"] == 0.0 and r["host_link_bytes"] == 0


def test_zero_cost_host_equals_off():
    """A host decision that costs nothing changes no summary number."""
    assert _json(_run(sched="host")) == _json(_run())


def test_mode_ordering_host_slowest_onchip_fastest():
    """Open-loop requests (closed-loop agent runs reorder under tiny shifts, so a 1 us change can move a horizon either way)."""
    reqs = [Request(rid=i, arrival=0.01 * i, prompt_len=512, output_len=64) for i in range(12)]
    cfg = dict(model=LLAMA3_8B, device=DEVICE_PRESETS["h100"], devices_per_instance=1, mode="colocated", n_colocated=1)
    run = lambda **kw: simulate(SimConfig(**cfg, **kw), [replace(r) for r in reqs])  # noqa: E731
    off, on = run(), run(sched="onchip")
    ov, ho = run(**{**_host(), "sched": "overlapped"}), run(**_host())
    assert off.horizon <= on.horizon <= ov.horizon <= ho.horizon
    assert sched_report(ho)["exposed_s"] > sched_report(ov)["exposed_s"] > sched_report(on)["exposed_s"] > 0


def test_overlapped_equals_onchip_when_decision_is_below_step_time():
    """A saturated queue (every request at t=0, one instance): the decision (30 us) is far below every step (milliseconds), so
    overlapped exposes only the first step's decision (no step before it to hide behind) and the run matches an on-chip
    decision of zero cycles plus that one exposure."""
    reqs = [Request(rid=i, arrival=0.0, prompt_len=512, output_len=64) for i in range(8)]
    cfg = dict(model=LLAMA3_8B, device=DEVICE_PRESETS["h100"], devices_per_instance=1, mode="colocated", n_colocated=1)
    ov = simulate(SimConfig(**cfg, **{**_host(), "sched": "overlapped"}), [replace(r) for r in reqs])
    oc = simulate(SimConfig(**cfg, sched="onchip", sched_onchip_cycles=0), [replace(r) for r in reqs])
    assert sched_report(oc)["exposed_s"] == 0.0
    assert sched_report(ov)["exposed_s"] == pytest.approx(RTT + BASE, rel=1e-12)
    assert ov.horizon == pytest.approx(oc.horizon + RTT + BASE, rel=1e-12)
    assert sum(i.steps for i in ov.instances) > 50


def test_overlapped_exposes_the_excess_when_decision_exceeds_step():
    reqs = [Request(rid=0, arrival=0.0, prompt_len=256, output_len=200)]
    cfg = dict(model=LLAMA3_8B, device=DEVICE_PRESETS["h100"], devices_per_instance=1, mode="colocated", n_colocated=1)
    off = simulate(SimConfig(**cfg), [replace(r) for r in reqs])
    big = 0.05                                     # a 50 ms decision, far above a decode step of about 5 ms
    ov = simulate(SimConfig(**cfg, sched="overlapped", sched_rtt_s=big), [replace(r) for r in reqs])
    ho = simulate(SimConfig(**cfg, sched="host", sched_rtt_s=big), [replace(r) for r in reqs])
    steps = sum(i.steps for i in ho.instances)
    assert ho.horizon == pytest.approx(off.horizon + steps * big, rel=1e-9)        # host: every step pays in full
    assert ov.horizon < ho.horizon and ov.horizon > off.horizon                    # overlapped: only the excess


def test_hand_computed_step_time_host_and_onchip():
    """One request, one decode step of known cost: the step time is cost + decision, decision from the stated form."""
    reqs = [Request(rid=0, arrival=0.0, prompt_len=128, output_len=2)]
    cfg = dict(model=LLAMA3_8B, device=DEVICE_PRESETS["h100"], devices_per_instance=1, mode="colocated", n_colocated=1)
    off = simulate(SimConfig(**cfg), [replace(r) for r in reqs])
    per_seq, per_sess = 2e-6, 1e-6
    ho = simulate(SimConfig(**cfg, **_host(sched_host_per_seq_s=per_seq, sched_host_per_session_s=per_sess)),
                  [replace(r) for r in reqs])
    # steps: the prefill step (batch 1, queue holds the request taken before the step: 0 running, 0 queued after popleft)
    # and one decode step (batch 1, 1 running); sessions counted at the decision instant.
    d_prefill = RTT + BASE + per_seq * 1 + per_sess * 0
    d_decode = RTT + BASE + per_seq * 1 + per_sess * 1
    assert ho.horizon == pytest.approx(off.horizon + d_prefill + d_decode, rel=1e-12)
    oc = simulate(SimConfig(**cfg, sched="onchip", sched_onchip_cycles=500, sched_clock_hz=1e9), [replace(r) for r in reqs])
    assert oc.horizon == pytest.approx(off.horizon + 2 * 500e-9, rel=1e-12)
    assert sched_report(ho)["host_link_bytes"] == 2 * 8 * 1 * 2


def test_host_cost_is_monotonic_in_round_trip():
    h = [_run(sched="host", sched_rtt_s=x).horizon for x in (0.0, 2e-6, 10e-6, 50e-6)]
    assert h == sorted(h)


def test_decision_events_are_counted_and_priced():
    r = sched_report(_run(**_host()))
    assert r["events"] > 0 and r["host_link_bytes"] > 0
    cheap = sched_report(_run(**_host()))["exposed_s"]
    dear = sched_report(_run(**_host(sched_host_event_s=1e-3)))["exposed_s"]
    assert dear > cheap


def test_unknown_mode_and_fast_forward_are_refused():
    with pytest.raises(ValueError):
        _run(sched="cloud")
    with pytest.raises(ValueError):
        simulate(SimConfig(model=LLAMA3_8B, device=DEVICE_PRESETS["h100"], fast_forward=True, sched="host"),
                 [Request(rid=0, arrival=0.0, prompt_len=64, output_len=4)])
