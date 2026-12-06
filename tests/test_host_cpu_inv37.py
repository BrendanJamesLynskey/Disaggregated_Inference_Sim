"""Brief INV-37 (2026-12-06): the opt-in host-CPU resource (``SimConfig.host_cpu``). Off (the default) every earlier number is
bit-identical (the digests are those of tests/fixtures/inv02_golden.json); a host that costs nothing changes no summary number; then
the orderings the options imply, and hand-computed call and step times."""

import json
from dataclasses import replace

import pytest

from disagg_sim.agent_metrics import task_table
from disagg_sim.hardware import DEVICE_PRESETS, LLAMA3_8B
from disagg_sim.hostcpu import HostCpu
from disagg_sim.metrics import summarise
from disagg_sim.sim import SimConfig, simulate
from disagg_sim.workload import AGENT_WORKLOADS, Request
from test_bit_identical_inv02 import CASES, FIXTURE, digest

ZERO = dict(call_base_s=0.0, tokenise_s_per_token=0.0, hash_s_per_token=0.0, step_base_s=0.0, step_per_seq_s=0.0,
            detok_s_per_token=0.0, mask_s_per_token=0.0, tool_cpu_share=0.0)


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_earlier_case_is_bit_identical_with_host_cpu_off(name):
    golden = json.loads(FIXTURE.read_text())
    assert digest(name) == golden[name], f"{name}: the host_cpu option changed a number while off"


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


def _mean_lat(res):
    return sum(q.finish - q.arrival for q in res.requests if q.finish is not None) / len(res.requests)


def test_zero_cost_host_equals_off():
    assert _json(_run(host_cpu=HostCpu(cores_per_node=8, **ZERO))) == _json(_run())
    assert _json(_run(host_cpu=HostCpu(cores_per_node=8, overlap=False, **ZERO))) == _json(_run())


def test_unconstrained_cost_changes_time_only_when_work_is_exposed():
    base = _run()
    plenty = _run(host_cpu=HostCpu(cores_per_node=1024))
    sync = _run(host_cpu=HostCpu(cores_per_node=1024, overlap=False))
    assert plenty.host.step_stall_s < 0.01 * plenty.horizon        # hidden behind the device step
    assert sync.host.step_stall_s > 20 * plenty.host.step_stall_s   # not hidden: every step waits for its host work
    assert base.host is None


def test_fewer_cores_never_faster():
    st = [_run(n=24, host_cpu=HostCpu(cores_per_node=c, mask="all", detok_s_per_token=200e-6)).host.step_stall_s / 1 for c in (256, 8, 2)]
    assert st[0] <= st[1] <= st[2] and st[2] > st[0]


def test_call_work_is_tokenise_plus_hash_on_one_core():
    """One request, an otherwise idle host: its arrival-to-queue delay is exactly call_base + prompt tokens x (tokenise + hash)."""
    hc = HostCpu(cores_per_node=8, **dict(ZERO, call_base_s=1e-3, tokenise_s_per_token=2e-6, hash_s_per_token=1e-6))
    r = Request(rid=0, arrival=0.0, prompt_len=1000, output_len=4)
    res = simulate(_cfg(host_cpu=hc, n_colocated=1), [r])
    assert r.cpu_s == pytest.approx(1e-3 + 1000 * 3e-6)
    assert res.host.calls == 1 and res.host.busy["call"] == pytest.approx(4e-3)
    assert r.prefill_start >= 4e-3 - 1e-12


def test_sync_step_waits_in_full_and_overlap_hides_it():
    hc_sync = HostCpu(cores_per_node=8, overlap=False, **dict(ZERO, step_base_s=1e-3))
    hc_ovl = replace(hc_sync, overlap=True)
    r1 = Request(rid=0, arrival=0.0, prompt_len=64, output_len=40)
    r2 = Request(rid=0, arrival=0.0, prompt_len=64, output_len=40)
    a = simulate(_cfg(host_cpu=hc_sync, n_colocated=1), [r1])
    b = simulate(_cfg(host_cpu=hc_ovl, n_colocated=1), [r2])
    steps = a.host.steps
    assert a.host.step_stall_s == pytest.approx(steps * 1e-3)
    assert b.host.step_stall_s == pytest.approx(1e-3)         # only the first step, after the idle gap, waits (the device step is longer than 1 ms)


def test_tools_on_host_stretch_the_wait_only_when_cores_are_short():
    few = _run(n=16, host_cpu=HostCpu(cores_per_node=2, tool_cpu_share=0.9, **{k: 0.0 for k in ZERO if k != "tool_cpu_share"}))
    many = _run(n=16, host_cpu=HostCpu(cores_per_node=1024, tool_cpu_share=0.9, **{k: 0.0 for k in ZERO if k != "tool_cpu_share"}))
    assert many.host.tool_delay_s == 0.0 and few.host.tool_delay_s > 0.0
    assert few.host.busy["tool"] == pytest.approx(many.host.busy["tool"], rel=0.2)


def test_unsupported_modes_are_refused():
    with pytest.raises(ValueError):
        simulate(_cfg(host_cpu=HostCpu(), sched="host"), [Request(rid=0, arrival=0.0, prompt_len=8, output_len=2)])
