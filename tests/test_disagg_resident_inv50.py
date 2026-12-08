"""Brief INV-50 (2026-12-07): a decode pool beside a prefill pool. ``decode_resident`` keeps a session's KV on the decode pool across a tool wait and runs the next
step's small prefill there (only the first call crosses the link); ``kv_stream`` hides the hand-off under the prefill. Both default off and change nothing."""
from dataclasses import replace

import pytest

from disagg_sim.hardware import H100_SXM, LINKS, LLAMA3_8B
from disagg_sim.sim import SimConfig, simulate
from disagg_sim.workload import Request


def sessions(n=6, steps=4, p0=3000, grow=400, out=60, think=1.0):
    reqs, rid = [], 0
    for s in range(n):
        prev = None
        for k in range(steps):
            r = Request(rid, 0.2 * s if prev is None else 0.0, p0 + k * grow, out, after=prev, think=think if prev is not None else 0.0, task=s, step=k)
            reqs.append(r)
            prev, rid = r.rid, rid + 1
    return reqs


def cfg(**kw):
    base = dict(model=LLAMA3_8B, device=H100_SXM, devices_per_instance=1, mode="disagg", n_prefill=1, n_decode=1, link=LINKS["ib-ndr"],
                batch_policy="chunked", max_num_batched_tokens=2048, kv_policy="paged", prefix_caching=True)
    base.update(kw)
    return SimConfig(**base)


def test_resident_sends_only_first_calls_over_the_link():
    stateless = simulate(cfg(), sessions())
    resident = simulate(cfg(tool_wait_kv="keep", decode_resident=True), sessions())
    assert all(r.finish is not None for r in resident.requests)
    assert stateless.link.transfers == 24
    assert resident.link.transfers == 6                      # the six first calls
    assert resident.link.bytes < 0.5 * stateless.link.bytes


def test_resident_needs_a_parking_policy_and_disagg():
    with pytest.raises(ValueError):
        simulate(cfg(decode_resident=True), sessions())
    with pytest.raises(ValueError):
        simulate(cfg(mode="colocated", decode_resident=True, tool_wait_kv="keep"), sessions())
    with pytest.raises(ValueError):                           # parking in a disaggregated pool without the option is still refused
        simulate(cfg(tool_wait_kv="keep"), sessions())


def test_stream_hides_part_of_the_transfer_and_defaults_change_nothing():
    slow = replace(LINKS["ib-ndr"], bandwidth=2e9)
    a = simulate(cfg(link=slow), sessions(n=2, steps=1))
    b = simulate(cfg(link=slow, kv_stream=True), sessions(n=2, steps=1))
    assert a.link.hidden == 0.0 and b.link.hidden > 0.0
    assert b.link.bytes == a.link.bytes                       # the same bytes cross
    assert max(r.kv_ready - r.handoff_start for r in b.requests) < max(r.kv_ready - r.handoff_start for r in a.requests)


def test_affinity_keeps_a_session_on_one_prefill_instance():
    from disagg_sim.sim import Simulation
    reqs = sessions(n=4, steps=3)
    sim = Simulation(cfg(n_prefill=3, prefill_affinity=True), reqs)
    sim.run()
    assert all(r.finish is not None for r in reqs)
    for t in range(4):
        assert len({sim.pf_of[r.rid].idx for r in reqs if r.task == t}) == 1
