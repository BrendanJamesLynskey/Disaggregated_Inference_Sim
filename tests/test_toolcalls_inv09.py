"""Brief INV-09 (2026-12-04): tool-calling levers. With every new option off (``tools=None``, ``early_dispatch`` False,
``tool_host_s`` 0, ``resume_priority`` False, ``tool_wait_hint`` False) every earlier simulator number is bit-identical:
the digests are those of tests/fixtures/inv02_golden.json, and an agent workload built without a ToolModel is compared field
by field with one that passes the defaults explicitly. Each lever then has a test of the ordering it implies."""

import json
from dataclasses import replace

import pytest

from disagg_sim.agent_metrics import summarise_tasks, task_table
from disagg_sim.hardware import DEVICE_PRESETS, LLAMA3_8B
from disagg_sim.metrics import summarise
from disagg_sim.sim import SimConfig, simulate
from disagg_sim.toolcalls import PARTS, ToolModel, decompose, load_fit
from disagg_sim.workload import AGENT_WORKLOADS, Request
from test_bit_identical_inv02 import CASES, FIXTURE, digest


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_earlier_case_is_bit_identical_with_the_tool_options_off(name):
    golden = json.loads(FIXTURE.read_text())
    assert digest(name) == golden[name], f"{name}: a tool option changed a number while off"


def _cfg(**kw):
    w = AGENT_WORKLOADS["agent-measured"]
    base = dict(model=LLAMA3_8B, device=DEVICE_PRESETS["h100"], devices_per_instance=1, mode="colocated", n_colocated=2,
                kv_policy="paged", prefix_caching=True, tool_wait_kv="adaptive", ttft_slo=w.ttft_slo, tpot_slo=w.tpot_slo)
    base.update(kw)
    return SimConfig(**base)


def _fit():
    return load_fit("interactive")


def _run(tm=None, rate=0.05, n=8, seed=1, **kw):
    w = replace(AGENT_WORKLOADS["agent-measured"], tools=tm)
    return simulate(_cfg(**kw), w.generate(rate, n, seed=seed))


def _json(res):
    return json.dumps(summarise(res), sort_keys=True, default=str) + json.dumps(task_table(res, seed=1), sort_keys=True)


def test_workload_without_a_tool_model_is_untouched():
    a = AGENT_WORKLOADS["agent-measured"].generate(0.1, 6, seed=3)
    b = replace(AGENT_WORKLOADS["agent-measured"], tools=None).generate(0.1, 6, seed=3)
    assert [(r.prompt_len, r.output_len, r.think, r.after, r.n_calls, r.call_tokens, r.wait_hint) for r in a] == \
           [(r.prompt_len, r.output_len, r.think, r.after, r.n_calls, r.call_tokens, r.wait_hint) for r in b]
    assert all(r.n_calls == 0 and r.wait_hint is None and r.host_s == 0.0 for r in a)


def test_default_equals_explicit_off_for_agent_metrics():
    a = _run(None)
    b = _run(None, early_dispatch=False, tool_host_s=0.0, resume_priority=False, tool_wait_hint=False)
    assert _json(a) == _json(b)


def test_sim_options_do_nothing_on_a_workload_without_tool_events():
    # the options read fields only a ToolModel stamps: on the recorded workload they cannot change a number
    a = _run(None)
    b = _run(None, early_dispatch=True, tool_host_s=0.05, tool_wait_hint=True)
    assert [r.finish for r in a.requests] == [r.finish for r in b.requests]


def test_tool_model_is_seeded_and_changes_waits_only_through_its_own_rng():
    tm = ToolModel(fit=_fit())
    a, b = _run(tm), _run(tm)
    assert [r.finish for r in a.requests] == [r.finish for r in b.requests]
    w = AGENT_WORKLOADS["agent-measured"]
    plain = w.generate(0.05, 8, seed=1)
    modelled = replace(w, tools=tm).generate(0.05, 8, seed=1)
    assert [r.arrival for r in plain if r.after is None] == [r.arrival for r in modelled if r.after is None]   # arrivals use the main rng
    assert any(r.n_calls for r in modelled)


def _lat(res):
    return summarise_tasks(res, seed=1)["latency_s"]["mean"]


def test_parallel_calls_never_wait_longer_than_serial_calls():
    ser, par = _run(ToolModel(fit=_fit())), _run(ToolModel(fit=_fit(), parallel=True))
    assert _lat(par) <= _lat(ser) + 1e-9
    waits = lambda res: sum(r.tool_exec_s for r in res.requests)  # noqa: E731
    assert waits(par) < waits(ser)                  # the same draws, max instead of sum


def test_early_dispatch_shortens_and_never_lengthens_a_task():
    tm = ToolModel(fit=_fit(), parallel=True)
    off, on = _run(tm), _run(tm, early_dispatch=True)
    assert _lat(on) <= _lat(off) + 1e-6
    tm2 = ToolModel(fit=_fit(), parallel=True, partial_frac=0.5)
    assert _lat(_run(tm2, early_dispatch=True)) < _lat(on)       # a longer overlap window hides more of the tool
    # the overlap is capped by the tool's own time: no negative wait
    assert all(r.think >= 0 for r in _run(tm2, early_dispatch=True).requests)


def test_host_round_trip_adds_per_call_time_in_order():
    tm = ToolModel(fit=_fit(), parallel=True)
    lat = [_lat(_run(tm, tool_host_s=h)) for h in (0.0, 0.005, 0.05)]
    assert lat[0] < lat[1] < lat[2]
    res = _run(tm, tool_host_s=0.005)
    assert all(r.host_s == pytest.approx(0.005 * r.n_calls) for r in res.requests if r.n_calls and r.finish is not None
               and r.rid in {x.after for x in res.requests})


def test_jump_forward_moves_schema_tokens_from_decode_to_prefill_without_changing_the_context():
    base = replace(AGENT_WORKLOADS["agent-measured"], tools=ToolModel(fit=_fit())).generate(0.05, 8, seed=1)
    jump = replace(AGENT_WORKLOADS["agent-measured"], tools=ToolModel(fit=_fit(), jump_forward=True, jumpable_share=0.5)
                   ).generate(0.05, 8, seed=1)
    assert sum(r.output_len for r in jump) < sum(r.output_len for r in base)
    assert sum(r.jumped_tokens for r in jump) == sum(r.output_len for r in base) - sum(r.output_len for r in jump)
    # every agent's final context is what it was: the jumped tokens are in the next step's prompt
    def final(rs):
        d = {}
        for r in rs:
            d[(r.task, r.agent)] = r.prompt_len + r.output_len
        return d
    assert final(jump) == final(base)


def test_result_cap_cuts_input_tokens_and_ratio_scales_them():
    w = AGENT_WORKLOADS["agent-measured"]
    plain = replace(w, tools=ToolModel(fit=_fit())).generate(0.05, 8, seed=1)
    cap = replace(w, tools=ToolModel(fit=_fit(), result_cap=200)).generate(0.05, 8, seed=1)
    half = replace(w, tools=ToolModel(fit=_fit(), result_ratio=0.5)).generate(0.05, 8, seed=1)
    tot = lambda rs: sum(r.prompt_len for r in rs)  # noqa: E731
    assert tot(cap) < tot(plain) and tot(half) < tot(plain)


def test_resume_priority_serves_resumed_steps_no_later_and_changes_nothing_without_parks():
    tm = ToolModel(fit=_fit(), parallel=True)
    nopark = [_run(tm, rate=0.3, n=10, tool_wait_kv="discard", resume_priority=p) for p in (False, True)]
    assert [r.finish for r in nopark[0].requests] == [r.finish for r in nopark[1].requests]
    off, on = (_run(tm, rate=0.3, n=10, tool_wait_kv="keep", resume_priority=p) for p in (False, True))
    q = lambda res: sum(r.prefill_start - r.arrival for r in res.requests if r.after is not None) / max(1, sum(1 for r in res.requests if r.after is not None))  # noqa: E731
    assert q(on) <= q(off) + 1e-9


def test_wait_hint_changes_the_adaptive_decision_only_when_on():
    tm = ToolModel(fit=_fit(), parallel=True)
    off = _run(tm, rate=0.3, n=10)
    off2 = _run(tm, rate=0.3, n=10, tool_wait_hint=False)
    assert [r.finish for r in off.requests] == [r.finish for r in off2.requests]
    assert all(r.wait_hint is not None for r in off.requests if r.n_calls)


def test_decomposition_sums_to_the_task_latency():
    for kw in (dict(), dict(early_dispatch=True, tool_host_s=0.01)):
        res = _run(ToolModel(fit=_fit(), parallel=True), **kw)
        d = decompose(res)
        assert sum(d[k] for k in PARTS) == pytest.approx(d["latency"], rel=1e-9)
        rows = task_table(res, seed=1)
        assert d["latency"] == pytest.approx(sum(x["latency_no_retry_s"] for x in rows) / len(rows), rel=1e-9)


def test_tool_screen_job_runs_and_reports_the_decomposition():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
    import tool_screen as ts
    jobs = ts.build_jobs(quick=True)
    assert jobs and all(j["model"] == "llama3-8b" for j in jobs)
    r = ts.measure(next(j for j in jobs if j["lever"] == "early-dispatch" and j["stack"] == "all"))
    assert r["latency_p50"] > 0 and sum(r["decomposition"][k] for k in PARTS) == pytest.approx(r["decomposition"]["latency"])
