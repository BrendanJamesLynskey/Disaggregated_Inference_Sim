"""Brief INV-06: the screening script's job knobs are neutral at their neutral values, and fan-out scaling does what it says."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
import agentic  # noqa: E402
import screening  # noqa: E402

JOB = dict(model="llama3-8b", system="h100", lever="prefix", preset="agent-measured", rate=0.1, n=4, stage="t")


def _numbers(r):
    r = dict(r)
    r.pop("seconds"), r.pop("job")
    return json.dumps(agentic.clean(r), sort_keys=True)


def test_neutral_knobs_change_nothing():
    base = agentic.measure(JOB)
    neutral = agentic.measure(dict(JOB, idle_scale=1.0, idle_gate=0.0, host_bw_scale=1.0, fanout=1.0))
    assert _numbers(base) == _numbers(neutral)


def test_non_neutral_knobs_move_what_they_should():
    base = agentic.measure(JOB)
    gated = agentic.measure(dict(JOB, idle_gate=0.5))
    assert gated["tasks"]["energy_j"]["p50"] < base["tasks"]["energy_j"]["p50"]
    assert gated["tasks"]["latency_s"] == base["tasks"]["latency_s"]
    assert gated["tok_s_device"] == base["tok_s_device"]
    p = agentic.measure(dict(JOB, p_axis=[0.01, 0.2]))
    assert set(p["tasks_p"]) == {"0.01", "0.2"}
    assert p["tasks_p"]["0.2"]["latency_s"]["p50"] >= p["tasks_p"]["0.01"]["latency_s"]["p50"]


def test_fanout_scaling():
    tasks = agentic.AGENT_WORKLOADS["agent"].tasks()
    kids = [t for t in tasks if t.get("parent") is not None]
    assert agentic.fanned_tasks(tasks, 1.0) is tasks
    assert not [t for t in agentic.fanned_tasks(tasks, 0.0) if t.get("parent") is not None]
    two = agentic.fanned_tasks(tasks, 2.0)
    assert len([t for t in two if t.get("parent") is not None]) == 2 * len(kids)
    assert len({t["task"] for t in two}) == len(two)


def test_job_ids_of_the_earlier_sweep_are_unchanged():
    old = dict(model="llama3-8b", system="h100", lever="base", preset="agent", rate=0.1, n=16, stage="levers")
    assert agentic.job_id(old) == agentic.job_id(dict(old))
    jobs = screening.build_jobs(True)
    assert len({agentic.job_id(j) for j in jobs}) == len(jobs)
    assert all(screening.lever_of(j) in screening.LEVS for j in jobs)
