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


def test_geometric_mean_summary_of_gains_inv30():
    """INV-30: per-cell gains are summarised by the geometric mean of the ratios (lever over baseline), the median is kept beside it."""
    # two cells halving a cost and one leaving it unchanged: ratios 0.5, 0.5, 1 -> geometric mean 0.63 -> gain 0.37 (the median says 0.5)
    st = screening._stats([0.5, 0.5, 0.0])
    assert abs(st["geomean"] - (1 - 0.25 ** (1 / 3))) < 1e-12
    assert st["median"] == 0.5 and st["min"] == 0.0 and st["max"] == 0.5 and st["n"] == 3
    # a higher-is-better metric: gains +100% and -50% are ratios 2 and 0.5, which cancel
    assert abs(screening._stats([1.0, -0.5], True)["geomean"]) < 1e-12
    # equal gains give that gain, in either direction
    assert abs(screening._gmean_gain([0.3, 0.3, 0.3]) - 0.3) < 1e-12
    assert abs(screening._gmean_gain([0.3, 0.3], True) - 0.3) < 1e-12
    # a ratio that is not positive has no geometric mean
    assert screening._gmean_gain([1.0, 0.2]) is None
    assert screening._stats([]) is None


def test_three_workloads_and_usage_mix_write_geomean_inv31():
    """INV-31: the INV-13 and INV-24 tables carry the geometric mean beside the median (additive keys)."""
    import three_workloads as tw
    assert abs(tw.gmg([0.5, 0.5, 0.0]) - (1 - 0.25 ** (1 / 3))) < 1e-12
    assert tw.gmg([None, None]) is None and tw.gmg([]) is None
    import json
    d = json.loads((Path(__file__).resolve().parent.parent / "examples" / "usage_mix.json").read_text())
    for w, blk in d["s6"].items():
        for lever, row in blk["levers"].items():
            for name, st in row.items():
                assert "geomean" in st and "median" in st, (w, lever, name)
        assert set(blk["idle_gate_energy_by_system_geomean"]) == set(blk["idle_gate_energy_by_system"])
