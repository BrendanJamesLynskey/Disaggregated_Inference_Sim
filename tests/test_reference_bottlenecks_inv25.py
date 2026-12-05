"""Brief INV-25 (2026-12-05): the reference-system bottleneck run (`examples/reference_bottlenecks.py`). No simulator code changed: the step log is an
opt-in wrapper installed by the script, so these tests check that the wrapper leaves a run bit-identical, that its shares add up, and that the
counterfactual and host-scheduler job keys change only the runs that carry them."""

import sys
from pathlib import Path

EX = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EX))
import reference_bottlenecks as rb  # noqa: E402
import memory_hierarchy as mh  # noqa: E402


def job(**kw):
    return dict(model="llama3-8b", stack=mh.STACK, placement="h100", sram_gib=0.0, kv="park-host", preset="agent-measured", rate=3.0, n=6, stage=1, **kw)


def test_wrapper_is_bit_identical():
    plain = mh.measure(job())                        # before the wrapper is installed in this process
    logged = rb.measure(job())
    for k in ("latency_mean", "latency_p50", "latency_p95", "busy_frac", "slo_attainment", "n_ok", "tok_s_device", "avg_power_w", "horizon_s"):
        assert plain[k] == logged[k], k


def test_shares_add_up():
    x = rb.measure(job())["inv25"]
    ts = x["time_share"]
    assert abs(ts["prefill"] + ts["decode"] + ts["host_link"] + ts["idle"] - 1.0) < 1e-6 or ts["idle"] == 0.0
    t = x["task_s"]
    assert abs(sum(t[k] for k in ("queue", "prefill", "decode", "host", "tool")) - t["latency"]) < 1e-6
    e = x["energy_j"]
    assert abs(e["dynamic"] + e["host_link"] + e["static_busy"] + e["static_idle"] - e["total"]) < 1e-6


def test_job_keys():
    base = rb.measure(job())
    sched = rb.measure(job(host_sched=True))
    assert sched["inv25"]["sched_exposed_share"] > 0 == base["inv25"]["sched_exposed_share"]
    bw = rb.measure(job(cf="bw"))
    assert bw["latency_mean"] <= base["latency_mean"]
    assert rb.job_id(job()) != rb.job_id(job(cf="bw"))


def test_node_scaling_plan():
    cells = rb.todo_cells(["70b", "8b"], ["interactive", "public", "reasoning"], ["h100", "b200"], ["park-host"])
    assert len(cells) == 12 and len({rb.cell_key(*c) for c in cells}) == 12
