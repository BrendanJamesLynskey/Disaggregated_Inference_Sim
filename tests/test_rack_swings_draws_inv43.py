"""INV-43: the per-instance session draws of examples/rack_swings_draws.py differ run to run, keep every task and keep sub-agents with their parents; the plan is the stated size."""
import sys
from pathlib import Path

EX = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EX))
import memory_hierarchy as mh  # noqa: E402
import rack_swings_draws as rd  # noqa: E402


def _parents(key):
    return [t["id"] if "id" in t else repr(t) for t in mh.AGENT_WORKLOADS[key].tasks() if t.get("parent") is None]


def test_draws_are_different_orders_of_the_same_parent_tasks():
    a, b = rd.shuffled_preset(0), rd.shuffled_preset(1)
    assert a != b
    base = mh.AGENT_WORKLOADS[rd.PRESET].tasks()
    for key in (a, b):
        ts = mh.AGENT_WORKLOADS[key].tasks()
        assert len(ts) == len(base)
        assert sorted(map(repr, ts)) == sorted(map(repr, base))
        assert [t for t in ts if t.get("parent") is not None] == [t for t in base if t.get("parent") is not None]
    assert _parents(a) != _parents(b)
    assert rd.shuffled_preset(0) == a                    # same draw number, same preset


def test_plan_has_the_stated_cells_and_run_sizes():
    cs = rd.cells()
    assert len(cs) == 148
    assert rd.job_of("70b", "capdraw", 8, 3)["n"] == 16 and rd.job_of("70b", "capdraw", 1, 3)["n"] == 1
    assert rd.job_of("8b", "speedburst", 32, 0)["n"] == 64
    assert rd.job_of("70b", "speedsteady", 0, 2)["seed"] == 2
