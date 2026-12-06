"""Brief INV-36 (2026-12-06): INV-08's design points re-run with the bracketing probe (`examples/inv08_bracketed.py`).
No simulator code changed; these tests check that the configurations are INV-08's shortlist, that the probe starts at INV-08's own cached run,
and that the report keeps every bracket."""

import json
import sys
from pathlib import Path

EX = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EX))
import capacity_bisect as cb  # noqa: E402
import inv08_bracketed as ib  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
from agentic import job_id, load_cache  # noqa: E402


def test_plan_is_inv08_shortlist():
    cfgs = ib.plan_configs(load_cache(mh.CACHE))
    keys = [ib.key_of(c) for c in cfgs]
    assert len(keys) == len(set(keys)) == 108
    a = [c for c in cfgs if c["stage"] == "a"]
    assert len(a) == 54, "one configuration per placement and baseline per cell"
    assert all(c["base"].get("stack", mh.STACK) == mh.STACK for c in cfgs), "no speculative variants"
    assert {c["placement"] for c in cfgs} == set(mh.PLACEMENTS) | set(mh.BASELINES)


def test_probe_starts_at_the_cached_inv08_run():
    cache = load_cache(mh.CACHE)
    for c in ib.plan_configs(cache)[:20]:
        n0 = ib.PARETO_N[c["preset"]]
        assert job_id(cb.probe_job(c["base"], n0, n0)) in cache, "INV-08's own stage 4 run answers the first probe"


def test_report_keeps_every_bracket():
    out = json.loads((EX / "inv08_bracketed.json").read_text())
    rows = out["rows"]
    assert out["meta"]["n_brackets"] == len(rows) >= 54
    assert {r["status"] for r in rows} <= {"bracketed", "unbracketed", "no-pass"}
    for r in rows:
        if r["status"] == "bracketed":
            assert r["lo"] < r["hi"] and r["meets_latency_target"] and r["usd_per_task"] > 0
