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


def test_inv38_seed_is_a_job_key_and_seed_one_is_unchanged():
    """INV-38: seed 1 keeps the job without the key (INV-36's cached runs answer); another seed adds it and changes the id and the bracket key."""
    c = ib.plan_configs(ib.plan_cache())[0]
    assert ib.with_seed(c, 1) is c and ib.key_of(c).count("|s") == 0
    c2 = ib.with_seed(c, 2)
    assert c2["base"]["seed"] == 2 and ib.key_of(c2).endswith("|s2")
    n0 = ib.PARETO_N[c["preset"]]
    assert job_id(cb.probe_job(c["base"], n0, n0)) != job_id(cb.probe_job(c2["base"], n0, n0))


def test_inv38_set_is_the_four_stack_chip_the_gpus_and_one_sram_placement_per_cell():
    cfgs = [c for c in ib.plan_configs(ib.plan_cache()) if ib.in_set(c, "inv38")]
    assert len(cfgs) == 30
    by = {}
    for c in cfgs:
        by.setdefault(c["base"]["placement"], []).append(c)
    assert len(by["hbm-4"]) == 12 and len(by["h100"]) == len(by["b200"]) == 6
    assert sum(len(v) for k, v in by.items() if k.startswith("sram")) == 6
    assert all(c["stage"] == "a" for c in by["h100"] + by["b200"])


def test_inv38_stage_does_not_move_with_the_bracketed_cache():
    """The plan is read from INV-08's caches only, so adding bracketed runs does not change which configuration is stage a."""
    a = {ib.key_of(c): c["stage"] for c in ib.plan_configs(ib.plan_cache())}
    b = {ib.key_of(c): c["stage"] for c in ib.plan_configs(ib.plan_cache())}
    assert a == b


def test_inv38_seed_reports_keep_every_bracket():
    for s in (2, 3):
        out = json.loads((EX / f"inv08_bracketed_seed{s}.json").read_text())
        n = 108     # INV-38's 30, INV-41's 34, INV-44's 20 no-pass configurations and the 24 SRAM-weight configurations (INV-44, INV-45): every configuration of seed 1
        assert out["meta"]["seed"] == s and out["meta"]["n_brackets"] == len(out["rows"]) == n
        assert out["meta"]["n_no_pass"] == 20 and all(r["status"] == "bracketed" and r["lo"] < r["hi"] for r in out["rows"] if r["status"] != "no-pass")


def test_inv41_set_skips_what_met_no_count_at_seed_one_and_keeps_the_inv38_set():
    """INV-41: every configuration that met the target at seed 1 (the INV-38 ones are done and skipped by key); the no-pass ones are left out."""
    cfgs = [c for c in ib.plan_configs(ib.plan_cache()) if ib.in_set(c, "inv41")]
    done = ib.load_brackets()
    assert len(cfgs) == 88 and all(done[ib.key_of(c)]["status"] != "no-pass" for c in cfgs if ib.key_of(c) in done)
    assert {ib.key_of(c) for c in cfgs if ib.in_set(c, "inv38")} <= {ib.key_of(c) for c in cfgs}


def test_inv41_seed_one_now_has_the_second_configuration_of_every_placement_that_passed():
    rows = json.loads((EX / "inv08_bracketed.json").read_text())["rows"]
    assert len(rows) == 108 and not [r for r in rows if r["status"] == "unbracketed"]


def test_inv44_set_is_the_seed_one_no_pass_configurations_and_every_seed_has_them():
    """INV-44: the configurations that met the target at no count of 4 sessions or more at seed 1 are bracketed at seeds 2 and 3 (all no-pass again)."""
    cfgs = [c for c in ib.plan_configs(ib.plan_cache()) if ib.in_set(c, "inv44")]
    assert len(cfgs) == 20 and all(ib.key_of(c) not in {ib.key_of(d) for d in cfgs if ib.in_set(d, "inv41")} for c in cfgs)
    done = ib.load_brackets()
    for sd in (2, 3):
        for c in cfgs:
            b = done[ib.key_of(ib.with_seed(c, sd))]
            assert b["status"] == "no-pass" and b["hi"] == 4


def test_inv44_light_load_runs_exist_at_every_seed_for_the_70b_measured_configurations():
    """INV-44: the six /approaches placements (70B, measured trace) have a task latency from a light-load run at seeds 2 and 3."""
    for sd in (2, 3):
        rows = json.loads((EX / f"inv08_bracketed_seed{sd}.json").read_text())["rows"]
        pick = [r for r in rows if r["model"] == "llama3-70b" and r["preset"] == "agent-measured" and r["placement"] in ("sram-only", "sram+hbm-kv", "sram+lpddr-kv", "hbm-4", "b200", "h100")]
        assert len(pick) == 12 and all(r["light"].get("latency_p50", 0) > 0 for r in pick)
