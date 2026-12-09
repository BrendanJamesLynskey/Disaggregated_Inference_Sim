"""Brief INV-53 (2026-12-08): speculative decoding on a pipeline of chips. The opt-in ``Speculative.on_parallel`` allows pp above 1 and prices the draft on the target's layout;
the opt-in job keys ``spec_*`` of ``examples/memory_hierarchy.py`` build it. Absent, nothing changes: the lever summary string, the refusal of pp above 1 and every earlier job."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

EX = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EX))
import inv53_speculative as i53  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from disagg_sim.sim import Simulation  # noqa: E402
from disagg_sim.speculative import Speculative, expected_tokens, lookup_expected_tokens  # noqa: E402


def built(size, design):
    return i53.built_sim(size, design)[0]


def test_on_parallel_is_off_by_default_and_not_in_the_summary_string():
    sp = Speculative("mtp", 3, 0.7)
    assert sp.on_parallel is False
    assert "on_parallel" not in repr(sp) and repr(sp) == repr(replace(sp, on_parallel=True))


def test_pipeline_with_speculation_is_refused_unless_opted_in():
    cfg, _ = mh.build_cfg(sv.job_for("70b", "spd-fp8-hd4a70-mid", {"point": {"t": 0.0, "wait_ms": 4000.0}}, "light"))
    Simulation(cfg, [])                                                   # opted in by the job key
    with pytest.raises(ValueError, match="not modelled"):
        Simulation(replace(cfg, speculative=replace(cfg.speculative, on_parallel=False)), [])


def test_jobs_without_spec_keys_have_no_speculation():
    for d in ("spd-fp8-mid", "hyb-fp8-mid", "cap-fp8-mid"):
        assert built("70b", d).cfg.speculative is None


def test_kv_cache_is_eight_bit_and_weights_eight_bit_in_every_speculative_job():
    for size in ("70b", "8b"):
        for kind in ("spd", "hyb", "cap"):
            for code in (None, i53.MAIN, "lk279"):
                m = built(size, i53.dn(kind, size, code)).cfg.model
                assert (m.kv_bytes, m.weight_bytes) == (1.0, 1.0)


def test_job_keys_set_the_speculative_setting():
    sp = built("70b", "hyb-fp8-hd8a50-mid").cfg.speculative
    assert (sp.draft, sp.gamma, sp.alpha, sp.drafter, sp.on_parallel) == ("mtp", 8, 0.5, "head", True)
    sp = built("70b", "cap-fp8-lk279-mid").cfg.speculative
    assert (sp.drafter, sp.gamma, sp.ngram_share) == ("lookup", 4, i53.SHARE_279)
    assert abs(lookup_expected_tokens(i53.SHARE_279, 4) - 2.79) < 1e-3 and abs(lookup_expected_tokens(i53.SHARE_380, 4) - 3.80) < 1e-3
    sp = built("70b", "spd-fp8-sm4a70-mid").cfg.speculative
    assert (sp.draft, sp.gamma, sp.alpha) == ("llama3-8b", 4, 0.7)


def test_head_draft_runs_on_one_stage_and_a_separate_draft_on_the_ring():
    sim = built("70b", "spd-fp8-hd4a70-mid")
    inst = sim.instances[0]
    par = sim.cfg.parallel
    assert (par.tp, par.pp) == (7, 16)
    assert inst.draft_cost.n_devices == 7 and inst.draft_cost.parallel.pp == 1        # one layer on one stage's 7 chips
    sim = built("70b", "spd-fp8-sm4a70-mid")
    dc = sim.instances[0].draft_cost
    assert dc.parallel.pp == 16 and dc.n_devices == 112 and dc.parallel.pp_microbatches == 40   # the draft model's passes traverse the ring
    sim = built("70b", "hyb-fp8-sm4a70-mid")                                           # 32 layers into 10 stages: rounded to 30
    assert sim.instances[0].draft_cost.model.n_layers == 30


def test_verify_pass_costs_more_than_a_plain_step_and_less_than_k_plus_one_of_them():
    for d in ("spd-fp8-hd4a70-mid", "hyb-fp8-hd4a70-mid", "cap-fp8-hd4a70-mid"):
        inst = built("70b", d).instances[0]
        for b in (1, 16):
            plain = inst.cost.decode_sum(4096 * b, b).time
            spec = inst.spec_cost(4096 * b, b, []).time
            assert plain < spec < 5 * plain


def test_spec_cost_carries_stage_busy_seconds_on_a_pipeline_only():
    spd = built("70b", "spd-fp8-hd4a70-mid").instances[0]
    cap = built("70b", "cap-fp8-hd4a70-mid").instances[0]
    assert spd.spec_cost(4096 * 8, 8, []).stage_busy_s > spd.cost.step_spec(4096 * 8, 8, 5).stage_busy_s > 0
    assert cap.spec_cost(4096 * 8, 8, []).stage_busy_s == 0.0


def test_cutoff_arithmetic_has_the_expected_shape():
    c = i53.cutoff()
    k = "70b|cap-fp8-hd4a70-mid"
    f = [r["factor"] for r in c[k]["by_ctx"]["4096"]["rows"]]
    assert f[0] > 2.0 and f[-1] < f[0]                                   # a gain at one row, falling with the batch
    assert abs(c[k]["expected_tokens"] - expected_tokens(0.7, 4)) < 1e-12
