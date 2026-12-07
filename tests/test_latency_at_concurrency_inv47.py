"""Brief INV-47 (2026-12-07): `examples/latency_at_concurrency.py` sweeps sessions in flight per design and records per-request quantiles. The settling rule
of a series, the FP8 jobs and the job identity with INV-28's cached runs are checked here; a real run checks that the quantile wrapper changes no field of the record."""

import sys
from pathlib import Path

EX = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EX))
import capacity_bisect as cb  # noqa: E402
import latency_at_concurrency as lac  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
from agentic import job_id, load_cache  # noqa: E402


def test_grid_is_540_runs_for_five_designs_plus_108_for_the_bf16_speed_chip():
    jobs = lac.all_jobs()
    assert len(jobs) == 2 * 2 * 6 * 3 * 9                     # sizes x workloads x designs x seeds x (light + 8 counts)
    assert len({job_id(j) for _, j in jobs}) == len(jobs)


def test_seed_one_has_no_seed_key_and_other_seeds_do():
    assert "seed" not in lac.base_of("70b", "capacity", "AGS-1I", 1)
    assert lac.base_of("70b", "capacity", "AGS-1I", 3)["seed"] == 3


def test_every_design_but_the_bf16_speed_chip_is_fp8():
    for size in lac.SIZES:
        for d, f in lac.DESIGNS[size].items():
            if d == "speed-bf16":
                assert not f.get("weights_fp8") and "weight_fmt" not in f
            else:
                assert f["weights_fp8"] is True and f["weight_fmt"] == "fp8"


def test_the_fp8_speed_chip_needs_fewer_chips_than_the_bf16_one():
    lac.um.register_mixes()
    fp8, _ = mh.build_cfg(lac.base_of("70b", "speed", "AGS-1I", 1))
    bf16, _ = mh.build_cfg(lac.base_of("70b", "speed-bf16", "AGS-1I", 1))
    assert fp8.devices_per_instance < bf16.devices_per_instance


def test_settle_and_next_n():
    assert lac.settle({1: True, 2: True, 4: False, 8: False}) == ("bracketed", 2, 4)
    assert lac.settle({1: True, 2: False, 4: True, 8: False, 16: False}) == ("bracketed", 4, 8)     # a stray miss at a small count
    assert lac.settle({1: True, 2: True}) == ("unbracketed", 2, None)
    assert lac.settle({1: False}) == ("no-pass", None, None)
    assert lac.next_n({1: True, 2: True, 4: True, 8: False}) == 6                                    # the midpoint of the gap
    assert lac.next_n({1: True, 128: True}) == 256                                                  # the top count meets: go up
    assert lac.next_n({1: True, 512: True}) == 1024
    assert lac.next_n({1: True, 1024: True}) is None                                                # the ceiling
    assert lac.next_n({1: True, 8: True, 9: False}) is None                                         # settled within 12.5%
    assert lac.next_n({1: False}) is None


def test_quantile():
    assert lac.quant([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert lac.quant([], 0.5) is None


def test_lp8_fp8_70b_seed1_is_the_same_job_as_inv28s():
    ags = load_cache(EX / "agentic_scenario_cache.jsonl")
    for scen in lac.SCEN:
        base = lac.base_of("70b", "lp8", scen, 1)
        assert any(job_id(cb.probe_job(base, n)) in ags for n in (10, 20, 40)), scen


def test_meets_deadline_only_for_unattended():
    rec = {"slo_attainment": 0.95, "success_rate": 1.0, "latency_p50": 130.0}
    assert lac.meets(rec, "AGS-1I", 100.0) and not lac.meets(rec, "AGS-1U", 100.0)
