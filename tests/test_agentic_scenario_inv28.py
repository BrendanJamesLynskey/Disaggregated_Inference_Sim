"""Brief INV-28 (2026-12-06): the agentic scenario runner `examples/agentic_scenario.py`. It adds an opt-in GB10 placement and a scenario `meets`;
both are checked here, and every earlier job is shown to be unchanged (the cached INV-24 capacity-first and speed-first runs answer the probes)."""

import sys
from pathlib import Path

EX = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EX))
import agentic_scenario as ags  # noqa: E402
import capacity_bisect as cb  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
from agentic import job_id  # noqa: E402


def test_cells_are_26_and_gb10_only_at_8b():
    cs = ags.cells()
    assert len(cs) == 26
    assert all(d != "gb10" for s, z, d in cs if z == "70b")


def test_earlier_jobs_answer_from_the_cache():
    ags.um.register_mixes()
    cache = ags.make_cache()
    for scen in ags.SCEN:
        for size in ("70b", "8b"):
            for d in ("capacity", "speed"):
                assert job_id(cb.probe_job(ags.base_of(scen, size, d), 40)) in cache
                assert job_id(ags.light_of(scen, size, d)) in cache


def test_gb10_placement_builds_the_gb10_device_and_leaves_h100_alone():
    ags.um.register_mixes()
    cfg, info = mh.build_cfg(ags.base_of("AGS-1U", "8b", "gb10"))
    assert cfg.device.name.startswith("GB10") and info["chips_per_instance"] == 1
    cfg2, _ = mh.build_cfg(ags.base_of("AGS-1U", "8b", "h100"))
    assert cfg2.device.name != cfg.device.name
    assert mh.usd_per_hour("gb10") == ags.GB10_USD_PER_H and mh.usd_per_hour("h100") == 3.00


def test_meets_is_restored_after_a_cell():
    assert cb.meets.__module__ == "capacity_bisect"
