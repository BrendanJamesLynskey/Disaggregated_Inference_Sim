"""Brief INV-20 (2026-12-05): the corrected crossover map (`examples/corrected_map.py`). No simulator code changed, so nothing needs a
bit-identical proof; these tests check the run plan, that a bracket replayed from the caches equals INV-19's, and the report's arithmetic."""

import json
import math
import sys
from pathlib import Path

EX = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EX))
import capacity_bisect as cb  # noqa: E402
import corrected_map as cm  # noqa: E402
import probe_audit as pa  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402


def test_cell_order_corners_first():
    cells = cm.cell_order("70b")
    assert len(cells) == 36 and len({c[0] for c in cells}) == 36
    first = [(c[2], c[3]) for c in cells[:6]]
    assert first == [(0.0, 0.02), (0.0, 0.9), (1.0, 0.02), (1.0, 0.9), (0.0, 0.5), (1.0, 0.5)]
    assert len(cm.cell_order("8b")) == 9


def test_task_plan():
    t = cm.tasks(["70b", "8b"])
    assert len(t) == 2 * (36 + 3) * 2 + 9 * 2          # two designs, two seeds, 36 cells and 3 presets at 70B; 9 cells at 8B, one seed
    assert len({cm.task_key(c, s, d) for c, s, d in t}) == len(t)


def test_replay_matches_inv19(tmp_path):
    """INV-19's 70B coding corner, seed 1, replayed from the caches (no simulation) gives INV-19's bracket."""
    cache = cm.make_cache()
    cell = next(c for c in cm.cell_order("70b") if c[2] == 0.0 and c[3] == 0.5)
    src = cm.src_of(cache, cell, 1)
    assert src is not None

    def run(job):
        return cache[cm.job_id(job)]
    res = cb.bisect_capacity(run, pa.base_of(cell, "capacity", src, 1))
    j = json.loads((EX / "probe_audit.json").read_text())
    c19 = next(c for c in j["cells"] if c["cell"] == "70B coding, 50% tool share")
    assert res["status"] == "bracketed"
    assert abs(res["record"]["concurrent_sessions"] - c19["seeds"]["1"]["capacity"]["new"]["in_progress"]) < 1e-9


def test_report_arithmetic():
    assert abs(cm.gmean([1.0, 4.0]) - 2.0) < 1e-12
    assert cm.cv([2.0, 2.0]) == 0.0 and cm.cv([1.0]) is None
    done = {cm.task_key(("c", "70b", 0.0, 0.1, None), 1, "capacity"): {"usd_per_task": 2.0},
            cm.task_key(("c", "70b", 0.0, 0.1, None), 1, "speed"): {"usd_per_task": 3.0}}
    assert cm.ratio_of(done, ("c", "70b", 0.0, 0.1, None), 1) == 1.5
    assert cm.ratio_of(done, ("c", "70b", 0.0, 0.1, None), 2) is None


def test_probe_rate_scales_above_40():
    assert cb.probe_rate(40) == 3.0 and math.isclose(cb.probe_rate(4000), 300.0)
