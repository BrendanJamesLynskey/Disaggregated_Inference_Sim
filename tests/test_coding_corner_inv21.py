"""Brief INV-21 (2026-12-05): the coding corner under the per-stage pipeline model and other model shapes (`examples/coding_corner.py`).
No simulator code changed; these tests check the run plan, that a shape the speed-first design cannot hold is recorded and not simulated,
and that the report keeps every record."""

import json
import sys
from pathlib import Path

EX = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EX))
import coding_corner as cc  # noqa: E402
import corrected_map as cm  # noqa: E402


def test_plan():
    st = cc.stage_tasks()
    assert len(st) == 24 and len(set(st)) == 24
    assert st[0] == (0.0, 0.02, 1) and all(t == 0.0 for t, _, _ in st[:12]), "coding shape before 99 to 1"
    sh = cc.shape_tasks()
    assert len(sh) == 24 and len(set(sh)) == 24


def test_stage_key_matches_inv20():
    cell = cc.cell_of(0.0, 0.10)
    assert cell[0] == "70B shape t=0, 10% tool share"
    assert cm.task_key(cell, 1, "speed", True) == "70B shape t=0, 10% tool share|1|speed|stages"


def test_unfitted_shape_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "SHAPE_BRACKETS", tmp_path / "s.jsonl")
    r = cc.run_shape_task(("moe-mla", 0.0, 0.02, "speed", False))
    assert r["status"] == "not_fitted" and "640" in r["note"]


def test_report_keeps_records():
    out = json.loads((EX / "coding_corner.json").read_text())
    assert len(out["stages"]) == 24 and len(out["shapes"]) == 24 and len(out["ladder"]) == 5
    assert all(r["status"] == "bracketed" for r in out["ladder"])
