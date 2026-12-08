"""INV-52: the FP8 sizing of the SRAM-weights designs follows the simulator's own rules, and the BF16 sizing is unchanged."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "examples"))
sys.path.insert(0, str(HERE / "src"))
import inv52_sram_fp8 as s  # noqa: E402


def test_chips_a_copy():
    z = s.sizing()
    assert z["llama3-70b|bf16"]["speed"]["chips"] == 280 and z["llama3-70b|bf16"]["hybrid"]["chips"] == 160
    assert z["llama3-70b|fp8"]["speed"]["chips"] == 112 and z["llama3-70b|fp8"]["hybrid"]["chips"] == 80
    assert z["llama3-8b|fp8"]["speed"]["chips"] == 10 and z["llama3-8b|fp8"]["hybrid"]["chips"] == 10


def test_stage_plan_has_no_duplicates():
    for st in range(1, 7):
        t = s.stage_tasks(st)
        assert len({s.cm.task_key(*x) for x in t}) == len(t)
