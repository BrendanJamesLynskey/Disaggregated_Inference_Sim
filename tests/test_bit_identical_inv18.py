"""Brief INV-18 (2026-12-04): with the new option off (``Parallel.pipeline`` "off", the default) every earlier simulator number is
unchanged and bit-identical: the INV-10 overlap path (``pp_microbatches`` above 1) included.

``inv18_golden.json`` holds digests of runs on commit 53c82e8 (before INV-18) by ``WRITE_GOLDEN=1 pytest
tests/test_bit_identical_inv18.py`` on that commit's source (stated here because the fixture is the claim): the INV-10 cases with
``pp_microbatches`` set (the path that INV-18's option sits next to) and the same cases with the per-stage option spelled out
as "off". The INV-02 (14), INV-08 (4) and INV-10 (5) fixtures are re-checked by their own test files, which this change leaves
intact, and the earlier trace files by ``test_reasoning_inv15.py``.
"""

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from disagg_sim.agent_metrics import summarise_tasks
from disagg_sim.metrics import summarise
from disagg_sim.sim import simulate
from test_bit_identical_inv10 import CASES10

FIXTURE18 = Path(__file__).parent / "fixtures" / "inv18_golden.json"
MB = {"sram_asic_8b_pp4": 4, "sram_asic_8b_pp8_mb2": 8, "sram_asic_70b_tp4_pp16_chunked": 16}


def digest18(name: str, mutate=None) -> str:
    cfg, reqs = CASES10[name]()
    cfg = replace(cfg, parallel=replace(cfg.parallel, pp_microbatches=MB[name]))
    if mutate:
        cfg = mutate(cfg)
    res = simulate(cfg, reqs)
    blob = {"requests": [[r.rid, r.arrival, r.prefill_start, r.first_token, r.decode_start, r.finish, r.tokens_out, list(r.itls)]
                         for r in reqs],
            "instances": [[i.name, i.busy, i.steps, i.compute_j, i.memory_j, i.batch_sum, i.comm_time, i.comm_j, i.stage_busy]
                          for i in res.instances],
            "summary": summarise(res), "tasks": summarise_tasks(res, seed=1)}
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=repr).encode()).hexdigest()


def test_write_or_skip():
    if os.environ.get("WRITE_GOLDEN") == "1":
        FIXTURE18.write_text(json.dumps({n: digest18(n) for n in MB}, indent=1, sort_keys=True) + "\n")
    assert FIXTURE18.exists()


@pytest.mark.parametrize("name", sorted(MB))
def test_overlap_cases_are_bit_identical(name):
    assert digest18(name) == json.loads(FIXTURE18.read_text())[name], f"{name}: INV-18 changed a number while off"


@pytest.mark.parametrize("name", sorted(MB))
def test_explicit_off_equals_omitted(name):
    """``pipeline="off"`` spelled out is the same run as the default."""
    def spell(cfg):
        return replace(cfg, parallel=replace(cfg.parallel, pipeline="off"))
    assert digest18(name, spell) == json.loads(FIXTURE18.read_text())[name]
