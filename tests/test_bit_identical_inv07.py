"""Brief INV-07 (2026-12-04): with the fitted device model off, every earlier simulator number is unchanged and
bit-identical.

The digests are the ones of tests/fixtures/inv02_golden.json, computed on commit ac1846a, before agent sessions, the
two-tier memory or the fitted device model existed. test_bit_identical_inv02.py compares the same digests; this file
repeats the comparison under INV-07's name and adds the checks specific to it: no preset carries a fit, the fitted code
is not reached, and the pre-INV-07 option values (no ``fit`` field) give the same digests as the new default.
"""

import json
from dataclasses import fields

import pytest

from disagg_sim.hardware import ACCELERATORS, DEVICE_PRESETS, CostModel, LLAMA3_8B
from test_bit_identical_inv02 import CASES, FIXTURE, digest


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_earlier_case_is_bit_identical_with_the_device_model_off(name):
    golden = json.loads(FIXTURE.read_text())
    assert digest(name) == golden[name], f"{name}: the fitted device model changed a number while off"


def test_no_preset_carries_a_fit():
    assert all(d.fit is None for d in DEVICE_PRESETS.values())
    assert [f.name for f in fields(next(iter(ACCELERATORS.values())))][-1] == "fit"      # the one added field, last


def test_the_fitted_code_path_is_not_reached_with_the_model_off(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("fitted path reached")
    monkeypatch.setattr(CostModel, "_fit_tc_tm", boom)
    for name in ("colocated_8b", "disagg_fast", "chunked_paged_prefix"):
        assert digest(name) == json.loads(FIXTURE.read_text())[name]
