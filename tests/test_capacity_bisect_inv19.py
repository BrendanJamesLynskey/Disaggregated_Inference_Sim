"""Brief INV-19 (2026-12-04): the opt-in bracketing capacity probe (`examples/capacity_bisect.py`), the opt-in `extrapolate=False`
scoring, and the proof that the default probe and score are bit-identical: `tests/fixtures/inv19_score_golden.json` holds SHA-256
digests of `memory_hierarchy.score` over every cached record of INV-08, INV-15 and INV-16 under three scoring variants, computed
on origin/main (f9478de) before the change; the INV-02 and INV-08 golden digests and the job identities of the earlier runs are
re-checked."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

EX = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EX))
import capacity_bisect as cb  # noqa: E402
import memory_hierarchy as mh  # noqa: E402
import model_churn as mc  # noqa: E402
import probe_audit as pa  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import job_id, load_cache  # noqa: E402
from test_bit_identical_inv02 import CASES, FIXTURE, digest  # noqa: E402
from test_bit_identical_inv08 import CASES8, FIXTURE8, digest8  # noqa: E402

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "inv19_score_golden.json").read_text())
VARIANTS = ({}, dict(u_max=0.5), dict(overlap=2.0, static_scale=0.5))


def score_digest(name: str, explicit: bool) -> dict:
    c = load_cache(EX / f"{name}_cache.jsonl")
    h, n = hashlib.sha256(), 0
    for jid in sorted(c):
        r = c[jid]
        if "error" in r:
            continue
        for kw in VARIANTS:
            s = mh.score(r, **kw, **({"extrapolate": True} if explicit else {}))
            h.update(json.dumps(s, sort_keys=True, default=repr).encode())
            n += 1
    return dict(records=n, sha256=h.hexdigest())


@pytest.mark.parametrize("name", sorted(GOLDEN))
@pytest.mark.parametrize("explicit", [False, True])
def test_score_of_every_earlier_cached_run_is_bit_identical(name, explicit):
    assert score_digest(name, explicit) == GOLDEN[name]


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_inv02_case_is_bit_identical(name):
    assert digest(name) == json.loads(FIXTURE.read_text())[name]


@pytest.mark.parametrize("name", sorted(CASES8))
def test_every_inv08_case_is_bit_identical(name):
    assert digest8(name) == json.loads(FIXTURE8.read_text())[name]


def test_earlier_job_identities_are_unchanged():
    for size, shape in (("70b", "dense-gqa"),):
        for design in sv.DESIGNS[size]:
            for kind in ("light", "probe", "low16", "low4"):
                for src in ({"preset": "agent"}, {"point": {"t": 0.6, "wait_ms": 123.0, "share": 0.3}}):
                    assert job_id(pa.job_for(("c", size, 0.6, 0.3), design, src, kind, 1)) == job_id(sv.job_for(size, design, src, kind))
                    srcs = {"preset": "agent"} if "preset" in src else {"point": dict(src["point"], seed=2)}
                    assert job_id(pa.job_for(("c", size, 0.6, 0.3), design, srcs, kind, 2)) == job_id(mc.job_for(shape, design, srcs, kind, None, 2))
    assert job_id(pa.cal_job("70b", 0.6, 2)) == job_id(mc.cal_job("dense-gqa", 0.6, 2))
    assert job_id(pa.cal_job("8b", 0.2, 1)) == job_id(sv.cal_job("8b", 0.2))


def test_the_probe_job_at_40_is_inv08s_own_and_the_low_probes_too():
    base = dict(model="llama3-70b", stack=mh.STACK, placement="hbm-4", sram_gib=0.0, kv="native", preset="agent")
    assert cb.probe_job(base, 40) == dict(base, rate=3.0, n=40, stage=4)
    for n in mh.LOW_PROBES:
        assert cb.probe_job(base, n) == dict(base, rate=3.0, n=n, stage=5)
    j = sv.job_for("70b", "capacity", {"preset": "agent"}, "probe")
    assert cb.probe_job({k: v for k, v in j.items() if k not in ("rate", "n", "stage")}, 40) == j


def rec(n: int, slo: float, conc: float | None = None) -> dict:
    """A fake probe record that scores: meets the target when slo >= 0.9."""
    return dict(job=dict(placement="hbm-4", sram_gib=0.0, n=n), n_ok=n, devices=6, dev_s_all=100.0 * n, slo_attainment=slo, success_rate=1.0,
                busy_frac=0.8, kv_peak_frac=0.5, concurrent_sessions=conc if conc is not None else 0.85 * n, latency_mean=500.0,
                dyn_j_ok=1000.0 * n, idle_w_total=600.0, tok_s_device=50.0, window="steady")


def fake(limit: int, log: list):
    """A monotone probe: the target is met up to ``limit`` sessions."""
    def run(job):
        log.append(job["n"])
        return rec(job["n"], 0.95 if job["n"] <= limit else 0.8)
    return run


@pytest.mark.parametrize("limit", [5, 17, 26, 39, 40, 41, 63, 100, 300])
def test_bracket_is_correct_and_has_a_measured_point_on_each_side(limit):
    log: list = []
    out = cb.bisect_capacity(fake(limit, log), {"placement": "hbm-4"})
    assert out["status"] == "bracketed"
    assert out["lo"] <= limit < out["hi"]
    assert out["hi"] - out["lo"] <= max(1, -(-cb.TOL * out["lo"] // 1))
    assert out["record"]["job"]["n"] == out["lo"]
    assert len(set(log)) == len(log) <= cb.MAX_RUNS          # no run is repeated
    assert log[0] == cb.N0


def test_no_count_meets_the_target():
    out = cb.bisect_capacity(fake(0, []), {})
    assert out["status"] == "no-pass" and out["lo"] is None and out["record"] is None and cb.measured_score(out) is None


def test_every_count_up_to_the_largest_meets_it_gives_a_lower_bound():
    out = cb.bisect_capacity(fake(10 ** 6, []), {})
    assert out["status"] == "unbracketed" and out["lo"] == cb.N_MAX and out["hi"] is None


def test_the_run_count_is_bounded():
    log: list = []
    cb.bisect_capacity(fake(33, log), {}, tol=0.0, max_runs=6)
    assert len(log) == 6


def test_measured_score_uses_the_sessions_in_progress_with_no_scale():
    out = cb.bisect_capacity(fake(30, []), {"placement": "hbm-4"})
    s = cb.measured_score(out)
    r = out["record"]
    assert s["scale"] == 1.0 and s["limit"] == "measured"
    assert s["sessions_per_chip"] == pytest.approx(r["concurrent_sessions"] / r["devices"])
    assert cb.measured_score(out)["usd_total"] < mh.score(r)["usd_total"]          # the old law scales capacity by 0.875 here (busy 0.8)


def test_extrapolate_false_changes_only_the_scale():
    r = rec(40, 0.95)
    a, b = mh.score(r), mh.score(r, extrapolate=False)
    assert a["scale"] == pytest.approx(0.7 / 0.8) and b["scale"] == 1.0
    assert a["usd_busy"] == b["usd_busy"] and a["price_per_hour"] == b["price_per_hour"]
    assert b["usd_capital"] == pytest.approx(a["usd_capital"] * a["scale"])


def test_a_missed_probe_in_the_bracket_search_is_not_scored():
    out = cb.bisect_capacity(fake(20, []), {})
    assert not cb.meets(rec(out["hi"], 0.8)) and cb.meets(out["record"])


def test_the_audit_cells_and_designs():
    assert [c[0] for c in pa.CELLS].count("70B `agent` preset") == 1
    assert pa.designs("70B `agent` preset") == ["capacity", "speed", "h100", "b200"]
    assert pa.designs("8B, t 0.2, 50% tool share") == ["capacity", "speed"]


def test_the_arrival_rate_scales_with_the_count_above_40_and_not_below():
    assert cb.probe_rate(40) == mh.PROBE_RATE == 3.0
    assert cb.probe_rate(16) == cb.probe_rate(4) == 3.0
    assert cb.probe_rate(160) == 12.0 and cb.probe_rate(640) == 48.0
    base = {"placement": "hbm-4"}
    assert cb.probe_job(base, 160) == dict(base, rate=12.0, n=160, stage=5)
