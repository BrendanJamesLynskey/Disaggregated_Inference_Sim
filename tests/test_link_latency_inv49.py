"""Brief INV-49 (2026-12-07): the evidenced link latency per ring step (``hardware.LINK_LATENCY_US``) is ordered low < middle < high for every class, ``link_at``
registers a copy and leaves the legacy presets (5 us on every NVLink entry) untouched, and a ring all-reduce on n chips pays 2 (n - 1) steps of it."""
import disagg_sim.hardware as hw


def test_levels_ordered_and_scale_up_values_pinned():
    for cls, v in hw.LINK_LATENCY_US.items():
        assert len(v) == 3 and v[0] < v[1] < v[2], cls
    assert hw.LINK_LATENCY_US["scale-up-switch"] == (0.17, 0.4, 1.8)     # the lab's scripts/links_arithmetic.py LINK_STEP_US carries the same table


def test_link_at_leaves_the_legacy_presets():
    before = {k: v.latency for k, v in hw.LINKS.items() if "@" not in k}
    key = hw.link_at("nvlink5", "middle")
    assert hw.LINKS[key].latency == 0.4e-6 and hw.LINKS[key].bandwidth == hw.LINKS["nvlink5"].bandwidth
    assert hw.link_at("nvlink5", "middle") == key
    assert {k: v.latency for k, v in hw.LINKS.items() if "@" not in k} == before
    assert hw.LINKS["nvlink5"].latency == 5e-6


def test_ring_all_reduce_pays_two_n_minus_one_steps():
    key = hw.link_at("nvlink5", "low")
    link = hw.LINKS[key]
    for n, steps in ((2, 2), (4, 6), (7, 12), (8, 14)):
        assert abs(2 * (n - 1) * link.latency - steps * 0.17e-6) < 1e-15
