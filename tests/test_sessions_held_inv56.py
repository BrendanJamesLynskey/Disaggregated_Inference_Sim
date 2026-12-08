"""Brief INV-56 (2026-12-08): the opt-in job key `host_bw_scale` of `examples/memory_hierarchy.py` scales the host link of a parked-KV design and nothing else;
absent, every earlier job builds the same configuration. The capacity-first FP8 job of INV-51/52 carries an 8-bit KV cache (the stack's `kv_format`)."""

import sys
from pathlib import Path

EX = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EX))
import memory_hierarchy as mh  # noqa: E402

JOB = dict(model="llama3-70b", stack=mh.STACK, placement="hbm-4", sram_gib=0.0, kv="park-host", tp_force=3, weights_fp8=True, weight_fmt="fp8",
           point={"t": 0.0, "wait_ms": 47.307, "share": 0.02}, preset="agent", rate=0.1, n=12, stage=1)


def test_absent_key_leaves_the_host_link_as_before():
    cfg, _ = mh.build_cfg(JOB)
    assert cfg.host_link.bandwidth == 3 * mh.HOST_LINK.bandwidth
    assert mh.build_cfg(dict(JOB, host_bw_scale=None))[0].host_link == cfg.host_link


def test_scale_multiplies_only_the_bandwidth():
    base, _ = mh.build_cfg(JOB)
    for s in (0.25, 4.0):
        cfg, _ = mh.build_cfg(dict(JOB, host_bw_scale=s))
        assert cfg.host_link.bandwidth == base.host_link.bandwidth * s
        assert (cfg.host_link.latency, cfg.host_link.pj_per_bit) == (base.host_link.latency, base.host_link.pj_per_bit)


def test_native_job_ignores_the_key():
    nat = dict(JOB, kv="native")
    assert mh.build_cfg(dict(nat, host_bw_scale=4.0))[0].host_link == mh.build_cfg(nat)[0].host_link


def test_capacity_first_fp8_job_has_an_8_bit_kv_cache():
    cfg, _ = mh.build_cfg(JOB)
    assert (cfg.kv_format, cfg.weight_format) == ("fp8", "fp8")
