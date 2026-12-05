"""Brief INV-16 (2026-12-04): the KV-per-token option (`ModelSpec.kv_scale`), the two new model shapes, and the proof that with the
option off (1.0, the default) every earlier simulator number is unchanged and bit-identical: the 14 digests of inv02_golden.json, the
four of inv08_golden.json, the earlier trace files, the preset registry, and the job identities of INV-15's cached runs (a job without
`kv_scale` or `seed` is the job INV-15 cached, so the cache still answers it)."""

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
import memory_hierarchy as mh  # noqa: E402
import model_churn as mc  # noqa: E402
import speed_vs_capacity as sv  # noqa: E402
from agentic import SEED, job_id  # noqa: E402
from disagg_sim.hardware import LLAMA3_8B, LLAMA3_70B, MODELS  # noqa: E402
from disagg_sim.metrics import summarise  # noqa: E402
from disagg_sim.sim import SimConfig, simulate  # noqa: E402
from disagg_sim.workload import AGENT_WORKLOADS, DATA  # noqa: E402
from test_bit_identical_inv02 import CASES, FIXTURE, digest  # noqa: E402
from test_bit_identical_inv08 import CASES8, FIXTURE8, digest8  # noqa: E402

SHA = {"agent_trace_realistic.jsonl": "267d7902eced3bc39fbac073e9e2f2c0b6ae37296dcf4c738f894404abb89412",
       "agent_trace_measured.jsonl": "227842f9d1e1c8c0fc0462af103b2e21a45b252689e5919f8237ceda01538c56"}


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_inv02_case_is_bit_identical_with_kv_scale_added(name):
    assert digest(name) == json.loads(FIXTURE.read_text())[name]


@pytest.mark.parametrize("name", sorted(CASES8))
def test_every_inv08_case_is_bit_identical_with_kv_scale_added(name):
    assert digest8(name) == json.loads(FIXTURE8.read_text())[name]


@pytest.mark.parametrize("fname", sorted(SHA))
def test_earlier_trace_files_are_byte_identical(fname):
    assert hashlib.sha256((DATA / fname).read_bytes()).hexdigest() == SHA[fname]


def test_registry_and_default_are_unchanged():
    assert list(AGENT_WORKLOADS)[:3] == ["agent", "agent-measured", "agent-public"]   # INV-24 appended three presets
    assert LLAMA3_70B.kv_scale == 1.0 and LLAMA3_70B.kv_bytes_per_token == 2 * 80 * 8 * 128 * 2.0
    assert SEED == 1


def test_explicit_one_is_the_same_run_as_the_default():
    w = AGENT_WORKLOADS["agent-measured"]

    def run(m):
        cfg = SimConfig(model=m, device=mh.make_device("hbm-4", 0.0), devices_per_instance=3, mode="colocated", n_colocated=2,
                        kv_policy="paged", ttft_slo=w.ttft_slo, tpot_slo=w.tpot_slo)
        return json.dumps(summarise(simulate(cfg, w.generate(0.1, 4, seed=1))), sort_keys=True, default=repr)
    assert run(LLAMA3_70B) == run(replace(LLAMA3_70B, kv_scale=1.0))


def test_inv15_jobs_keep_their_identity_so_the_cache_still_answers_them():
    for design, d in sv.DESIGNS["70b"].items():
        for kind in ("light", "probe", "low16"):
            for src in ({"preset": "agent"}, {"point": {"t": 0.6, "wait_ms": 123.0, "share": 0.3}}):
                assert job_id(mc.job_for("dense-gqa", design, src, kind)) == job_id(sv.job_for("70b", design, src, kind))


def test_scale_multiplies_kv_per_token_and_everything_built_from_it():
    half = replace(LLAMA3_70B, kv_scale=0.5)
    assert half.kv_bytes_per_token == LLAMA3_70B.kv_bytes_per_token / 2
    assert half.handoff_bytes(1000) == LLAMA3_70B.handoff_bytes(1000) / 2
    with pytest.raises(ValueError):
        replace(LLAMA3_70B, kv_scale=0.0)


def test_smaller_kv_holds_more_tokens_in_the_same_memory():
    from disagg_sim.hardware import CostModel
    dev = mh.make_device("hbm-4", 0.0)
    a = CostModel(LLAMA3_70B, dev, 3).kv_capacity_tokens
    b = CostModel(replace(LLAMA3_70B, kv_scale=0.25), dev, 3).kv_capacity_tokens
    assert b == pytest.approx(4 * a, abs=1)


def test_shape_arithmetic_matches_the_published_configs():
    got = {s: mc.model_of(s).kv_bytes_per_token for s in mc.SHAPES}
    assert got["dense-gqa"] == 2 * 80 * 8 * 128 * 2          # 327,680 B (BF16)
    assert got["mla"] == 80 * 576 * 2                        # 92,160 B: 512 latent + 64 rotary values per layer
    assert got["moe-gqa"] == 2 * 56 * 8 * 128 * 2            # 229,376 B
    assert got["moe-mla"] == pytest.approx(61 * 576 * 2)     # 70,272 B
    assert MODELS["mixtral-8x22b"].params == pytest.approx(140.6e9, rel=0.005)     # 141B parameters (mistral.ai)
    assert MODELS["deepseek-v3-shape"].params == pytest.approx(704e9, rel=0.01)    # 671B real; +5% from all-MoE layers


def test_hybrid_scale_is_the_trace_weighted_average_of_the_window_pattern():
    L, g, W = 80, 80 / mc.GEMMA_PATTERN, mc.GEMMA_WINDOW
    num = den = 0.0
    for t in AGENT_WORKLOADS["agent"].tasks():
        for s in t["steps"]:
            c = s["prefix_reused_tokens"] + s["new_input_tokens"] + s["output_tokens"] // 2
            num += g * c + (L - g) * min(c, W)
            den += c * L
    assert mc.SHAPES["hybrid-window"]["kv_scale"] == pytest.approx(num / den, abs=0.005)


def test_speed_design_fit_and_pipeline_depth():
    assert mc.chips_of("dense-gqa") == (7, 40)             # INV-15's hard-coded pp_mb = 40
    assert mc.chips_of("moe-gqa") is not None
    assert mc.chips_of("moe-mla") is None                  # 704 GB of FP8 weights over 1 GiB chips: over 640 chips


def test_seed_key_is_honoured_and_absent_means_seed_one():
    a = mc.job_for("dense-gqa", "capacity", {"preset": "agent"}, "light")
    b = mc.job_for("dense-gqa", "capacity", {"preset": "agent"}, "light", seed=2)
    assert "seed" not in a and b["seed"] == 2
    ra, rb = mh.measure(dict(a, n=4)), mh.measure(dict(b, n=4))
    assert ra["latency_p50"] != rb["latency_p50"]
    assert mh.measure(dict(a, n=4, seed=1))["latency_p50"] == ra["latency_p50"]


def test_build_cfg_finds_the_shapes_outside_the_inv08_screen():
    for model in ("mixtral-8x22b", "deepseek-v3-shape"):
        cfg, info = mh.build_cfg(dict(model=model, placement="hbm-4", sram_gib=0.0, kv="native", preset="agent", stack=mh.STACK))
        assert cfg.model.name.startswith(("Mixtral-8x22B", "DeepSeek-V3"))
    assert list(mh.MODELS) == ["llama3-8b", "llama3-70b", "mixtral-8x7b"]      # the INV-08 screen's own list is unchanged
