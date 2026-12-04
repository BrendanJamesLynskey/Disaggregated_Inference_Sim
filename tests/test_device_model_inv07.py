"""Brief INV-07 (2026-12-04): the opt-in fitted device model. Synthetic curves only (tests/fixtures/
device_fit_synthetic_h100.json: round numbers written by hand, flagged "synthetic": nothing in it was measured).

Checks: the step time of a fitted device against a hand computation at four points (decode, prefill, mixed, fp8); the
projection onto another preset; the command-line options; and the refusals. The bit-identical proof with the model off
is in test_bit_identical_inv07.py.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from disagg_sim import cli
from disagg_sim.fitted import Curve, FittedDevice, load_fit
from disagg_sim.hardware import B200, H100_SXM, LINKS, LLAMA3_8B, TB, CostModel, Parallel
from disagg_sim.sim import SimConfig, simulate
from disagg_sim.workload import LengthDist, poisson_workload

FIX = Path(__file__).parent / "fixtures" / "device_fit_synthetic_h100.json"
M = LLAMA3_8B


@pytest.fixture(scope="module")
def fit():
    return load_fit(FIX)


def sat(e, h, x):
    return e * x / (x + h)


def sat2(e, a, b, x, y):
    return e * x / (x + a) * y / (y + b)


def hand_step(flops, wb, kvb, tokens, seqs, device, fp8=False):
    """The roofline time of a fitted step, written out from the documented formulas (no library call)."""
    eff_c = sat2(0.6, 128, 1e6, tokens, M.d_ff * M.d_model) if fp8 else sat2(0.75, 64, 1e6, tokens, M.d_ff * M.d_model)
    tc = flops / (device.peak_flops * eff_c * (2.0 if fp8 else 1.0))
    tm = wb / (device.mem_bw * sat(0.9, 2e6, wb))
    if kvb:
        if tokens == seqs:
            ctx = kvb / M.kv_bytes_per_token / seqs
            tm += kvb / (device.mem_bw * sat2(0.8, 256, 4, ctx, seqs))
        else:
            tm += kvb / (device.mem_bw * sat(0.9, 2e6, kvb))
    return max(tc, tm) + 0.0004


def test_fixture_loads_and_is_flagged_synthetic(fit):
    assert fit.synthetic and fit.preset == "h100" and fit.overhead_s == 0.0004
    assert "SYNTHETIC" in fit.label and dict(fit.host)["h2d_pinned"].p == (25e9, 1e5)


def test_decode_step_matches_hand_computation(fit):
    dev = fit.apply(H100_SXM)
    cm = CostModel(M, dev, 1, fit.overhead_s)
    for batch, ctx in [(1, 512), (16, 16 * 2048), (128, 128 * 4096)]:
        flops = 2 * M.matmul_params * batch + 4 * M.n_layers * M.d_model * (ctx + batch)
        wb = M.weight_bytes_read(batch)
        kvb = (ctx + batch) * M.kv_bytes_per_token
        want = hand_step(flops, wb, kvb, batch, batch, H100_SXM)
        assert cm.decode_sum(ctx, batch).time == pytest.approx(want, rel=1e-12)


def test_prefill_and_mixed_step_match_hand_computation(fit):
    dev = fit.apply(H100_SXM)
    cm = CostModel(M, dev, 1, fit.overhead_s)
    prompts = [1500, 700]
    tokens = sum(prompts)
    flops = 2 * M.matmul_params * tokens + sum(2 * M.n_layers * M.d_model * s * (s + 1) for s in prompts)
    wb = M.weight_bytes_read(tokens)
    want = hand_step(flops, wb, tokens * M.kv_bytes_per_token, tokens, len(prompts), H100_SXM)
    assert cm.prefill(prompts).time == pytest.approx(want, rel=1e-12)
    # mixed: 8 decode rows over 8 x 1000 cached tokens plus one 512-token chunk after 1024 cached tokens
    ctx, batch, chunk = 8000, 8, (1024, 512, True)
    flops = 2 * M.matmul_params * batch + 4 * M.n_layers * M.d_model * (ctx + batch)
    flops += 2 * M.matmul_params * 512 + 2 * M.n_layers * M.d_model * 512 * (2 * 1024 + 512 + 1)
    tokens, kv = batch + 512, ctx + batch + 1024 + 512
    want = hand_step(flops, M.weight_bytes_read(tokens), kv * M.kv_bytes_per_token, tokens, batch + 1, H100_SXM)
    assert cm.step_mixed(ctx, batch, [chunk]).time == pytest.approx(want, rel=1e-12)


def test_fp8_compute_uses_the_fp8_curve(fit):
    dev = fit.apply(H100_SXM)
    cm = CostModel(M, dev, 1, fit.overhead_s, compute_speedup=2.0)
    prompts = [4096]
    flops = 2 * M.matmul_params * 4096 + 2 * M.n_layers * M.d_model * 4096 * 4097
    wb = M.weight_bytes_read(4096)
    want = hand_step(flops, wb, 4096 * M.kv_bytes_per_token, 4096, 1, H100_SXM, fp8=True)
    assert cm.prefill(prompts).time == pytest.approx(want, rel=1e-12)


def test_measured_power_replaces_the_coefficients(fit):
    dev = fit.apply(H100_SXM)
    assert (dev.idle_w, dev.pj_per_flop, dev.pj_per_byte) == (95.0, 0.7, 55.0)
    assert dev.peak_flops == H100_SXM.peak_flops and dev.mem_bw == H100_SXM.mem_bw and dev.tdp_w == H100_SXM.tdp_w
    cost = CostModel(M, dev, 1, fit.overhead_s).decode_sum(4096, 4)
    assert cost.compute_j == pytest.approx(cost.flops * 0.7e-12) and cost.memory_j == pytest.approx(cost.bytes * 55e-12)


def test_projection_takes_target_peaks_and_power_with_source_curves(fit):
    proj = fit.project(B200, "H100")
    assert "projected from H100 efficiencies" in proj.name and proj.name.startswith("B200")
    for f in ("peak_flops", "mem_bw", "mem_capacity", "tdp_w", "idle_w", "pj_per_flop", "pj_per_byte", "native_formats"):
        assert getattr(proj, f) == getattr(B200, f), f                 # the target's datasheet and power, untouched
    assert proj.fit.mem_stream == fit.mem_stream and proj.fit.matmul_bf16 == fit.matmul_bf16
    assert proj.fit.projected_from == "H100"
    cm = CostModel(M, proj, 1, fit.overhead_s)
    batch, ctx = 32, 32 * 3000
    flops = 2 * M.matmul_params * batch + 4 * M.n_layers * M.d_model * (ctx + batch)
    want = hand_step(flops, M.weight_bytes_read(batch), (ctx + batch) * M.kv_bytes_per_token, batch, batch, B200)
    assert cm.decode_sum(ctx, batch).time == pytest.approx(want, rel=1e-12)
    # the projection is not a pass-through of the datasheet ratio: a memory-bound decode step on B200 is faster than on
    # H100 by about the bandwidth ratio (8 / 3.35), not exactly
    h = CostModel(M, fit.apply(H100_SXM), 1, fit.overhead_s).decode_sum(ctx, batch).time
    assert cm.decode_sum(ctx, batch).time < h


def test_projection_keeps_the_target_host_link(fit):
    base = LINKS["pcie5"]
    assert fit.project(B200, "H100").fit.host_link(base) is base
    measured = fit.host_link(base)
    assert measured.bandwidth == 25e9 and measured.latency == pytest.approx(1e5 / 25e9)


def test_a_fitted_device_refuses_parallelism_and_sram(fit):
    dev = fit.apply(H100_SXM)
    with pytest.raises(ValueError, match="fitted device model"):
        CostModel(M, dev, 2, parallel=Parallel(tp=2))
    from disagg_sim.hardware import SRAM_ASIC
    with pytest.raises(ValueError, match="fitted device model"):
        CostModel(M, fit.project(SRAM_ASIC, "H100"), 1)


def test_wrong_schema_is_rejected(tmp_path):
    bad = tmp_path / "x.json"
    bad.write_text(json.dumps({"schema": "something_else"}))
    with pytest.raises(ValueError, match="device_fit_v1"):
        load_fit(bad)


def test_curve_forms():
    assert Curve("saturating", (0.9, 10.0))(10.0) == pytest.approx(0.45)
    assert Curve("sat2", (1.0, 1.0, 1.0))(1.0, 1.0) == pytest.approx(0.25)
    c = Curve("pwl", ((1.0, 0.0), (100.0, 1.0)))
    assert c(0.5) == 0.0 and c(1000.0) == 1.0 and c(10.0) == pytest.approx(0.5)


# ------------------------------------------------------------------------------------------------ command line
def _args(*extra):
    return cli.build_parser().parse_args(["--model", "llama3-8b", "--devices-per-instance", "1", "--mode", "colocated",
                                          "--prefill", "1", "--decode", "0", *extra])


def test_cli_fitted_applies_to_the_fitted_preset():
    cfg = cli.config_from_args(_args("--device", "h100", "--device-model", f"fitted:{FIX}"))
    assert cfg.device.fit is not None and "fitted to SYNTHETIC" in cfg.device.name
    assert cfg.host_link.bandwidth == 25e9


def test_cli_project_sets_the_device_and_labels_it():
    cfg = cli.config_from_args(_args("--device-model", f"fitted:{FIX}", "--project", "b200"))
    assert "projected from H100 efficiencies" in cfg.device.name and cfg.device.peak_flops == B200.peak_flops
    assert cfg.host_link == LINKS["pcie5"]


def test_cli_refuses_a_fit_no_pool_uses_and_a_bare_project():
    with pytest.raises(SystemExit, match="no pool uses"):
        cli.config_from_args(_args("--device", "a100", "--device-model", f"fitted:{FIX}"))
    with pytest.raises(SystemExit, match="needs --device-model"):
        cli.config_from_args(_args("--project", "b200"))
    with pytest.raises(SystemExit, match="fitted:FILE"):
        cli.config_from_args(_args("--device-model", "csv:x"))


def test_cli_without_the_option_is_the_plain_preset():
    cfg = cli.config_from_args(_args("--device", "h100"))
    assert cfg.device is H100_SXM and cfg.device.fit is None and cfg.host_link is LINKS["pcie5"]


def test_whole_run_with_a_fitted_device_completes_and_uses_the_fitted_overhead(fit):
    wl = lambda: poisson_workload(2.0, 40, LengthDist(800, 0.3), LengthDist(48, 0.3), seed=3)
    base = SimConfig(mode="colocated", model=M, devices_per_instance=1, n_colocated=1)
    r0 = simulate(base, wl())
    r1 = simulate(replace(base, device=fit.apply(H100_SXM)), wl())
    # the fitted run is a different model, so the numbers differ; both finish every request
    assert all(r.finish is not None for r in r1.requests) and all(r.finish is not None for r in r0.requests)
    assert r1.instances[0].cost.step_overhead == fit.overhead_s != r0.instances[0].cost.step_overhead
    assert r1.instances[0].cost.idle_w == 95.0
    fast = simulate(replace(base, device=fit.apply(H100_SXM), fast_forward=True), wl())
    assert all(r.finish is not None for r in fast.requests)


def test_report_names_the_device_model_only_when_it_is_on(capsys):
    cli.main(["--mode", "colocated", "--model", "llama3-8b", "--devices-per-instance", "1", "--prefill", "1", "--decode", "0",
              "--requests", "20", "--rate", "2", "--json", "--device-model", f"fitted:{FIX}", "--project", "b200"])
    m = json.loads(capsys.readouterr().out)
    assert "projected from H100 efficiencies" in m["device_model"]["decode"] and "SYNTHETIC" in m["device_model"]["decode"]
    from disagg_sim.metrics import format_report
    assert "device model" in format_report(m)
    cli.main(["--mode", "colocated", "--model", "llama3-8b", "--devices-per-instance", "1", "--prefill", "1", "--decode", "0",
              "--requests", "20", "--rate", "2", "--json"])
    assert "device_model" not in json.loads(capsys.readouterr().out)
