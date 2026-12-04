"""A measured device model (brief INV-07, 2026-12-04): efficiency curves fitted to GPU microbenchmarks.

The default device model multiplies datasheet peaks by two constants (``flops_eff``, ``bw_eff``) that do not change with
the shape of the work. This module is the opt-in alternative: a ``FittedDevice`` holds curves fitted to measurements
(``Decoder_Architecture_Explorer/scripts/device_bench``: ``bench.py`` measures, ``fit.py`` fits and writes the JSON this
module reads) and ``Accelerator.fit`` carries it. With ``fit`` unset (every preset), no code path here runs and every
simulator number is bit-identical to before (``tests/test_bit_identical_inv07.py``).

Efficiency is a fraction of the datasheet peak. The functional forms are the ones ``fit.py`` fits:

* ``saturating``  e(x) = e_max x / (x + x_half). Also the latency-plus-bandwidth model: time = t0 + bytes / bw_max
  gives bw(x) = bw_max x / (x + bw_max t0).
* ``sat2``        e(x, y) = e_max x / (x + x_half) y / (y + y_half): matmul (x = M, y = N K) and decode attention
  (x = context per sequence, y = sequences).
* ``pwl``         piecewise-linear interpolation in log x between the measured knots, flat beyond the first and last.

How a step is timed when the device has a fit (``CostModel._fit_tc_tm``):

* compute time: step FLOPs over peak x matmul efficiency at M = tokens in the step, N = d_ff, K = d_model (the model's
  largest matmul; an assumption). The FP8 curve when the compute format is native FP8, else the BF16 curve.
* memory time: weight bytes at the streaming efficiency for that transfer size; KV bytes at the decode-attention
  efficiency (context per sequence, sequences) in a pure decode step, otherwise at the streaming efficiency.
* a step takes the larger of the two (the existing roofline), plus the fitted per-step overhead.
* energy: the fitted idle (loaded) power and the fitted joules per FLOP and per byte, for a measured fit; unchanged
  coefficients of the target preset for a projection.

Projection (``project``): the datasheet peaks, memory, board power limit and power coefficients of the TARGET preset
with the SOURCE device's measured curves. The assumption is that a GPU reaches the same fraction of its own peak at the
same shape (same M, N, K, transfer size and context). It is unmeasured for the target and is labelled in the device
name: "projected from H100 efficiencies". Where it is likely to be wrong: a part with a different ridge point moves the
shape at which a kernel stops being bound by launch and latency, and a new generation brings new kernels.

Not modelled with a fit (``CostModel`` raises): tensor / pipeline parallelism and the two-tier SRAM memory.
Prefill attention is timed at the matmul efficiency (its curve is fitted and reported, not applied).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

from .hardware import Accelerator, Link

SCHEMA = "device_fit_v1"


@dataclass(frozen=True)
class Curve:
    """One fitted efficiency (or, for the host link, bandwidth) curve. ``p`` is a tuple of numbers."""

    form: str                  # "saturating" | "sat2" | "pwl"
    p: tuple

    def __call__(self, x: float, y: float = 1.0) -> float:
        f = self.form
        if f == "saturating":
            e_max, x_half = self.p
            return e_max * x / (x + x_half) if x > 0 else 0.0
        if f == "sat2":
            e_max, x_half, y_half = self.p
            return e_max * x / (x + x_half) * y / (y + y_half) if x > 0 and y > 0 else 0.0
        if f == "pwl":
            pts = self.p
            if x <= pts[0][0]:
                return pts[0][1]
            if x >= pts[-1][0]:
                return pts[-1][1]
            lo, hi = 0, len(pts) - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if pts[mid][0] <= x:
                    lo = mid
                else:
                    hi = mid
            (x0, y0), (x1, y1) = pts[lo], pts[hi]
            u = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return y0 + (y1 - y0) * u
        raise ValueError(f"unknown curve form {f!r}")

    @staticmethod
    def from_dict(d: dict) -> "Curve":
        f, q = d["form"], d["params"]
        if f == "saturating":
            return Curve(f, (float(q["e_max"]), float(q["x_half"])))
        if f == "sat2":
            return Curve(f, (float(q["e_max"]), float(q["x_half"]), float(q["y_half"])))
        if f == "pwl":
            return Curve(f, tuple((float(a), float(b)) for a, b in zip(q["x"], q["y"])))
        raise ValueError(f"unknown curve form {f!r}")


@dataclass(frozen=True)
class FittedDevice:
    source_gpu: str            # the GPU name NVML reported when the curves were measured
    preset: str                # the simulator preset that GPU corresponds to ("h100")
    mem_stream: Curve          # fraction of peak bandwidth against bytes moved per kernel
    matmul_bf16: Curve         # fraction of peak BF16 FLOP/s against (M, N K)
    attn_decode: Curve         # fraction of peak bandwidth against (context per sequence, sequences)
    overhead_s: float          # per-step overhead, seconds
    idle_w: float              # idle power, nothing loaded
    loaded_idle_w: float       # idle power with the model resident
    pj_per_flop: float
    pj_per_byte: float
    host: tuple = ()           # ((key, Curve), ...): bytes/s against bytes, e.g. "h2d_pinned"
    mem_gather: Curve | None = None
    matmul_fp8: Curve | None = None
    attn_prefill: Curve | None = None
    synthetic: bool = False    # True for a fit made from the test generator's data: never a result
    projected_from: str | None = None

    def matmul_eff(self, m: float, n: float, k: float, fp8: bool = False) -> float:
        c = self.matmul_fp8 if (fp8 and self.matmul_fp8 is not None) else self.matmul_bf16
        return c(max(m, 1.0), n * k)

    @property
    def label(self) -> str:
        tail = ", SYNTHETIC data" if self.synthetic else ""
        if self.projected_from:
            return f"projected from {self.projected_from} efficiencies{tail}"
        return f"fitted to {self.source_gpu}{tail}"

    # -- apply to presets ---------------------------------------------------------------------------------
    def apply(self, preset: Accelerator) -> Accelerator:
        """``preset`` (the device that was measured) with the measured curves and the measured power coefficients."""
        return replace(preset, name=f"{preset.name} [{self.label}]", idle_w=self.loaded_idle_w,
                       pj_per_flop=self.pj_per_flop, pj_per_byte=self.pj_per_byte, fit=self)

    def project(self, target: Accelerator, source_label: str) -> Accelerator:
        """``target``'s datasheet peaks, memory, board limit and power coefficients with this device's curves."""
        fit = replace(self, projected_from=source_label)
        return replace(target, name=f"{target.name} [{fit.label}]", fit=fit)

    def host_link(self, base: Link, key: str = "h2d_pinned") -> Link:
        """``base`` with the measured host-link bandwidth and latency (pinned host to device by default). Valid only
        for a measured device: a projection keeps the target's own link. bw(x) = bw_max x / (x + x_half) is the
        time = latency + x / bandwidth model with bandwidth bw_max and latency x_half / bw_max."""
        c = dict(self.host).get(key)
        if c is None or c.form != "saturating" or self.projected_from:
            return base
        bw_max, x_half = c.p
        return replace(base, name=f"{base.name} (measured {key})", bandwidth=bw_max, latency=x_half / bw_max)

    # -- load -----------------------------------------------------------------------------------------------
    @staticmethod
    def from_dict(d: dict) -> "FittedDevice":
        if d.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} file (schema {d.get('schema')!r})")
        cv, pw = d["curves"], d["power"]
        opt = lambda k: Curve.from_dict(cv[k]) if cv.get(k) else None
        host = tuple((k[len("host_"):], Curve.from_dict(v)) for k, v in sorted(cv.items()) if k.startswith("host_"))
        return FittedDevice(
            source_gpu=d["gpu"], preset=d["preset"], mem_stream=Curve.from_dict(cv["mem_stream"]),
            matmul_bf16=Curve.from_dict(cv["matmul_bf16"]), attn_decode=Curve.from_dict(cv["attn_decode"]),
            overhead_s=float(d["overhead"]["step_s"]), idle_w=float(pw["idle_w"]),
            loaded_idle_w=float(pw["loaded_idle_w"]), pj_per_flop=float(pw["pj_per_flop"]),
            pj_per_byte=float(pw["pj_per_byte"]), host=host, mem_gather=opt("mem_gather"),
            matmul_fp8=opt("matmul_fp8"), attn_prefill=opt("attn_prefill"),
            synthetic=bool(d.get("fit", {}).get("synthetic", False)))


def load_fit(path: str | Path) -> FittedDevice:
    return FittedDevice.from_dict(json.loads(Path(path).read_text()))


def effective_step_overhead(device: Accelerator, default: float) -> float:
    """The per-step overhead a pool uses: the fitted one when the device has a fit, else ``default``."""
    return device.fit.overhead_s if device.fit is not None else default


def predict_decode_steps(fit: FittedDevice, queries: list[dict]) -> list[float]:
    """Decode-step time (seconds, overhead included) the model predicts for each query {"model", "batch", "ctx"}: ``batch``
    sequences of ``ctx`` cached tokens on the fit's own preset. ``fit.py`` uses it to compare with the engine's
    measured step time; it is a check of the whole model, not an input to the fit."""
    from .hardware import DEVICE_PRESETS, MODELS, CostModel
    dev = fit.apply(DEVICE_PRESETS[fit.preset])
    out = []
    for q in queries:
        cm = CostModel(MODELS[q["model"]], dev, 1, fit.overhead_s)
        out.append(cm.decode_sum(q["batch"] * q["ctx"], q["batch"]).time)
    return out


def preset_peaks(name: str) -> dict:
    """A preset's datasheet peaks, as ``fit.py`` needs them to turn measured rates into efficiencies."""
    from .hardware import DEVICE_PRESETS
    d = DEVICE_PRESETS[name]
    return {"peak_flops": d.peak_flops, "mem_bw": d.mem_bw, "mem_capacity": d.mem_capacity, "tdp_w": d.tdp_w,
            "fp8_speedup": d.format_speedup("fp8")}


def main(argv=None) -> None:
    """``python -m disagg_sim.fitted predict FIT.json QUERIES.json``: predicted decode-step times, as JSON.
    ``python -m disagg_sim.fitted preset NAME``: the preset's datasheet peaks, as JSON."""
    import sys
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) == 3 and a[0] == "predict":
        print(json.dumps(predict_decode_steps(load_fit(a[1]), json.loads(Path(a[2]).read_text()))))
    elif len(a) == 2 and a[0] == "preset":
        print(json.dumps(preset_peaks(a[1])))
    else:
        raise SystemExit(main.__doc__)


if __name__ == "__main__":
    main()
