"""The SimPy discrete-event model of a prefill/decode-disaggregated server.

Topology (``mode="disagg"``)::

    arrivals ─► router ─► prefill[0..P) ─► KV link (C channels) ─► router ─► decode[0..D) ─► done
                              │                                                │
                         TTFT stamped here                          one token per step

``mode="colocated"`` replaces the two pools with N instances that do both
jobs, vLLM-v0 style: a waiting prefill pre-empts the next decode step, which
is exactly the interference that disaggregation exists to remove.

Each instance is one SimPy process that loops "form a batch → ask the cost
model how long the step takes → ``yield env.timeout(step)`` → retire tokens".
The KV link is a ``simpy.Resource`` whose capacity is the number of channels.

Added 2026-10-06 (brief 20A1), all off by default (``SimConfig.scheduled``): colocated batching
policies (prefill-priority as before, decode-priority, Sarathi-Serve chunked prefill with a token
budget), KV memory policies (whole-sequence reservation as before, or the over-reservations vLLM
compares against, or paged blocks with preemption by recompute or swap to host memory) and prefix
caching (an LRU cache of shared prompt segments). They run in ``ScheduledInstance``; with every lever
off, ``ColocatedInstance`` runs exactly as before.

Added 2026-10-06 (brief 20A2), all off by default: the same levers in disaggregated pools (a prefill pool with
prefix caching and chunking, ``ScheduledPrefillInstance``; a decode pool with paged KV and preemption,
``ScheduledDecodeInstance``, which pulls each hand-off only once it has the blocks for it); speculative decoding in
every scheduled instance; and the cost-model levers of ``hardware.py`` (tensor / pipeline / expert parallelism,
weight and KV formats), which every instance type prices.
"""

from __future__ import annotations

import bisect
import heapq
from collections import deque
from dataclasses import replace
from dataclasses import dataclass, field

import simpy

from .fitted import effective_step_overhead
from .hostcpu import HostCpu, HostStats
from .hardware import (H100_SXM, LINKS, LLAMA3_70B, MODELS, QUANT_FORMATS, Accelerator, CostModel, KVCompression,
                       LeverStepCost, Link, ModelSpec, Parallel, StepCost)
from .speculative import Speculative, draw_accepted, draw_accepted_lookup, lookup_rates, seed_state
from .trace import Tracer
from .workload import Request


@dataclass
class SimConfig:
    model: ModelSpec = LLAMA3_70B
    device: Accelerator = H100_SXM
    devices_per_instance: int = 4
    mode: str = "disagg"               # "disagg" | "colocated"
    n_prefill: int = 1
    n_decode: int = 1
    n_colocated: int = 2
    link: Link = LINKS["ib-ndr"]
    max_prefill_tokens: int = 8192     # token budget of one prefill step
    max_decode_batch: int = 256
    step_overhead: float = 0.5e-3
    ttft_slo: float = 1.0              # seconds
    tpot_slo: float = 0.025            # seconds per token
    warmup_frac: float = 0.1           # fraction of earliest requests excluded from latency stats
    sample_dt: float = 0.05            # time-series sampling period, seconds
    trace: bool = False                # record a Chrome/Perfetto trace
    fast_forward: bool = False         # exact accelerated decode path (FastDecodeInstance)
    power_cap_w: float | None = None   # per-device power cap (W); steps throttle to respect it
    prefill_power_cap_w: float | None = None   # overrides power_cap_w for the prefill pool
    decode_power_cap_w: float | None = None    # overrides power_cap_w for the decode pool
    dvfs: bool = False                 # lower compute clocks on memory-bound steps
    # Heterogeneous pools (Splitwise-style): None means "use device / devices_per_instance",
    # so every existing configuration is unchanged. Colocated mode uses ``device`` only.
    prefill_device: Accelerator | None = None
    decode_device: Accelerator | None = None
    prefill_devices_per_instance: int | None = None
    decode_devices_per_instance: int | None = None
    kv_compression: KVCompression | None = None   # compress the KV hand-off on the prefill GPU
    # Brief 20A1 levers (colocated mode; every default reproduces the behaviour above exactly).
    batch_policy: str = "prefill-priority"   # | "decode-priority" | "chunked" (Sarathi-Serve)
    max_num_batched_tokens: int | None = None   # token budget of one step (None: max_prefill_tokens)
    kv_policy: str = "oracle"          # reserve prompt + output up front (as before) | "pow2" | "max" | "paged"
    kv_block_size: int = 16            # paged: tokens per KV block (vLLM's default)
    max_seq_len: int = 2048            # "max": every request reserves this many tokens
    kv_watermark: float = 0.01         # paged: fraction of blocks kept free when admitting (vLLM)
    preemption: str = "recompute"      # paged, out of blocks: "recompute" | "swap" (to host memory)
    host_link: Link = LINKS["pcie5"]   # swap path between device and host memory
    prefix_caching: bool = False       # LRU cache of shared prompt segments (Request.prefix)
    # Brief 20A2 levers (every default reproduces the behaviour above exactly). Parallelism inside an instance
    # (hardware.Parallel; the pool's devices per instance must equal tp x pp), per pool if wanted; storage formats of
    # the weights and the KV cache (hardware.QUANT_FORMATS) and the matmul input format ("bf16": weight-only, or the
    # weight format itself on a device with units for it: W8A8, W4A4); speculative decoding (speculative.Speculative).
    parallel: Parallel | None = None
    prefill_parallel: Parallel | None = None
    decode_parallel: Parallel | None = None
    weight_format: str = "bf16"
    kv_format: str = "bf16"
    compute_format: str = "bf16"
    speculative: Speculative | None = None
    # Brief INV-02: what happens to a session's KV cache while it waits for a tool (colocated, scheduled instances).
    # "discard": freed (partly restored from the prefix cache if that is on), the behaviour before this option; "keep":
    # pinned in device memory; "swap": parked in host memory over ``host_link`` and brought back on resume; "adaptive":
    # chosen per wait by expected cost (InferCept, arXiv:2402.01869). ``tool_wait_estimate`` is the mean wait, in
    # seconds, that "adaptive" assumes (it never sees the wait it is about to make).
    tool_wait_kv: str = "discard"
    tool_wait_estimate: float = 2.0
    # Brief INV-06: clock enables and power gating while a device has nothing to run (the tool waits of an agent workload
    # leave it idle). ``idle_gate_saving`` is the fraction of the device's static power (``idle_w``) saved during the time
    # it is not executing a step, 0.0 (the default) charging static power for the whole run as before. It is a parameter
    # of the hardware design, not a measured one (no source: an ASSUMPTION the screening sweeps over); it is applied to the
    # static-energy accounting only, so timing is untouched and wake-up latency and gating-entry thresholds are not modelled.
    idle_gate_saving: float = 0.0
    # Brief INV-09: tool-calling levers (agent workloads built with a toolcalls.ToolModel; every default reproduces the
    # behaviour above exactly). ``early_dispatch``: a step's tool starts when its first call is complete in the token
    # stream, so the tokens still being decoded afterwards (``Request.lead_tokens``) overlap the tool (Conveyor,
    # arXiv:2406.00059). ``tool_host_s``: a host round trip per call (stop detection, host interrupt, result transfer), added
    # to the wait: an ASSUMPTION, swept. ``resume_priority``: a step resuming after a tool wait with its KV parked jumps the
    # queue of new work (the KV is warm; the idea of Autellix, arXiv:2502.13965, prioritising by program state).
    # ``tool_wait_hint``: the adaptive KV policy uses the step's predicted wait (its tool category's median) instead of
    # ``tool_wait_estimate`` (InferCept's estimate, arXiv:2402.01869).
    early_dispatch: bool = False
    tool_host_s: float = 0.0
    resume_priority: bool = False
    tool_wait_hint: bool = False
    # Brief INV-12: where the per-step scheduling decision runs (batching, which session steps next, prefix-cache hit check,
    # the keep/swap/discard choice at a tool wait). "none" (the default) charges nothing and reproduces every earlier number
    # bit for bit. "host": each engine step waits for a host decision that costs ``sched_rtt_s`` (host-link round trip) plus
    # host scheduler time ``sched_host_base_s + sched_host_per_seq_s * batch + sched_host_per_session_s * sessions``
    # (a simple linear form: an ASSUMPTION). "onchip": ``sched_onchip_cycles`` device cycles at ``sched_clock_hz``
    # (ASSUMPTIONS). "overlapped": the host decides step n+1 while the device runs step n (a zero-overhead scheduler,
    # SGLang v0.4): only the part of the decision longer than the step is exposed, and the first step after an idle gap
    # exposes it in full (nothing to overlap with). A prefix-cache hit check at admission and a KV-policy choice at a tool
    # wait are decision events that add ``sched_event_s`` (host: a further round trip plus host work; onchip: the cycles)
    # to the next step's decision. Per-decision host-link traffic is counted (``sched_step_bytes_per_seq`` each way per
    # sequence per step, ``sched_event_bytes`` per event) but not timed beyond the round trip (a few bytes: nanoseconds).
    # The exposed time is idle device time (static power is charged, or gated if ``idle_gate_saving``); no dynamic energy.
    sched: str = "none"
    sched_rtt_s: float = 0.0
    sched_host_base_s: float = 0.0
    sched_host_per_seq_s: float = 0.0
    sched_host_per_session_s: float = 0.0
    sched_host_event_s: float = 0.0
    sched_onchip_cycles: int = 200
    sched_clock_hz: float = 1.0e9
    sched_step_bytes_per_seq: int = 8
    sched_event_bytes: int = 64
    # Brief INV-37 (RQ-28): host CPU cores shared by the instances (hostcpu.HostCpu); None (the default) charges nothing.
    host_cpu: HostCpu | None = None
    # Brief INV-50 (a decode pool beside a prefill pool; disaggregated scheduled mode; both default off and change nothing). ``decode_resident``: a session's KV
    # stays on the decode pool across a tool wait (``tool_wait_kv`` keep / swap / adaptive, as colocated) and the next step, a small tool-result prefill, runs on the
    # decode instance that holds it; only a session's first call (or a step whose parked KV was dropped) goes through the prefill pool and crosses the link.
    # Off: every step goes through the prefill pool and its whole prompt KV crosses the link again. ``kv_stream``: the hand-off is streamed layer by layer while
    # the prefill runs: the prefill instance's link is held only for what the prefill did not cover plus the last layer, not for the whole transfer after it.
    decode_resident: bool = False
    kv_stream: bool = False
    prefill_affinity: bool = False              # brief INV-50: a step goes to the prefill instance that served its session's previous step (its prefix cache is there)
    prefill_pool_budget: int | None = None      # brief INV-50: the prefill pool's own token budget per step (None: ``max_num_batched_tokens``)

    @property
    def scheduled(self) -> bool:
        """True when any lever that needs the scheduled instances is on: brief 20A1's, or speculative decoding
        (inert settings such as the block size alone are not)."""
        return (self.batch_policy != "prefill-priority" or self.max_num_batched_tokens is not None
                or self.kv_policy != "oracle" or self.prefix_caching or self.speculative is not None
                or self.tool_wait_kv != "discard")

    def parallel_for(self, role: str) -> Parallel | None:
        own = {"prefill": self.prefill_parallel, "decode": self.decode_parallel}.get(role)
        return own if own is not None else self.parallel

    @property
    def quantised(self) -> bool:
        return (self.weight_format, self.kv_format, self.compute_format) != ("bf16", "bf16", "bf16")

    @property
    def lever_summary(self) -> str | None:
        """Every brief-20A1/20A2 lever that is on, as text (None if none is): the Rust port rejects them."""
        parts = []
        if self.batch_policy != "prefill-priority" or self.max_num_batched_tokens is not None:
            parts.append(f"batch_policy={self.batch_policy}, max_num_batched_tokens={self.max_num_batched_tokens}")
        if self.kv_policy != "oracle":
            parts.append(f"kv_policy={self.kv_policy}")
        if self.prefix_caching:
            parts.append("prefix_caching")
        if self.idle_gate_saving:
            parts.append(f"idle_gate_saving={self.idle_gate_saving}")
        if self.tool_wait_kv != "discard":
            parts.append(f"tool_wait_kv={self.tool_wait_kv}")
        if self.sched != "none":
            parts.append(f"sched={self.sched}")
        if self.early_dispatch or self.tool_host_s or self.resume_priority or self.tool_wait_hint:
            parts.append(f"tool levers early_dispatch={self.early_dispatch} tool_host_s={self.tool_host_s} "
                         f"resume_priority={self.resume_priority} tool_wait_hint={self.tool_wait_hint}")
        for k in ("parallel", "prefill_parallel", "decode_parallel", "speculative"):
            if getattr(self, k) is not None:
                parts.append(f"{k}={getattr(self, k)}")
                if getattr(getattr(self, k), "pp_microbatches", 1) > 1:
                    parts.append(f"{k}.pp_microbatches={getattr(self, k).pp_microbatches}")
                if getattr(getattr(self, k), "pipeline", "off") != "off":     # brief INV-18
                    parts.append(f"{k}.pipeline={getattr(self, k).pipeline}")
        if self.quantised:
            parts.append(f"formats w={self.weight_format} kv={self.kv_format} compute={self.compute_format}")
        if self.model.is_moe:
            parts.append(f"mixture-of-experts model {self.model.name}")
        return ", ".join(parts) or None

    @property
    def heterogeneous(self) -> bool:
        return any(x is not None for x in (self.prefill_device, self.decode_device,
                                           self.prefill_devices_per_instance,
                                           self.decode_devices_per_instance))

    def pool(self, role: str) -> tuple[Accelerator, int]:
        """The device and devices per instance that a pool's instances use."""
        dev = {"prefill": self.prefill_device, "decode": self.decode_device}.get(role)
        n = {"prefill": self.prefill_devices_per_instance,
             "decode": self.decode_devices_per_instance}.get(role)
        return (dev if dev is not None else self.device,
                n if n is not None else self.devices_per_instance)


# ──────────────────────────────────────────────────────────── instances ──
class Instance:
    """Common machinery: a FIFO queue, an idle/wake-up event, busy-time accounting."""

    role = "instance"

    def __init__(self, sim: "Simulation", idx: int):
        self.sim, self.env, self.idx = sim, sim.env, idx
        self.name = f"{self.role}-{idx}"
        self.cost = sim.cost_for(self.role)
        self.queue: deque[Request] = deque()
        self.running: list[Request] = []
        self.kv_used = 0
        try:
            self.kv_cap = self.cost.kv_capacity_tokens
        except ValueError as e:
            raise ValueError(f"{self.role} pool: {e}") from None
        self.busy = 0.0
        self.steps = 0
        self.compute_bound_time = 0.0
        self.flops = 0.0            # work actually done, for MFU / MBU
        self.bytes = 0.0
        self.batch_sum = 0          # sequences processed, summed over steps
        self.compute_j = 0.0        # dynamic joules (static power is added in metrics)
        self.memory_j = 0.0
        self.peak_power = 0.0       # highest average power over any single step, W
        self.power_bound_time = 0.0
        self.comm_time = 0.0        # brief 20A2: scale-up link seconds (parallelism) ...
        self.comm_j = 0.0           # ... and joules
        self.stage_busy = 0.0       # brief INV-10: stage-seconds busy, summed over pipeline stages (pipeline overlap only)
        # brief INV-46: opt-in per-stage log of a pipeline-overlap instance. Setting ``stage_log_window = (t_lo, t_hi)`` makes every step that starts inside the window
        # append (start s, step s, micro-batches, period s, busy s of a first / middle / last stage per micro-batch, dynamic watts of a stage's chips while busy) to
        # ``stage_log``. Default None: nothing is recorded and nothing changes.
        self.stage_log_window: tuple | None = None
        self.stage_log: list = []
        self.draft_time = 0.0       # speculative decoding: seconds of draft passes
        self.sched_exposed = 0.0    # brief INV-12: seconds a step waited for its scheduling decision
        self.sched_decisions = 0    # ... decisions taken, host-link bytes they moved, events (hit checks, KV choices) folded in
        self.sched_bytes = 0
        self.sched_events = 0
        self._sched_pending = 0
        self._last_end = 0.0
        self._last_step_s = 0.0
        self._wake: simpy.Event | None = None
        self.proc = self.env.process(self.run())

    def submit(self, r: Request) -> None:
        self.queue.append(r)
        if self._wake is not None and not self._wake.triggered:
            self._wake.succeed()

    def idle(self):
        self._wake = self.env.event()
        yield self._wake
        self._wake = None

    def load(self) -> float:
        return len(self.queue) + len(self.running)

    def sched_decision_s(self, batch: int) -> float:
        """Brief INV-12: the time of one scheduling decision (``sched`` is not "none")."""
        cfg = self.sim.cfg
        ev = self._sched_pending
        self._sched_pending = 0
        self.sched_events += ev
        self.sched_bytes += 2 * cfg.sched_step_bytes_per_seq * batch + cfg.sched_event_bytes * ev
        if cfg.sched == "onchip":
            return (1 + ev) * cfg.sched_onchip_cycles / cfg.sched_clock_hz
        sessions = len(self.queue) + len(self.running) + len(getattr(self, "parked", ()))
        return (cfg.sched_rtt_s + cfg.sched_host_base_s + cfg.sched_host_per_seq_s * batch
                + cfg.sched_host_per_session_s * sessions
                + ev * (cfg.sched_rtt_s + cfg.sched_host_event_s))

    def step(self, kind: str, cost, label: str, batch: int):
        cfg = self.sim.cfg
        if cfg.sched != "none":
            d = self.sched_decision_s(batch)
            self.sched_decisions += 1
            if cfg.sched == "overlapped" and self.env.now <= self._last_end + 1e-15:
                d = max(0.0, d - self._last_step_s)   # hidden behind the previous step's execution
            if d > 0.0:
                self.sched_exposed += d
                yield self.env.timeout(d)
        start = self.env.now
        yield self.env.timeout(cost.time)
        self.busy += cost.time
        self.steps += 1
        self.flops += cost.flops
        self.bytes += cost.bytes
        self.batch_sum += batch
        self.account_power(cost.time, cost.compute_j, cost.memory_j, cost.bound)
        if cost.lever:
            self.comm_time += cost.comm_time
            self.comm_j += cost.comm_j
            self.stage_busy += cost.stage_busy_s
            self.draft_time += cost.draft_time
            w = self.stage_log_window
            if w is not None and cost.stage_times and w[0] <= start < w[1]:
                tp = self.cost.parallel.tp if self.cost.parallel else 1
                self.stage_log.append((start, cost.time) + cost.stage_times[:1] + cost.stage_times[1:2] + cost.stage_times[2:]
                                      + ((cost.compute_j + cost.memory_j) / (tp * cost.stage_busy_s) if cost.stage_busy_s else 0.0,))
        if cost.bound == "compute":
            self.compute_bound_time += cost.time
        self._last_end = self.env.now
        self._last_step_s = cost.time
        self.sim.tracer.span(self.name, kind, label, start, cost.time)

    def account_power(self, dt: float, ec: float, em: float, bound: str) -> None:
        self.compute_j += ec
        self.memory_j += em
        p = self.cost.idle_w + (ec + em) / dt
        if p > self.peak_power:
            self.peak_power = p
        if bound == "power":
            self.power_bound_time += dt

    # Token bookkeeping shared by decode and colocated instances.
    def kv_need(self, r: Request) -> int:
        return r.prompt_len + r.output_len   # reserve the whole sequence up front

    def emit_first_token(self, r: Request) -> None:
        r.first_token = r.last_token = self.env.now
        r.tokens_out = 1

    def decode_step_done(self) -> None:
        now = self.env.now
        still = []
        for r in self.running:
            r.itls.append(now - r.last_token)
            r.tokens_out += 1
            r.last_token = now
            if r.tokens_out >= r.output_len:
                self.kv_used -= self.kv_need(r)
                self.sim.finish(r)
            else:
                still.append(r)
        self.running = still

    def admit_decode(self) -> None:
        cfg = self.sim.cfg
        while (self.queue and len(self.running) < cfg.max_decode_batch
               and self.kv_used + self.kv_need(self.queue[0]) <= self.kv_cap):
            r = self.queue.popleft()
            self.kv_used += self.kv_need(r)
            r.decode_start = self.env.now
            self.running.append(r)

    def decode_once(self):
        ctx = [r.prompt_len + r.tokens_out for r in self.running]
        yield from self.step("decode", self.cost.decode(ctx), f"decode b={len(ctx)}", len(ctx))
        self.decode_step_done()


class PrefillInstance(Instance):
    role = "prefill"
    prefilling: list[Request] = []          # the batch in the step under way

    def load(self) -> float:
        """Prompt tokens not yet prefilled: queued, plus the batch being prefilled now (left out before 2026-10-28,
        which sent new prompts to a busy instance whose queue had just emptied while idle ones waited)."""
        return sum(r.prompt_len for r in self.queue) + sum(r.prompt_len for r in self.prefilling)

    def run(self):
        budget = self.sim.cfg.max_prefill_tokens
        while True:
            if not self.queue:
                yield from self.idle()
                continue
            batch, tokens = [], 0
            while self.queue and (not batch or tokens + self.queue[0].prompt_len <= budget):
                r = self.queue.popleft()
                batch.append(r)
                tokens += r.prompt_len
            for r in batch:
                r.prefill_start = self.env.now
            cost = self.cost.prefill([r.prompt_len for r in batch])
            if self.sim.cfg.kv_compression is not None:
                cost = self.sim.endpoint_compress(self.cost, cost, batch)
            self.prefilling = batch
            yield from self.step("prefill", cost, f"prefill n={len(batch)} tok={tokens}",
                                 len(batch))
            self.prefilling = []
            if self.cost.encoder_only:
                # CED, replay on decode: the decode instance emits the first token, so every
                # request is handed off, single-token ones included
                for r in batch:
                    r.prefill_done = self.env.now
                    self.env.process(self.sim.kv_transfer(r))
                continue
            for r in batch:
                self.emit_first_token(r)
                if r.output_len <= 1:
                    self.sim.finish(r)
                else:
                    self.env.process(self.sim.kv_transfer(r))


class DecodeInstance(Instance):
    role = "decode"

    def run(self):
        while True:
            self.admit_decode()
            if not self.running:
                yield from self.idle()
                continue
            yield from self.decode_once()


class CedDecodeInstance(DecodeInstance):
    """A decode instance for a CED model with the replay on decode (SGLang RFC #39963).

    A newly admitted request first runs its last ``ced_replay`` prompt tokens through the
    whole model (a bounded prefill) in the same step as the running batch's decode, and
    emits its first token at the end of that step; from then on it decodes as usual.
    """

    def run(self):
        while True:
            self.admit_decode()
            if not self.running:
                yield from self.idle()
                continue
            yield from self.ced_once()

    def ced_once(self):
        w = self.sim.cfg.model.ced_replay
        ctx, b, replay = 0, 0, []
        for r in self.running:
            if r.tokens_out:
                ctx += r.prompt_len + r.tokens_out
                b += 1
            else:
                replay.append((r.prompt_len, min(r.prompt_len, w)))
        cost = self.cost.ced_step(ctx, b, replay)
        yield from self.step("decode", cost, f"decode b={b} replay={len(replay)}", len(self.running))
        now, still = self.env.now, []
        for r in self.running:
            if r.tokens_out:
                r.itls.append(now - r.last_token)
                r.tokens_out += 1
                r.last_token = now
            else:
                self.emit_first_token(r)
            if r.tokens_out >= r.output_len:
                self.kv_used -= self.kv_need(r)
                self.sim.finish(r)
            else:
                still.append(r)
        self.running = still


class FastDecodeInstance(DecodeInstance):
    """An exact, accelerated decode instance (``SimConfig.fast_forward=True``).

    Three standard simulator-acceleration techniques, applied without changing
    the answer:

    1. **Incremental state.** The cost model needs only the batch size and the
       total context, so keep a running sum instead of re-summing every step.
    2. **Lazy bookkeeping.** Don't touch every sequence every step. Record the
       end time of each step once per instance; a sequence's token count, last
       token time and inter-token latencies are reconstructed from that array
       when it finishes. Finishes are found with a heap keyed by finish step.
    3. **Macro-stepping (time skipping).** Between state changes (an admission
       or a finish) the step sequence is deterministic, so compute all of it in
       a tight loop and hand SimPy *one* timeout instead of one per step. A new
       arrival interrupts the macro-step; the step in flight completes and the
       newcomer is admitted at that step boundary, exactly as in the baseline.

    Results match ``DecodeInstance`` to floating-point rounding (tested).
    """

    def __init__(self, sim: "Simulation", idx: int):
        super().__init__(sim, idx)
        self.running = {}                    # rid -> Request (len() works for probes)
        self.step_end: list[float] = []      # end time of every completed step
        self.ctx_sum = 0                     # sum of (prompt + tokens_out) over running
        self.finish_heap: list = []          # (finish step index, rid, request)
        self._macro = False

    def submit(self, r: Request) -> None:
        super().submit(r)
        if self._macro:                      # new work: cut the macro-step short
            self._macro = False
            self.proc.interrupt()

    def admit_decode(self) -> None:
        cfg = self.sim.cfg
        while (self.queue and len(self.running) < cfg.max_decode_batch
               and self.kv_used + self.kv_need(self.queue[0]) <= self.kv_cap):
            r = self.queue.popleft()
            self.kv_used += self.kv_need(r)
            r.decode_start = self.env.now
            r.adm_step = len(self.step_end)
            self.running[r.rid] = r
            self.ctx_sum += r.prompt_len + r.tokens_out
            heapq.heappush(self.finish_heap,
                           (r.adm_step + r.output_len - r.tokens_out - 1, r.rid, r))

    def run(self):
        # Hoisted constants; no StepCost object per step.
        m, cm = self.cost.model, self.cost
        fa, fb = 2 * m.matmul_params, 4 * m.attn_nd
        w, er, kv = m.weight_bytes_streamed, m.embedding_row_bytes, m.kv_bytes_per_token
        step_time, overhead = cm.step_time_raw, cm.step_overhead
        fitted = cm._fit is not None         # brief INV-07: a fitted device model needs the step's shape
        horizon = 16                         # adaptive look-ahead, in steps
        while True:
            self.admit_decode()
            if not self.running:
                yield from self.idle()
                continue
            # Plan up to the next finish (nothing else can change meanwhile), but no
            # further than the look-ahead: work planned past an interrupt is wasted.
            b = len(self.running)
            k = min(self.finish_heap[0][0] - len(self.step_end) + 1, horizon)
            t, ctx, ends, steps = self.env.now, self.ctx_sum, [], []
            for _ in range(k):
                flops, nbytes = fa * b + fb * (ctx + b), w + b * er + (ctx + b) * kv
                if fitted:
                    dt, ec, em, bound = step_time(flops, nbytes, None, (b, w + b * er, (ctx + b) * kv, b))
                else:
                    dt, ec, em, bound = step_time(flops, nbytes)
                dt = dt + overhead
                t += dt
                ends.append(t)
                steps.append((dt, flops, nbytes, bound, ec, em))
                ctx += b
            self._macro = True
            try:
                yield self.env.timeout(ends[-1] - self.env.now)
                done = k
                horizon = min(4096, horizon * 2)
            except simpy.Interrupt:
                # Finish the step in flight, then stop at its boundary.
                j = min(bisect.bisect_right(ends, self.env.now), k - 1)
                yield self.env.timeout(ends[j] - self.env.now)
                done = j + 1
                horizon = max(8, 2 * done)
            self._macro = False
            self.commit(ends[:done], steps[:done], b)

    def commit(self, ends: list[float], steps: list, b: int) -> None:
        idle, tracing = self.cost.idle_w, self.sim.tracer.enabled
        for i, (dt, flops, nbytes, bound, ec, em) in enumerate(steps):
            self.busy += dt
            self.flops += flops
            self.bytes += nbytes
            self.compute_j += ec                    # account_power(), inlined for the hot loop
            self.memory_j += em
            p = idle + (ec + em) / dt
            if p > self.peak_power:
                self.peak_power = p
            if bound != "memory":
                if bound == "compute":
                    self.compute_bound_time += dt
                else:
                    self.power_bound_time += dt
            if tracing:
                self.sim.tracer.span(self.name, "decode", f"decode b={b}", ends[i] - dt, dt)
        self.steps += len(steps)
        self.batch_sum += b * len(steps)
        self.step_end.extend(ends)
        self.ctx_sum += b * len(steps)
        n, e = len(self.step_end), self.step_end
        while self.finish_heap and self.finish_heap[0][0] < n:
            fin, _, r = heapq.heappop(self.finish_heap)
            s = r.adm_step
            r.itls.append(e[s] - r.last_token)
            r.itls.extend(e[j] - e[j - 1] for j in range(s + 1, fin + 1))
            r.tokens_out = r.output_len
            r.last_token = e[fin]
            self.ctx_sum -= r.prompt_len + r.output_len
            self.kv_used -= self.kv_need(r)
            del self.running[r.rid]
            self.sim.finish(r, e[fin])


class ColocatedInstance(Instance):
    """Prefill and decode share one device; prefill has priority (vLLM v0)."""

    role = "colocated"

    def run(self):
        cfg = self.sim.cfg
        while True:
            batch, tokens = [], 0
            while (self.queue and len(self.running) + len(batch) < cfg.max_decode_batch
                   and (not batch or tokens + self.queue[0].prompt_len <= cfg.max_prefill_tokens)
                   and self.kv_used + self.kv_need(self.queue[0]) <= self.kv_cap):
                r = self.queue.popleft()
                self.kv_used += self.kv_need(r)
                batch.append(r)
                tokens += r.prompt_len
            if batch:
                for r in batch:
                    r.prefill_start = self.env.now
                cost = self.cost.prefill([r.prompt_len for r in batch])
                yield from self.step("prefill", cost, f"prefill n={len(batch)} tok={tokens}",
                                 len(batch))
                for r in batch:
                    self.emit_first_token(r)
                    if r.output_len <= 1:
                        self.kv_used -= self.kv_need(r)
                        self.sim.finish(r)
                    else:
                        r.decode_start = self.env.now
                        self.running.append(r)
                continue
            if self.running:
                yield from self.decode_once()
            else:
                yield from self.idle()


# ─────────────────────────────────────────────── brief 20A1: levers ──
SCHED_MODES = ("none", "host", "onchip", "overlapped")
TOOL_WAIT_KV = ("discard", "keep", "swap", "adaptive")
BATCH_POLICIES = ("prefill-priority", "decode-priority", "chunked")
KV_POLICIES = ("oracle", "pow2", "max", "paged")


class _Node:
    __slots__ = ("key", "tokens", "units", "parent", "children", "refs", "last", "seq")

    def __init__(self, key, tokens, units, parent, now, seq):
        self.key, self.tokens, self.units, self.parent = key, tokens, units, parent
        self.children, self.refs, self.last, self.seq = 0, 0, now, seq


class PrefixCache:
    """Shared prompt segments kept in KV memory (a radix tree whose edges are whole segments).

    A request's ``prefix`` chain hits the longest run of leading segments that are cached. Segments a
    running request uses are pinned (``refs``); unpinned leaves are evicted least recently used first
    (ties: oldest insertion), as SGLang's RadixAttention does (arXiv:2312.07104, section 3). Memory is
    counted in the instance's units (KV blocks when paged, so a segment rounds up to whole blocks).
    """

    def __init__(self):
        self.nodes: dict[str, _Node] = {}
        self.heap: list = []           # (last, seq, key) of unpinned leaves; stale entries skipped
        self.seq = 0
        self.evicted_tokens = 0
        self.evicted_units = 0

    def match(self, chain) -> list[_Node]:
        out = []
        for key, _ in chain:
            n = self.nodes.get(key)
            if n is None:
                break
            out.append(n)
        return out

    def _maybe_leaf(self, n: _Node) -> None:
        if n.refs == 0 and n.children == 0:
            heapq.heappush(self.heap, (n.last, n.seq, n.key))

    def ref(self, n: _Node, now: float) -> None:
        n.refs += 1
        n.last = now

    def unref(self, n: _Node, now: float) -> None:
        n.refs -= 1
        n.last = now
        self._maybe_leaf(n)

    def insert(self, key: str, tokens: int, units: int, parent: _Node | None, now: float) -> _Node:
        """A new segment, pinned by the request that computed it."""
        n = _Node(key, tokens, units, parent, now, self.seq)
        self.seq += 1
        n.refs = 1
        if parent is not None:
            parent.children += 1
        self.nodes[key] = n
        return n

    def evict(self, units: int) -> int:
        """Evict unpinned leaves, LRU first, until ``units`` are freed or none is left; return the units freed."""
        freed = 0
        while freed < units and self.heap:
            last, seq, key = heapq.heappop(self.heap)
            n = self.nodes.get(key)
            if n is None or n.seq != seq or n.last != last or n.refs or n.children:
                continue                     # stale entry
            del self.nodes[key]
            freed += n.units
            self.evicted_tokens += n.tokens
            self.evicted_units += n.units
            if n.parent is not None:
                n.parent.children -= 1
                self._maybe_leaf(n.parent)
        return freed

    @property
    def cached_tokens(self) -> int:
        return sum(n.tokens for n in self.nodes.values())


class _Park:
    """A finished step's KV cache, kept for the same session's next step (brief INV-02, ``tool_wait_kv``): its private
    units (on the device, or in host memory), the cached segments it keeps pinned, and the context tokens it covers."""

    __slots__ = ("units", "nodes", "tokens", "covered", "where", "since")

    def __init__(self, units, nodes, tokens, covered, where, since):
        self.units, self.nodes, self.tokens, self.covered, self.where, self.since = (
            units, nodes, tokens, covered, where, since)


class ScheduledInstance(Instance):
    """A colocated instance with the brief-20A1 levers (used only when ``SimConfig.scheduled``).

    Batching policy, one step at a time:

    * ``prefill-priority`` (vLLM v0, as ``ColocatedInstance``): admit waiting prompts whole, up to the
      token budget, and prefill them; decode only when nothing can be admitted.
    * ``decode-priority`` (request-level batching, FasterTransformer-style): decode while anything is
      running; admit new prompts only when the batch has drained (Sarathi-Serve section 3.2).
    * ``chunked`` (Sarathi-Serve stall-free batching, arXiv:2403.02310 Algorithm 3): every running decode
      row, then the unfinished prefill chunks, then new requests, each chunk cut to what is left of the
      token budget ``max_num_batched_tokens``; one forward pass (``CostModel.step_mixed``).

    KV memory, in units (tokens, or blocks of ``kv_block_size`` when paged): ``oracle`` reserves prompt +
    output at admission (as before; vLLM's "Orca (Oracle)"), ``pow2`` the prompt + the output rounded up
    to a power of two, ``max`` ``max_seq_len`` (vLLM's Orca baselines, arXiv:2309.06180 section 6.1).
    ``paged`` allocates the prompt's blocks at admission, keeps ``kv_watermark`` free, and adds a block
    when a sequence fills its last one; when none is free it preempts the latest-arrived running request
    (vLLM section 4.5): ``recompute`` frees its blocks and requeues it at the front, to prefill prompt +
    generated tokens again; ``swap`` copies its blocks to host memory over ``host_link`` (blocks x
    latency + bytes / bandwidth, added to the next step) and admits nothing new until it is back.
    A request whose prefill has not finished is always recomputed.

    Prefix caching: a waiting request's prefix chain is matched against ``PrefixCache`` (at most prompt
    - 1 tokens are skipped: the last token is always computed), its prefill starts after the hit, and the
    segments it computes are inserted when its prefill ends; its own segment (rest of prompt + output)
    when it finishes. Not with swap preemption (ValueError).

    Speculative decoding (brief 20A2, ``SimConfig.speculative``): every decode step drafts gamma tokens per row
    (gamma draft passes) and verifies them in one target pass (``CostModel.step_spec``); a row keeps its accepted
    run plus one token, drawn per request (``speculative.draw_accepted``). Prefill steps also run the draft's
    prefill. Paged rows grow by up to gamma + 1 tokens a step; in chunked mode a row counts gamma + 1 tokens of the
    budget. The tokens of one verify pass arrive together: the first ITL is the step, the rest 0.

    Tool waits (brief INV-02, ``SimConfig.tool_wait_kv``; colocated mode): when a step that a session's next step
    follows (``Simulation.successor``) finishes, its KV cache is "discard"ed (freed; with prefix caching its segment
    stays cached and evictable, as before this option), "keep"t (pinned: ``units`` stay allocated and count against
    capacity), "swap"ped (copied to host memory over ``host_link``, the transfer added to the next step as for swap
    preemption, and back on resume) or, "adaptive", given the cheapest of the three by the waste estimate of
    ``choose_park``. The next step is routed to the instance that holds its parked KV, prefills only its new tokens
    after it, and a parked context is never lost without a trace: if the device runs out of room, ``room`` drops the
    oldest kept contexts (counted in ``park_drops``), which then recompute as under "discard". Host memory is
    assumed unlimited.
    """

    role = "colocated"

    def __init__(self, sim: "Simulation", idx: int):
        super().__init__(sim, idx)
        cfg = sim.cfg
        self.batch_cap = cfg.max_decode_batch
        dm = sim.draft_model
        self.kv_tok_bytes = cfg.model.kv_bytes_per_token if dm is None else (
            cfg.model.kv_bytes_per_token + dm.kv_bytes_per_token)
        self.spec = cfg.speculative
        if self.spec is not None:
            self.gamma, self.alpha = self.spec.gamma, self.spec.alpha
            self.lookup_on = self.spec.drafter == "lookup"
            if self.lookup_on:                     # prompt lookup: no draft model, the position rates of the share
                self.lookup_q = lookup_rates(self.spec.ngram_share, self.gamma, self.spec.curve)
            else:
                self.draft_cost = sim.cost_for(self.role, draft=True)
        self.spec_rows = 0                      # verify passes, counted per row
        self.spec_tokens = 0                    # tokens they yielded
        self.policy = cfg.batch_policy
        self.budget = cfg.max_num_batched_tokens if cfg.max_num_batched_tokens is not None else cfg.max_prefill_tokens
        self.paged = cfg.kv_policy == "paged"
        self.blk = cfg.kv_block_size if self.paged else 1
        self.kv_cap = self.kv_cap // self.blk                       # in units
        self.watermark = int(cfg.kv_watermark * self.kv_cap) if self.paged else 0
        self.swap = self.paged and cfg.preemption == "swap"
        self.cache = PrefixCache() if cfg.prefix_caching else None
        self.swapped: list[Request] = []
        self.swap_t = 0.0                       # host-link seconds owed by the next step
        self._emit: list = []                   # brief INV-37: the requests the step about to run emits a token for
        self._hc_next = None                    # brief INV-37: the host job issued for the next step (overlap)
        self.twk = cfg.tool_wait_kv
        self.parked: dict[int, _Park] = {}      # predecessor rid -> its parked KV (tool_wait_kv keep / swap / adaptive)
        self.tw_counts = {"keep": 0, "swap": 0, "discard": 0}
        self.park_drops = 0                     # kept contexts dropped to make room
        self.park_demotions = 0                 # (adaptive) kept contexts moved to host memory to make room
        self.park_drop_tokens = 0
        self.resumed_tokens = 0                 # context tokens found parked when a step resumed
        self.park_area = 0.0                    # integral of device KV units held by parks over time
        # statistics
        self.preemptions = 0
        self.recompute_tokens = 0
        self.swap_out_bytes = self.swap_in_bytes = 0.0
        self.swap_time = 0.0
        self.swap_j = 0.0
        self.prompt_tokens = 0                  # first admissions: prompt tokens, and those found cached
        self.hit_tokens = 0
        self.computed_tokens = 0                # prefill tokens actually computed (recomputes included)
        self.run_area = 0.0                     # integral of running requests over busy time
        self.tok_area = 0.0                     # integral of KV token states held privately
        self.alloc_area = 0.0                   # integral of KV tokens allocated privately

    def load(self) -> float:
        """Queued plus decoding rows: a prompt in flight is not counted, exactly as ColocatedInstance."""
        return len(self.queue) + len(self.swapped) + sum(1 for r in self.running if r.done_prompt >= r.target)

    # ── memory ──
    def units(self, tokens: int) -> int:
        return -(-tokens // self.blk)

    def full_need(self, r: Request) -> int:
        """Units the whole sequence needs; more than the capacity (less the watermark) is rejected."""
        cfg, p, o = self.sim.cfg, r.prompt_len, r.output_len
        if self.paged:
            return self.units(p + o) + self.watermark
        if cfg.kv_policy == "pow2":
            return p + (1 << (o - 1).bit_length())
        if cfg.kv_policy == "max":
            return max(cfg.max_seq_len, p + o)
        return p + o

    def admit_need(self, r: Request, hit: int) -> int:
        """Private units to allocate when ``r`` is admitted with ``hit`` cached tokens."""
        cfg = self.sim.cfg
        if self.paged:
            return self.units(r.target - hit)
        if cfg.kv_policy == "pow2":
            return r.prompt_len - hit + (1 << (r.output_len - 1).bit_length())
        if cfg.kv_policy == "max":
            return max(cfg.max_seq_len, r.prompt_len + r.output_len) - hit
        return r.prompt_len - hit + r.output_len

    def room(self, need: int, protect: int | None = None) -> bool:
        """Free ``need`` units, evicting cached segments if that is what it takes, then (tool-wait parks) dropping
        the oldest kept contexts except ``protect``'s, when that frees enough."""
        short = self.kv_used + need - self.kv_cap
        if short > 0 and self.cache is not None:
            self.kv_used -= self.cache.evict(short)
        if self.parked and self.kv_used + need > self.kv_cap:
            keys = [k for k in sorted(self.parked, key=lambda k: self.parked[k].since)
                    if self.parked[k].where == "device" and k != protect]
            if self.droppable_units(keys) >= self.kv_used + need - self.kv_cap:
                for k in keys:
                    self.drop_park(k)
                    if self.cache is not None and self.kv_used + need > self.kv_cap:
                        self.kv_used -= self.cache.evict(self.kv_used + need - self.kv_cap)
                    if self.kv_used + need <= self.kv_cap:
                        break
        return self.kv_used + need <= self.kv_cap

    def droppable_units(self, keys: list) -> int:
        """Units that dropping the parks ``keys`` would let go of: their private units, and the cached segments only
        they pin (those become evictable)."""
        units, pins = 0, {}
        for k in keys:
            pk = self.parked[k]
            units += pk.units
            for n in pk.nodes:
                pins[n] = pins.get(n, 0) + 1
        return units + sum(n.units for n, c in pins.items() if n.refs == c)

    def drop_park(self, key: int) -> None:
        """Make room from a kept context. Under "keep" it is given up: its units are freed and its segments unpinned (the
        session recomputes on resume). Under "adaptive" it is demoted instead: copied to host memory like a swapped
        context (the swap-out time is added to the next step), as InferCept moves a preserved context out when memory runs
        short rather than discarding it."""
        pk = self.parked[key]
        now = self.env.now
        if self.twk == "adaptive":
            self.kv_used -= pk.units
            for n in pk.nodes:
                pk.units += n.units
                self.cache.unref(n, now)
            pk.nodes, pk.covered, pk.where = [], 0, "host"
            host = self.sim.cfg.host_link
            nbytes = pk.units * self.blk * self.kv_tok_bytes
            t = pk.units * host.latency + nbytes / host.bandwidth
            self.swap_t += t
            self.swap_time += t
            self.swap_out_bytes += nbytes
            self.swap_j += nbytes * 8 * host.pj_per_bit * 1e-12
            self.park_demotions += 1
            return
        del self.parked[key]
        self.kv_used -= pk.units
        for n in pk.nodes:
            self.cache.unref(n, now)
        self.park_drops += 1
        self.park_drop_tokens += pk.tokens

    def set_alloc(self, r: Request, units: int) -> None:
        self.kv_used += units - r.alloc
        r.alloc = units

    def release(self, r: Request) -> None:
        """Free a request's private units and unpin its cached segments."""
        self.kv_used -= r.alloc
        r.alloc = 0
        if r.nodes:
            now = self.env.now
            for n in r.nodes:
                self.cache.unref(n, now)
            r.nodes = []
        r.covered = 0

    # ── admission ──
    def lookup(self, r: Request) -> tuple[list, int]:
        if self.cache is None or not r.prefix:
            return [], 0
        nodes = self.cache.match(r.prefix)
        hit = sum(n.tokens for n in nodes)
        while nodes and hit > r.target - 1:       # always compute the last prompt token
            hit -= nodes.pop().tokens
        return nodes, hit

    def try_admit(self) -> Request | None:
        """Admit the head of the queue if its memory fits (plus the watermark); None otherwise."""
        r = self.queue[0]
        if r.target == 0:
            r.target = r.prompt_len
        pk = self.parked.get(r.after) if (self.parked and r.after is not None) else None
        if self.sim.cfg.prefix_caching or pk is not None:
            self._sched_pending += 1          # brief INV-12: the prefix-cache hit check is a scheduling-decision event
        if pk is not None:                    # a parked context: its segments are pinned already
            nodes, hit, base = pk.nodes, pk.tokens, pk.covered
        else:
            nodes, hit = self.lookup(r)
            base = hit
        need = self.admit_need(r, base)
        now = self.env.now
        held = pk.units if (pk is not None and pk.where == "device") else 0
        if pk is None:
            for n in nodes:                   # pin the hits first, so making room cannot evict them
                self.cache.ref(n, now)
        if not self.room(need - held + self.watermark, r.after if pk is not None else None):
            if pk is None:
                for n in nodes:
                    self.cache.unref(n, now)
            return None
        self.queue.popleft()
        r.nodes, r.covered = nodes, base
        r.alloc = held
        if pk is not None:
            del self.parked[r.after]
            self.resumed_tokens += pk.tokens
            if pk.where == "host":            # bring it back over the host link
                host = self.sim.cfg.host_link
                nbytes = pk.units * self.blk * self.kv_tok_bytes
                t = pk.units * host.latency + nbytes / host.bandwidth
                self.swap_t += t
                self.swap_time += t
                self.swap_in_bytes += nbytes
                j = nbytes * 8 * host.pj_per_bit * 1e-12
                self.swap_j += j
                r.energy_j += j
        self.set_alloc(r, need)
        r.done_prompt = hit
        r.base_out = r.tokens_out
        if r.prefill_start is None:
            r.prefill_start = now
            self.prompt_tokens += r.prompt_len
            self.hit_tokens += hit
        self.running.append(r)
        self.running.sort(key=_by_arrival)
        return r

    # ── preemption (paged) ──
    def grow(self) -> None:
        """Before a step, every decoding row needs room for its context; preempt LIFO when out of blocks."""
        if not self.paged:
            return
        i = 0
        while i < len(self.running):
            r = self.running[i]
            if r.done_prompt < r.target:          # still prefilling: its prompt blocks are allocated
                i += 1
                continue
            if self.spec is None:
                need = self.units(r.prompt_len + r.tokens_out - r.covered)
            else:                                 # room for the gamma + 1 positions the verify pass writes
                need = self.units(min(r.prompt_len + r.tokens_out + self.gamma, r.prompt_len + r.output_len)
                                  - r.covered)
            if need <= r.alloc:
                i += 1
                continue
            while not self.room(need - r.alloc):
                victim = self.running[-1]
                self.preempt(victim)
                if victim is r:
                    break
            else:
                self.set_alloc(r, need)
                i += 1

    def preempt(self, r: Request) -> None:
        _remove(self.running, r)
        self.preemptions += 1
        if self.swap and r.done_prompt >= r.target:
            host = self.sim.cfg.host_link
            nbytes = r.alloc * self.blk * self.kv_tok_bytes
            t = r.alloc * host.latency + nbytes / host.bandwidth
            self.swap_t += t
            self.swap_time += t
            self.swap_out_bytes += nbytes
            self.swap_j += nbytes * 8 * host.pj_per_bit * 1e-12
            r.swapped_units = r.alloc
            self.kv_used -= r.alloc
            r.alloc = 0
            self.swapped.append(r)
            self.swapped.sort(key=_by_arrival)
            return
        self.release(r)
        r.target = r.prompt_len + r.tokens_out
        r.done_prompt = 0
        self.queue.appendleft(r)

    def swap_in(self) -> None:
        host = self.sim.cfg.host_link
        while self.swapped and len(self.running) < self.batch_cap:
            r = self.swapped[0]
            if not self.room(r.swapped_units):
                break
            self.swapped.pop(0)
            nbytes = r.swapped_units * self.blk * self.kv_tok_bytes
            t = r.swapped_units * host.latency + nbytes / host.bandwidth
            self.swap_t += t
            self.swap_time += t
            self.swap_in_bytes += nbytes
            self.swap_j += nbytes * 8 * host.pj_per_bit * 1e-12
            self.kv_used += r.swapped_units
            r.alloc, r.swapped_units = r.swapped_units, 0
            self.running.append(r)
            self.running.sort(key=_by_arrival)

    # ── prefix segments ──
    def insert_chain(self, r: Request) -> None:
        """After its prefill: cache the chain segments that were not hits."""
        if self.cache is None:
            return
        now, k = self.env.now, len(r.nodes)
        for key, tokens in r.prefix[k:]:
            parent = r.nodes[-1] if r.nodes else None
            n = self.cache.nodes.get(key)
            if n is not None and n.parent is parent:
                self.cache.ref(n, now)         # another request computed it meanwhile: share it
            else:
                if n is not None:
                    break
                units = self.units(tokens)
                if not self.room(units + self.private_units(r, r.covered + tokens) - r.alloc):
                    break
                n = self.cache.insert(key, tokens, units, parent, now)
                self.kv_used += units
            self.set_alloc(r, self.private_units(r, r.covered + tokens))
            r.nodes.append(n)
            r.covered += tokens

    def private_units(self, r: Request, covered: int) -> int:
        if self.paged:
            return self.units(max(0, r.done_prompt + r.tokens_out - r.base_out - covered))
        return r.alloc - (covered - r.covered)

    def emit(self, r: Request) -> None:
        """On finish: cache this request's own segment (rest of prompt + output) for the next turn."""
        if self.cache is None or r.emit_key is None or len(r.nodes) != len(r.prefix):
            return
        tokens = r.prompt_len - r.covered + r.output_len
        units = self.units(tokens)
        if r.emit_key in self.cache.nodes or not self.room(units - r.alloc):
            return
        n = self.cache.insert(r.emit_key, tokens, units, r.nodes[-1] if r.nodes else None, self.env.now)
        self.kv_used += units
        r.nodes.append(n)

    # ── steps ──
    def submit(self, r: Request) -> None:
        """As the base queue, except (``resume_priority``) a step resuming onto its parked KV goes ahead of new work."""
        if self.sim.cfg.resume_priority and r.after is not None and r.after in self.parked:
            i = 0
            while i < len(self.queue) and self.queue[i].after is not None and self.queue[i].after in self.parked:
                i += 1
            self.queue.insert(i, r)
            if self._wake is not None and not self._wake.triggered:
                self._wake.succeed()
            return
        super().submit(r)

    def finish_row(self, r: Request) -> None:
        if self.twk != "discard" and r.rid in self.sim.successor and r.alloc > 0:
            how = self.choose_park(r)
            self._sched_pending += 1          # brief INV-12: the KV-policy choice at a tool wait is a decision event
            self.tw_counts[how] += 1
            if how != "discard":
                self.park(r, how)
                self.sim.finish(r)
                return
        self.emit(r)
        self.release(r)
        self.sim.finish(r)

    def choose_park(self, r: Request) -> str:
        """What to do with the KV of a step whose session is about to wait for a tool. "adaptive" prices each option
        in token-seconds of device KV memory lost, InferCept's waste (arXiv:2402.01869): keeping holds the context's
        private tokens for the expected wait, which costs only as far as someone else could have used the memory, so it
        is scaled by the share of the device KV memory the others hold (running requests, parked contexts and cached
        segments in use; evictable cache does not count); swapping out and back, or recomputing, stalls the step and so
        everything resident (the other rows' tokens and this context's own). Ties go to keep, then swap. A
        simplification of InferCept's cost model: no per-iteration batch cost curve, one expected wait for every call."""
        if self.twk != "adaptive":
            return self.twk
        cfg = self.sim.cfg
        priv = r.prompt_len + r.output_len - r.covered
        others = sum(x.prompt_len + x.tokens_out for x in self.running if x is not r)
        host = cfg.host_link
        nbytes = r.alloc * self.blk * self.kv_tok_bytes
        t_swap = 2 * (r.alloc * host.latency + nbytes / host.bandwidth)
        t_recompute = self.cost.step_mixed(0, 0, [(r.covered, priv, True)]).time
        evictable = sum(n.units for n in self.cache.nodes.values() if n.refs == 0) if self.cache is not None else 0
        scarcity = max(0, self.kv_used - r.alloc - evictable) / self.kv_cap
        est = r.wait_hint if (cfg.tool_wait_hint and r.wait_hint is not None) else cfg.tool_wait_estimate
        waste = {"keep": priv * est * scarcity, "swap": t_swap * (others + priv),
                 "discard": t_recompute * (others + priv)}
        return min(waste, key=waste.get)

    def park(self, r: Request, how: str) -> None:
        """Hold ``r``'s KV for its session's next step, on the device or in host memory."""
        pk = _Park(r.alloc, r.nodes, r.prompt_len + r.output_len, r.covered, "device", self.env.now)
        r.nodes, r.alloc, r.covered = [], 0, 0
        if how == "swap":                         # the whole context goes to host memory, cached segments included
            now = self.env.now
            self.kv_used -= pk.units
            for n in pk.nodes:                    # (those stay cached on the device, unpinned and evictable)
                pk.units += n.units
                self.cache.unref(n, now)
            pk.nodes, pk.covered = [], 0
            host = self.sim.cfg.host_link
            nbytes = pk.units * self.blk * self.kv_tok_bytes
            t = pk.units * host.latency + nbytes / host.bandwidth
            self.swap_t += t
            self.swap_time += t
            self.swap_out_bytes += nbytes
            j = nbytes * 8 * host.pj_per_bit * 1e-12
            self.swap_j += j
            r.energy_j += j
            pk.where = "host"
        self.parked[r.rid] = pk

    def prefill_done(self, r: Request) -> None:
        """The last chunk of r's (re)prefill ran: cache its segments, emit a token, maybe finish."""
        self.insert_chain(r)
        if r.tokens_out:                       # a recompute: the pass also yields the next token
            now = self.env.now
            r.itls.append(now - r.last_token)
            r.tokens_out += 1
            r.last_token = now
        else:
            self.emit_first_token(r)
        if r.decode_start is None and r.output_len > 1:
            r.decode_start = self.env.now
        if r.tokens_out >= r.output_len:
            _remove(self.running, r)
            self.finish_row(r)

    def account(self, dt: float) -> None:
        tok = alloc = 0
        for r in self.running:
            tok += r.done_prompt - r.covered + r.tokens_out - r.base_out
            alloc += r.alloc
        if self.parked:
            self.park_area += dt * sum(p.units for p in self.parked.values() if p.where == "device")
        self.run_area += dt * len(self.running)
        self.tok_area += dt * tok
        self.alloc_area += dt * (alloc * self.blk)

    def host_step(self, batch: int):
        """Brief INV-37: the host work an engine step waits for (scheduler, detokenisation, grammar masks), run on the shared core pool.
        With ``overlap`` the work for this step was issued when the previous step began; only what is still running now stalls the device."""
        sim = self.sim
        hc, st = sim.host_cfg, sim.host_stats
        emit = self._emit
        n_emit = len(emit)
        serial = hc.step_base_s + hc.step_per_seq_s * batch + hc.detok_s_per_token * n_emit
        nm = sum(1 for r in emit if r.structured) if hc.mask == "structured" else (n_emit if hc.mask == "all" else 0)
        ev, self._hc_next = self._hc_next, None
        t0 = self.env.now
        if not (hc.overlap and ev is not None and self.env.now <= self._last_end + 1e-15):
            ev = self.env.process(sim.host_job(serial, nm))
        if not ev.triggered:
            yield ev
        stall = self.env.now - t0
        st.steps += 1
        if stall > 0.0:
            st.steps_stalled += 1
            st.step_stall_s += stall
            for r in emit:
                r.cpu_s += stall
        if hc.overlap:
            self._hc_next = self.env.process(sim.host_job(serial, nm))

    def sched_step(self, cost, label: str, batch: int, rows=None):
        if self.sim.host_cfg is not None:
            yield from self.host_step(batch)
        if self.swap_t:
            cost = replace(cost, time=cost.time + self.swap_t)
            self.swap_t = 0.0
        self.account(cost.time)
        if rows:                              # agent sessions: share the step's dynamic energy and device-seconds
            total = sum(w for _, w in rows)
            ds = cost.time * self.cost.n_devices
            for x, w in rows:
                x.energy_j += cost.energy * w / total
                x.dev_s += ds * w / total
        yield from self.step("step", cost, label, batch)

    def admit_prompts(self) -> list[Request]:
        """Prefill- or decode-priority: whole prompts up to the token budget."""
        batch, tokens = [], 0
        cap = self.batch_cap
        while self.queue and len(self.running) < cap and not self.swapped:
            r = self.queue[0]
            t = (r.target or r.prompt_len) - self.lookup_hit(r)
            if batch and tokens + t > self.budget:
                break
            if self.try_admit() is None:
                break
            batch.append(r)
            tokens += r.target - r.done_prompt
        return batch

    def lookup_hit(self, r: Request) -> int:
        if r.target == 0:
            r.target = r.prompt_len
        if self.parked and r.after in self.parked:
            return self.parked[r.after].tokens
        return self.lookup(r)[1]

    def prefill_batch(self, batch: list[Request]):
        chunks = [(r.done_prompt, r.target - r.done_prompt, True) for r in batch]
        tokens = sum(c for _, c, _ in chunks)
        self.computed_tokens += tokens
        self.recompute_tokens += sum(c for r, (_, c, _) in zip(batch, chunks) if r.tokens_out)
        cost = self.cost.step_mixed(0, 0, chunks) if self.spec is None else self.spec_cost(0, 0, chunks)
        cost = self.finish_cost(cost, batch)
        rows = [(r, r.target - r.done_prompt) for r in batch] if self.sim.attrib else None
        self._emit = batch
        yield from self.sched_step(cost, f"prefill n={len(batch)} tok={tokens}", len(batch), rows)
        for r in batch:
            r.done_prompt = r.target
            self.prefill_done(r)

    def decode_all(self):
        self.grow()
        if not self.running:
            return
        rows = list(self.running)
        ctx = sum(r.prompt_len + r.tokens_out for r in rows)
        cost = self.cost.decode_sum(ctx, len(rows)) if self.spec is None else self.spec_cost(ctx, len(rows), [])
        w = 1 if self.spec is None else self.gamma + 1
        self._emit = rows
        yield from self.sched_step(cost, f"decode b={len(rows)}", len(rows),
                                   [(r, w) for r in rows] if self.sim.attrib else None)
        self.after_decode(rows)

    def finish_cost(self, cost, finishing: list[Request]):
        """Work added to a step for the requests whose prefill it finishes (the prefill pool's endpoint
        compression of the hand-off); nothing elsewhere."""
        return cost

    def spec_cost(self, ctx: int, b: int, chunks):
        """A speculative step: the target's verify pass over ``b`` rows (plus any prefill chunks), the draft's
        prefill of those chunks and its gamma decode passes over the rows, one after another."""
        g = self.gamma
        t = self.cost.step_spec(ctx, b, g + 1, chunks) if b else self.cost.step_mixed(0, 0, chunks)
        if self.lookup_on:         # prompt lookup (INV-22): the CPU's search of each row's context, nothing on the GPU
            lt = self.spec.lookup_s_per_token * ctx if b else 0.0
            return LeverStepCost(t.flops, t.bytes, t.time + lt, t.bound, t.compute_j + t.memory_j, t.compute_j,
                                 t.memory_j, t.comm_time, t.comm_j, lt, getattr(t, "stage_busy_s", 0.0))
        d = self.draft_cost
        parts = []
        if chunks:
            parts.append(d.step_mixed(0, 0, chunks))
        if b:
            for j in range(g):
                parts.append(d.decode_sum(ctx + j * b, b))
        time, flops, nbytes, ec, em, dt = t.time, t.flops, t.bytes, t.compute_j, t.memory_j, 0.0
        sb = getattr(t, "stage_busy_s", 0.0)
        for x in parts:
            time, flops, nbytes = time + x.time, flops + x.flops, nbytes + x.bytes
            ec, em, dt = ec + x.compute_j, em + x.memory_j, dt + x.time
            if sb:                 # brief INV-53 (pipeline overlap only): a draft pass is a ring traversal (its own stage-seconds) or, for a head, one stage busy
                sb += getattr(x, "stage_busy_s", 0.0) or x.time
        return LeverStepCost(flops, nbytes, time, t.bound, ec + em, ec, em, t.comm_time, t.comm_j, dt, sb)

    def after_decode(self, rows: list[Request]) -> None:
        if self.spec is not None:
            self.after_spec(rows)
            return
        now = self.env.now
        for r in rows:
            r.itls.append(now - r.last_token)
            r.tokens_out += 1
            r.last_token = now
            if r.tokens_out >= r.output_len:
                _remove(self.running, r)
                self.finish_row(r)

    def after_spec(self, rows: list[Request]) -> None:
        """Each row keeps its accepted drafts plus one token (at most what is left of its output)."""
        now, seed, a, g = self.env.now, self.spec.seed, self.alpha, self.gamma
        for r in rows:
            if r.rng is None:
                r.rng = seed_state(seed, r.rid)
            if self.lookup_on:
                r.rng, k = draw_accepted_lookup(r.rng, self.lookup_q)
            else:
                r.rng, k = draw_accepted(r.rng, a, g)
            n = min(k + 1, r.output_len - r.tokens_out)
            self.spec_rows += 1
            self.spec_tokens += n
            r.itls.append(now - r.last_token)
            for _ in range(n - 1):
                r.itls.append(0.0)
            r.tokens_out += n
            r.last_token = now
            if r.tokens_out >= r.output_len:
                _remove(self.running, r)
                self.finish_row(r)

    def chunked_step(self):
        self.grow()
        tau, cap = self.budget, self.batch_cap
        dec = [r for r in self.running if r.done_prompt >= r.target]
        nt, ctx = len(dec), sum(r.prompt_len + r.tokens_out for r in dec)
        if self.spec is not None:
            nt = len(dec) * (self.gamma + 1)
        part = []
        for r in self.running:
            if r.done_prompt < r.target and nt < tau:
                c = min(r.target - r.done_prompt, tau - nt)
                part.append((r, c))
                nt += c
        while self.queue and nt < tau and len(self.running) < cap and not self.swapped:
            r = self.try_admit()
            if r is None:
                break
            c = min(r.target - r.done_prompt, tau - nt)
            part.append((r, c))
            nt += c
        if not dec and not part:
            return False
        chunks = [(r.done_prompt, c, r.done_prompt + c == r.target) for r, c in part]
        pre = sum(c for _, c in part)
        self.computed_tokens += pre
        self.recompute_tokens += sum(c for r, c in part if r.tokens_out)
        if self.spec is None:
            cost = self.cost.step_mixed(ctx, len(dec), chunks)
        else:
            cost = self.spec_cost(ctx, len(dec), chunks)
        cost = self.finish_cost(cost, [r for r, c in part if r.done_prompt + c == r.target])
        rows = None
        if self.sim.attrib:
            w = 1 if self.spec is None else self.gamma + 1
            rows = [(r, w) for r in dec] + [(r, c) for r, c in part]
        self._emit = dec + [r for r, c in part if r.done_prompt + c == r.target]
        yield from self.sched_step(cost, f"step b={len(dec)} chunks={len(part)} tok={nt}", len(dec) + len(part), rows)
        self.after_decode(dec)
        for r, c in part:
            r.done_prompt += c
            if r.done_prompt == r.target:
                self.prefill_done(r)
        return True

    def boundary(self) -> None:
        """Called at every step boundary before scheduling (the decode pool takes in its hand-offs here)."""

    def run(self):
        while True:
            self.boundary()
            if self.swapped:
                self.swap_in()
            if self.policy == "chunked":
                stepped = yield from self.chunked_step()
                if not stepped:
                    yield from self.idle()
                continue
            if self.policy == "decode-priority" and self.running:
                yield from self.decode_all()
                continue
            batch = self.admit_prompts()
            if batch:
                yield from self.prefill_batch(batch)
            elif self.running:
                yield from self.decode_all()
            else:
                yield from self.idle()


# ──────────────────────────────────────── brief INV-18: per-stage pipeline ──
def pipeline_flow(sfree: list, lfree: list, t: float, stage_t, hop_ser: float, hop_lat: float) -> float:
    """Push one micro-batch through the stage servers and return the time it leaves the last one.

    Each stage is a server that works on one micro-batch at a time, in the order they entered; between two stages the stage link
    is held for ``hop_ser`` seconds (the activations over the link bandwidth) and the data then takes ``hop_lat`` more (latency,
    nothing held). ``sfree[s]`` and ``lfree[s]`` are when stage s and the link after it are next free; both are updated. Because
    every micro-batch visits the stages in the same order this is exactly what a queue at each stage would do (a flow shop with
    a fixed order), without an event per stage."""
    last = len(stage_t) - 1
    for s, ts in enumerate(stage_t):
        start = sfree[s] if sfree[s] > t else t
        t = start + ts
        sfree[s] = t
        if s < last:
            start = lfree[s] if lfree[s] > t else t
            t = start + hop_ser
            lfree[s] = t
            t += hop_lat
    return t


class StagedInstance(ScheduledInstance):
    """A colocated instance whose pipeline stages are separate servers (brief INV-18; ``Parallel.pipeline`` "stages", chunked
    batching, paged or other KV policy, recompute preemption, no speculative decoding, ``sched`` "none").

    The running rows are split into micro-batches of about ``len(decoding rows) / M`` rows (M = ``pp_microbatches``, default pp;
    at most ``pipeline_mb_rows``) that enter stage 1 one after another and move stage to stage, so different micro-batches occupy
    different stages at once. A launch happens whenever stage 1 is free (and ``pipeline_launch_s`` has passed since the last) and
    some row can step. Limits that bind, each counted:

    * per-token dependency: a row sits in at most one micro-batch; its next token cannot start stage 1 before its previous one has
      left the last stage (``inflight``, asserted at every launch);
    * micro-batch size: rows per micro-batch as above, and the prefill chunk each micro-batch carries is the step's token budget
      divided by M (at least half of it, so decode rows cannot starve prefill; ASSUMPTION);
    * KV capacity: ``kv_cap`` is the smallest of the stages' (``CostModel.kv_capacity_per_stage``, SRAM or the attached DRAM tier
      as the device puts it), shared by all rows; paged blocks are allocated at launch and a victim, if any, is never in flight;
    * stage link bandwidth and latency: in the stage times (``hop_ser``, ``hop_lat``).

    ``busy`` is the busiest stage's busy seconds, so ``busy / horizon`` is the bottleneck stage's utilisation (what the capacity
    estimate's utilisation limit should bind on); ``stage_busy`` the stage-seconds over all stages; ``active_s`` the seconds with at
    least one micro-batch in flight. Tool waits, prefix caching and the keep or swap KV policies are those of ``ScheduledInstance``;
    a swap's host-link seconds are added to the next micro-batch's latency and hold no stage (simplification)."""

    def __init__(self, sim: "Simulation", idx: int):
        par = sim.cfg.parallel_for("colocated")
        self.par, self.pp = par, par.pp
        self.kind_busy = [0.0, 0.0, 0.0]            # seconds busy of the first stage, of each middle stage, of the last stage
        super().__init__(sim, idx)
        if self.policy != "chunked":
            raise ValueError("pipeline stages is modelled with batch_policy='chunked' only")
        self.M = par.pp_microbatches if par.pp_microbatches > 1 else par.pp
        self.mb_cap, self.launch_s = par.pipeline_mb_rows, par.pipeline_launch_s
        self.sfree = [0.0] * par.pp
        self.lfree = [0.0] * (par.pp - 1)
        self.inflight: set[int] = set()
        self.n_mb = 0                           # micro-batches in flight
        self._mb_t = 0.0
        self.mb_area = 0.0                      # integral of micro-batches in flight over time
        self.next_launch = 0.0
        self.launches = 0
        self.launch_rows = 0                    # decode rows, summed over launches
        self.launch_tokens = 0
        self.active_s = 0.0
        self._active_until = 0.0
        self._acct_t = 0.0
        self._acct_dt = 0.0
        self.link_busy = 0.0                    # seconds one stage link was held (each boundary's link is held equally)
        self.fill_bins: dict[int, float] = {}   # sample-period bin of a launch -> stage-seconds it will use
        self.kv_blocked = 0                     # launches where the queue's head did not fit in KV memory
        self.row_blocked = 0                    # ... or the running-row limit was reached with work queued
        self.grow_deferred = 0                  # rows held back from a launch because no block could be freed
        self.kv_stage_caps = self.cost.kv_capacity_per_stage()

    @property
    def stage_busy_s(self) -> list:
        f, m, l = self.kind_busy
        return [f] + [m] * (self.pp - 2) + [l]

    @property
    def busy(self) -> float:
        return max(self.kind_busy if self.pp > 2 else (self.kind_busy[0], self.kind_busy[2]))

    @busy.setter
    def busy(self, v: float) -> None:        # the base class initialises it; it is derived here
        pass

    def _area(self, now: float) -> None:
        self.mb_area += self.n_mb * (now - self._mb_t)
        self._mb_t = now

    def grow_ready(self, rows: list[Request]) -> list[Request]:
        """Paged KV: each row about to step needs room for its context; free blocks by preempting the latest-arrived row
        that is not in a micro-batch. A row that cannot be given room waits (counted)."""
        if not self.paged:
            return rows
        gone: set[int] = set()
        keep = []
        for r in rows:
            if r.rid in gone:
                continue
            need = self.units(r.prompt_len + r.tokens_out - r.covered)
            if need <= r.alloc:
                keep.append(r)
                continue
            ok = True
            while not self.room(need - r.alloc):
                victims = [x for x in self.running if x.rid not in self.inflight]
                victim = victims[-1]
                self.preempt(victim)
                gone.add(victim.rid)
                if victim is r:
                    ok = False
                    self.grow_deferred += 1
                    break
            if ok:
                self.set_alloc(r, need)
                keep.append(r)
        return [r for r in keep if r.rid not in gone]

    def launch(self) -> bool:
        env, cfg = self.env, self.sim.cfg
        now = env.now
        ready, n_dec = [], 0
        for r in self.running:
            if r.done_prompt >= r.target:
                n_dec += 1
                if r.rid not in self.inflight:
                    ready.append(r)
        k = max(1, -(-n_dec // self.M))
        if self.mb_cap:
            k = min(k, self.mb_cap)
        dec = heapq.nsmallest(k, ready, key=lambda r: (r.last_token, r.rid)) if ready else []
        dec = self.grow_ready(dec)
        tau = max(1, self.budget // self.M)
        nt = len(dec)
        left = max(tau - nt, tau // 2)
        part = []
        for r in self.running:
            if left <= 0:
                break
            if r.done_prompt < r.target and r.rid not in self.inflight:
                c = min(r.target - r.done_prompt, left)
                part.append((r, c))
                left -= c
        while self.queue and left > 0 and len(self.running) < self.batch_cap and not self.swapped:
            r = self.try_admit()
            if r is None:
                self.kv_blocked += 1
                break
            c = min(r.target - r.done_prompt, left)
            part.append((r, c))
            left -= c
        if self.queue and len(self.running) >= self.batch_cap:
            self.row_blocked += 1
        if not dec and not part:
            return False
        for r in dec:
            assert r.rid not in self.inflight, "a row's next token cannot start before its previous one left the last stage"
        ctx = sum(r.prompt_len + r.tokens_out for r in dec)
        chunks = [(r.done_prompt, c, r.done_prompt + c == r.target) for r, c in part]
        pre = sum(c for _, c in part)
        self.computed_tokens += pre
        self.recompute_tokens += sum(c for r, c in part if r.tokens_out)
        cost = self.cost.step_mixed(ctx, len(dec), chunks)
        cost = self.finish_cost(cost, [r for r, c in part if r.done_prompt + c == r.target])
        extra = 0.0
        if self.swap_t:
            extra, self.swap_t = self.swap_t, 0.0
        st = cost.stage_t
        self._area(now)
        exit_t = pipeline_flow(self.sfree, self.lfree, now + cost.overhead + extra, st, cost.hop_ser, cost.hop_lat)
        used = cost.stage_busy_s
        self.kind_busy[0] += st[0]
        self.kind_busy[1] += st[1]
        self.kind_busy[2] += st[-1]
        self.stage_busy += used
        self.link_busy += cost.hop_ser
        self.launches += 1
        self.launch_rows += len(dec)
        self.launch_tokens += len(dec) + pre
        self.steps += 1
        self.flops += cost.flops
        self.bytes += cost.bytes
        self.batch_sum += len(dec) + len(part)
        self.account_power(cost.time, cost.compute_j, cost.memory_j, cost.bound)
        self.comm_time += cost.comm_time
        self.comm_j += cost.comm_j
        if cost.bound == "compute":
            self.compute_bound_time += used
        b = int(now / cfg.sample_dt)
        self.fill_bins[b] = self.fill_bins.get(b, 0.0) + used
        lo = now if now > self._active_until else self._active_until
        if exit_t > lo:
            self.active_s += exit_t - lo
            self._active_until = exit_t
        self._acct_dt += now - self._acct_t        # the time integrals of ``account`` run over the wall time between launches,
        self._acct_t = now                         # folded in every 64 launches (a cheap approximation of the per-step update)
        if self.launches % 64 == 0:
            self.account(self._acct_dt)
            self._acct_dt = 0.0
        if self.sim.attrib:
            w = [(r, 1) for r in dec] + [(r, c) for r, c in part]
            total = sum(x for _, x in w)
            ds = used * self.par.tp
            for x, wt in w:
                x.energy_j += cost.energy * wt / total
                x.dev_s += ds * wt / total
        for r in dec:
            self.inflight.add(r.rid)
        for r, _ in part:
            self.inflight.add(r.rid)
        self.n_mb += 1
        ev = env.timeout(exit_t - now)
        ev.callbacks.append(lambda _e, d=dec, p=part: self.complete(d, p))
        if self.sim.tracer.enabled:
            self.sim.tracer.span(self.name, "step", f"mb d={len(dec)} c={len(part)}", now, exit_t - now)
        self.next_launch = now + self.launch_s
        return True

    def complete(self, dec: list[Request], part: list) -> None:
        self._area(self.env.now)
        self.n_mb -= 1
        for r in dec:
            self.inflight.discard(r.rid)
        for r, _ in part:
            self.inflight.discard(r.rid)
        self.after_decode(dec)
        for r, c in part:
            r.done_prompt += c
            if r.done_prompt == r.target:
                self.prefill_done(r)
        if self._wake is not None and not self._wake.triggered:
            self._wake.succeed()

    def run(self):
        env = self.env
        while True:
            self.boundary()
            if env.now < self.next_launch:
                yield env.timeout(self.next_launch - env.now)
            if self.sfree[0] > env.now:
                yield env.timeout(self.sfree[0] - env.now)
            if self.launch():
                continue
            yield from self.idle()


class ScheduledPrefillInstance(ScheduledInstance):
    """A prefill-pool instance with the levers (brief 20A2; disaggregated mode with ``SimConfig.scheduled``).

    It holds prompt KV only, in the same units as the colocated scheduler (blocks when paged), with no watermark:
    a request's prompt KV from admission until its hand-off has been transferred, plus the prefix cache. Batching:
    whole prompts up to the token budget (prefill-priority; decode-priority is the same here, there being no decode
    rows) or Sarathi-style chunks of the budget. Prefix caching skips the cached part of a prompt; the segments it
    computes are cached, but not the request's output (generated on the decode pool), so a session's next turn
    recomputes the previous reply. Endpoint KV compression runs after the step that finishes a prompt.
    """

    role = "prefill"

    def __init__(self, sim: "Simulation", idx: int):
        super().__init__(sim, idx)
        self.batch_cap = 1 << 62               # no decode batch here
        self.watermark = 0
        if self.policy == "decode-priority":
            self.policy = "prefill-priority"
        self.held: dict[int, tuple] = {}       # rid -> (units, pinned segments) until the hand-off lands
        if sim.cfg.prefill_pool_budget is not None:
            self.budget = sim.cfg.prefill_pool_budget

    def load(self) -> float:
        # as PrefillInstance: queued prompts plus those admitted and not yet finished
        return sum(r.prompt_len for r in self.queue) + sum(r.prompt_len for r in self.running)

    def full_need(self, r: Request) -> int:
        return self.units(r.prompt_len)

    def admit_need(self, r: Request, hit: int) -> int:
        return self.units(r.target - hit)

    def finish_cost(self, cost, finishing: list[Request]):
        if self.sim.cfg.kv_compression is not None and finishing:
            return self.sim.endpoint_compress(self.cost, cost, finishing)
        return cost

    def prefill_done(self, r: Request) -> None:
        self.insert_chain(r)
        self.emit_first_token(r)
        _remove(self.running, r)
        if self.sim.cfg.prefill_affinity:
            self.sim.pf_of[r.rid] = self
        if r.output_len <= 1:
            self.release(r)
            self.sim.finish(r)
            return
        self.held[r.rid] = (r.alloc, r.nodes)
        r.alloc, r.nodes, r.covered = 0, [], 0
        self.sim.handoff(r, self)

    def free_held(self, r: Request) -> None:
        """The hand-off has landed on the decode pool: free its prompt KV and unpin its segments."""
        units, nodes = self.held.pop(r.rid)
        self.kv_used -= units
        now = self.env.now
        for n in nodes:
            self.cache.unref(n, now)
        if self._wake is not None and not self._wake.triggered:
            self._wake.succeed()


class ScheduledDecodeInstance(ScheduledInstance):
    """A decode-pool instance with the levers (brief 20A2; disaggregated mode with ``SimConfig.scheduled``).

    A prefilled request waits in ``inbox`` (its KV still on the prefill instance) until this instance can allocate
    its KV (the policy's reservation, or the prompt's blocks plus the watermark when paged; nothing new while
    anything is swapped out); then its transfer starts, so the hand-off never lands without room. Landed requests
    join the running batch at the next step boundary. From there it is the colocated scheduler: paged rows grow,
    the latest arrival is preempted when blocks run out, by swap to host memory or by recompute here (the queue
    holds only recomputes, prefilled again under the batching policy). No prefix cache on decode.
    """

    role = "decode"

    def __init__(self, sim: "Simulation", idx: int):
        super().__init__(sim, idx)
        self.cache = None                      # prefix caching is the prefill pool's
        self.inbox: deque = deque()            # (request, prefill instance) waiting for room here
        self.landed: list[Request] = []        # transferred, waiting for a step boundary and a batch slot
        self.inflight = 0

    def load(self) -> float:
        return len(self.inbox) + self.inflight + len(self.landed) + super().load()

    def offer(self, r: Request, src: "ScheduledPrefillInstance") -> None:
        self.inbox.append((r, src))
        self.pull()

    def pull(self) -> None:
        while self.inbox and not self.swapped:
            r, src = self.inbox[0]
            need = self.admit_need(r, 0)
            if not self.room(need + self.watermark):
                break
            self.inbox.popleft()
            r.alloc = 0
            self.set_alloc(r, need)
            self.inflight += 1
            self.env.process(self.sim.kv_transfer(r, src, self))

    def land(self, r: Request) -> None:
        self.inflight -= 1
        self.landed.append(r)
        if self._wake is not None and not self._wake.triggered:
            self._wake.succeed()

    def boundary(self) -> None:
        self.pull()
        now = self.env.now
        while self.landed and len(self.running) < self.batch_cap:
            r = self.landed.pop(0)
            r.decode_start = now
            r.done_prompt = r.prompt_len
            r.base_out = r.tokens_out
            self.running.append(r)
            self.running.sort(key=_by_arrival)


def _remove(rows: list, r: Request) -> None:
    """Remove by identity (Request equality compares every field)."""
    for i, x in enumerate(rows):
        if x is r:
            del rows[i]
            return


def _by_arrival(r: Request):
    return (r.arrival, r.rid)


# ──────────────────────────────────────────────────────────── simulation ──
@dataclass
class LinkStats:
    busy: float = 0.0
    bytes: float = 0.0               # bytes on the link (after any compression)
    transfers: int = 0
    wait: float = 0.0
    energy: float = 0.0              # the link's own energy
    handoff_bytes: float = 0.0       # hand-off bytes before compression
    hidden: float = 0.0              # brief INV-50 (kv_stream): transfer seconds that ran under the prefill


@dataclass
class SimResult:
    cfg: SimConfig
    requests: list[Request]
    instances: list[Instance]
    link: LinkStats
    horizon: float
    in_system_area: float                       # ∫ N(t) dt, for Little's law
    samples: list[dict] = field(repr=False, default_factory=list)
    trace: dict | None = field(repr=False, default=None)
    rejected: list[Request] = field(default_factory=list)
    host: HostStats | None = field(default=None, repr=False)     # brief INV-37


class Simulation:
    def __init__(self, cfg: SimConfig, workload: list[Request]):
        if cfg.quantised or cfg.speculative is not None or cfg.model.is_moe or any(
                cfg.parallel_for(r) is not None for r in ("prefill", "decode", "colocated")):
            self.check_levers_2(cfg)
        if cfg.quantised:          # the weights and KV cache in their storage formats, everywhere
            cfg = replace(cfg, model=replace(cfg.model, weight_bytes=QUANT_FORMATS[cfg.weight_format],
                                             kv_bytes=QUANT_FORMATS[cfg.kv_format]))
        self.cfg = cfg
        self.draft_model, self.draft_resident = self.make_draft(cfg)
        self.env = simpy.Environment()
        self.cost = self.cost_for("colocated") if cfg.lever_summary is None else None
        self.tracer = Tracer(enabled=cfg.trace)
        self.requests = workload
        self.rejected: list[Request] = []
        self.done = self.env.event()
        self.n_done = 0
        self.n_in_system = 0
        self._area, self._area_t = 0.0, 0.0
        self.samples: list[dict] = []
        # closed-loop sessions (Request.after): released when their predecessor finishes
        self.successor = {r.after: r for r in workload if r.after is not None}
        self.pf_of: dict[int, "ScheduledPrefillInstance"] = {}      # brief INV-50 (prefill_affinity): the prefill instance that served a request
        # agent sessions (brief INV-02): sub-agents released by a spawning step, and joins that wait for sub-agents
        self.spawned: dict[int, list[Request]] = {}
        self.joins: dict[int, list[Request]] = {}
        self.pending: dict[int, int] = {}
        self.dead: set[int] = set()
        for r in workload:
            if r.spawn_of is not None:
                self.spawned.setdefault(r.spawn_of, []).append(r)
            if r.after_all:
                self.pending[r.rid] = len(r.after_all) + (1 if r.after is not None else 0)
                for x in r.after_all:
                    self.joins.setdefault(x, []).append(r)
        self.agent = bool(self.spawned or self.pending) or any(r.task is not None for r in workload)
        if self.spawned:
            self.roots = [r for r in workload if r.after is None and r.spawn_of is None]
        else:
            self.roots = [r for r in workload if r.after is None] if self.successor else workload
        if (self.successor or self.spawned) and cfg.fast_forward:
            raise ValueError("closed-loop sessions (Request.after) need exact finish times: not with fast_forward")

        if cfg.kv_compression is not None and cfg.mode != "disagg":
            raise ValueError("kv_compression compresses the prefill-to-decode hand-off: mode='disagg' only")
        ced_on_decode = cfg.model.is_ced and cfg.model.ced_replay_on == "decode"
        if ced_on_decode and cfg.mode != "disagg":
            raise ValueError("ced_replay_on='decode' splits prefill across the two pools: mode='disagg' only")
        if ced_on_decode and cfg.fast_forward:
            raise ValueError("fast_forward does not model the CED replay step on decode")
        if cfg.sched not in SCHED_MODES:
            raise ValueError(f"unknown sched {cfg.sched!r} (one of {', '.join(SCHED_MODES)})")
        if cfg.sched != "none" and cfg.fast_forward:
            raise ValueError("sched host, onchip and overlapped charge a decision per step: not with fast_forward")
        self.scheduled = cfg.scheduled
        self.host_cfg = cfg.host_cpu
        self.host_pool = self.host_stats = None
        if self.host_cfg is not None:
            if not self.scheduled or cfg.mode != "colocated" or cfg.sched != "none" or cfg.fast_forward or (
                    cfg.parallel_for("colocated") is not None and cfg.parallel_for("colocated").staged):
                raise ValueError("host_cpu needs scheduled colocated instances, sched 'none', no fast_forward and no staged pipeline")
            if self.host_cfg.mask not in ("structured", "all", "none"):
                raise ValueError("host_cpu.mask is 'structured', 'all' or 'none'")
        self.attrib = self.agent          # attribute each step's energy and device-seconds to its requests
        if self.scheduled:
            self.check_levers(cfg)
        if cfg.mode == "disagg" and self.scheduled:
            self.prefill = [ScheduledPrefillInstance(self, i) for i in range(cfg.n_prefill)]
            self.decode = [ScheduledDecodeInstance(self, i) for i in range(cfg.n_decode)]
            self.instances = self.prefill + self.decode
        elif cfg.mode == "disagg":
            self.prefill = [PrefillInstance(self, i) for i in range(cfg.n_prefill)]
            dec = FastDecodeInstance if cfg.fast_forward else DecodeInstance
            if ced_on_decode:
                dec = CedDecodeInstance
            self.decode = [dec(self, i) for i in range(cfg.n_decode)]
            self.instances: list[Instance] = self.prefill + self.decode
        elif cfg.mode == "colocated":
            cls = ScheduledInstance if self.scheduled else ColocatedInstance
            if cfg.parallel_for("colocated") is not None and cfg.parallel_for("colocated").staged:
                cls = StagedInstance                  # brief INV-18
            self.colocated = [cls(self, i) for i in range(cfg.n_colocated)]
            self.instances = list(self.colocated)
        else:
            raise ValueError(f"unknown mode {cfg.mode!r}")
        self.link = simpy.Resource(self.env, capacity=cfg.link.channels)
        self.link_stats = LinkStats()
        if self.host_cfg is not None:
            n_acc = sum(i.cost.n_devices for i in self.instances)
            self.host_pool = simpy.Resource(self.env, capacity=self.host_cfg.cores_for(n_acc))
            self.host_stats = HostStats(self.host_pool.capacity)
        self.env.process(self.arrivals())
        self.env.process(self.sampler())

    @staticmethod
    def check_levers(cfg: SimConfig) -> None:
        """The scheduled levers: models without CED only, valid names, no cache with swap; in disaggregated
        mode not on the fast path, and no speculative draft KV through hand-off compression."""
        if cfg.batch_policy not in BATCH_POLICIES:
            raise ValueError(f"unknown batch_policy {cfg.batch_policy!r}")
        if cfg.kv_policy not in KV_POLICIES:
            raise ValueError(f"unknown kv_policy {cfg.kv_policy!r}")
        if cfg.preemption not in ("recompute", "swap"):
            raise ValueError(f"unknown preemption {cfg.preemption!r}")
        if cfg.model.is_ced:
            raise ValueError("the scheduling levers (batch_policy, max_num_batched_tokens, kv_policy, prefix_caching, "
                             "speculative) are modelled for models without CED only")
        if cfg.fast_forward and cfg.mode == "disagg":
            raise ValueError("fast_forward is the plain decode instance's fast path: not with the scheduling levers")
        if cfg.mode == "disagg" and cfg.speculative is not None and cfg.kv_compression is not None:
            raise ValueError("speculative decoding with KV hand-off compression is not modelled (the draft's KV "
                             "would cross uncompressed)")
        if cfg.kv_block_size < 1 or (cfg.max_num_batched_tokens is not None and cfg.max_num_batched_tokens < 1):
            raise ValueError("kv_block_size and max_num_batched_tokens must be at least 1")
        if cfg.tool_wait_kv not in TOOL_WAIT_KV:
            raise ValueError(f"unknown tool_wait_kv {cfg.tool_wait_kv!r} (one of {', '.join(TOOL_WAIT_KV)})")
        if cfg.decode_resident and (cfg.mode != "disagg" or cfg.tool_wait_kv == "discard"):
            raise ValueError("decode_resident keeps a session's KV on the decode pool: mode='disagg' with tool_wait_kv keep, swap or adaptive")
        if cfg.tool_wait_kv != "discard" and cfg.mode != "colocated" and not cfg.decode_resident:
            raise ValueError("tool_wait_kv keep, swap and adaptive park a session's KV on the instance that served it: "
                             "colocated mode only (disaggregated pools discard it, or restore it from the prefill "
                             "pool's prefix cache)")
        if cfg.prefix_caching and cfg.kv_policy == "paged" and cfg.preemption == "swap":
            raise ValueError("prefix caching with swap preemption is not modelled: use preemption='recompute'")

    @staticmethod
    def check_levers_2(cfg: SimConfig) -> None:
        """Brief 20A2's cost-model levers and speculative decoding: what is not modelled raises here."""
        m = cfg.model
        for k in ("weight_format", "kv_format", "compute_format"):
            if getattr(cfg, k) not in QUANT_FORMATS:
                raise ValueError(f"unknown {k} {getattr(cfg, k)!r} (one of {', '.join(QUANT_FORMATS)})")
        if cfg.compute_format not in ("bf16", cfg.weight_format):
            raise ValueError("compute_format is 'bf16' (weight-only: dequantised before the multiply) or the weight "
                             "format itself (W8A8, W4A4)")
        if cfg.quantised and m.is_ced:
            raise ValueError("weight and KV formats are modelled for models without CED only")
        if cfg.kv_format != "bf16" and cfg.kv_compression is not None:
            raise ValueError("KV hand-off compression assumes a BF16 KV cache: not with kv_format != 'bf16'")
        if cfg.fast_forward and cfg.mode == "disagg":
            raise ValueError("fast_forward is the plain decode instance's fast path: not with parallelism, "
                             "quantisation, speculative decoding or mixture-of-experts models")
        for role in ("prefill", "decode", "colocated"):          # brief INV-18: the per-stage pipeline is colocated, chunked only
            par = cfg.parallel_for(role)
            if par is not None and par.staged:
                if cfg.mode != "colocated":
                    raise ValueError("Parallel.pipeline='stages' is modelled in colocated mode only")
                if cfg.batch_policy != "chunked":
                    raise ValueError("Parallel.pipeline='stages' needs batch_policy='chunked'")
                if cfg.speculative is not None or cfg.sched != "none" or cfg.preemption == "swap" or cfg.fast_forward:
                    raise ValueError("Parallel.pipeline='stages' is not modelled with speculative decoding, a scheduling "
                                     "placement, swap preemption or fast_forward")
        sp = cfg.speculative
        if sp is not None:
            if sp.drafter not in ("head", "lookup"):
                raise ValueError(f"unknown drafter {sp.drafter!r} (one of head, lookup)")
            if sp.drafter == "lookup" and not (0.0 <= sp.ngram_share <= 1.0 and sp.lookup_s_per_token >= 0.0):
                raise ValueError("the lookup drafter needs 0 <= ngram_share <= 1 and lookup_s_per_token >= 0")
            if sp.drafter == "lookup" and sp.curve not in ("power", "linear"):
                raise ValueError(f"unknown acceptance curve {sp.curve!r} (one of power, linear)")
            if sp.gamma < 1 or not 0.0 <= sp.alpha <= 1.0:
                raise ValueError("speculative decoding needs gamma >= 1 and 0 <= alpha <= 1")
            if sp.drafter == "lookup":
                pass                              # no draft model: nothing else to check
            elif sp.draft != "mtp" and sp.draft not in MODELS:
                raise ValueError(f"unknown draft model {sp.draft!r} (a MODELS key or 'mtp')")
            if sp.drafter == "head" and sp.draft != "mtp" and MODELS[sp.draft].vocab != m.vocab:
                raise ValueError(f"draft {sp.draft} has a {MODELS[sp.draft].vocab}-token vocabulary, the target "
                                 f"{m.vocab}: speculative decoding needs the same one")
            if not sp.on_parallel and any(p is not None and p.pp > 1 for p in (cfg.parallel, cfg.prefill_parallel, cfg.decode_parallel)):
                raise ValueError("speculative decoding with pipeline parallelism is not modelled (opt in with Speculative.on_parallel, brief INV-53)")

    @staticmethod
    def make_draft(cfg: SimConfig) -> tuple[ModelSpec | None, float]:
        """The speculative draft (in the target's storage formats) and the bytes of weights it adds."""
        sp = cfg.speculative
        if sp is None or sp.drafter == "lookup":
            return None, 0.0
        m = cfg.model
        if sp.draft == "mtp":            # one more layer of the target; embedding and LM head shared
            d = replace(m, name=f"{m.name} MTP head", n_layers=1)
            per = (d.moe_fixed_params_per_layer + d.n_experts * d.expert_params) if d.is_moe else d.params_per_layer
            return d, per * d.weight_bytes
        d = replace(MODELS[sp.draft], weight_bytes=m.weight_bytes, kv_bytes=m.kv_bytes)
        return d, d.weight_bytes_total

    def cost_for(self, role: str, draft: bool = False) -> CostModel:
        """Each pool gets its own cost model, so pools can have different power caps and,
        with ``prefill_device`` / ``decode_device``, different hardware. Brief 20A2: the pool's parallelism,
        compute format and speculative draft; ``draft=True`` prices the draft model itself (no step overhead,
        no parallelism: it runs as one device of the instance's size)."""
        cfg = self.cfg
        cap = {"prefill": cfg.prefill_power_cap_w, "decode": cfg.decode_power_cap_w}.get(role)
        dev, n = cfg.pool(role)
        if cfg.lever_summary is None:
            return CostModel(cfg.model, dev, n, effective_step_overhead(dev, cfg.step_overhead),
                             power_cap_w=cap if cap is not None else cfg.power_cap_w, dvfs=cfg.dvfs,
                             prefill_only=role == "prefill")
        kw = {}
        if cfg.compute_format != "bf16":
            sp = dev.format_speedup(cfg.compute_format)
            if sp is None:
                raise ValueError(f"{role} pool: {dev.name} has no {cfg.compute_format} units (use compute_format='bf16' "
                                 f"for weight-only {cfg.weight_format})")
            kw["compute_speedup"] = sp
        if draft:
            dpar = cfg.parallel_for(role)
            if cfg.speculative.on_parallel and dpar is not None:       # brief INV-53: the draft on the target's layout
                if cfg.speculative.draft == "mtp":                     # one layer: one stage's tp devices, no ring traversal
                    dpar, n = replace(dpar, pp=1, pp_microbatches=1, pipeline="off"), dpar.tp
                dm = self.draft_model
                if dm.n_layers % dpar.pp:      # layers not divisible into the stages: the nearest multiple of the stage count (within a few per cent of the draft's work)
                    dm = replace(dm, n_layers=max(dpar.pp, round(dm.n_layers / dpar.pp) * dpar.pp))
                dpar.check(dm, n, f"{role} pool draft")
                kw["parallel"] = dpar
                return CostModel(dm, dev, n, 0.0, power_cap_w=cap if cap is not None else cfg.power_cap_w, dvfs=cfg.dvfs, **kw)
            return CostModel(self.draft_model, dev, n, 0.0, power_cap_w=cap if cap is not None else cfg.power_cap_w,
                             dvfs=cfg.dvfs, **kw)
        par = cfg.parallel_for(role)
        if par is not None:
            par.check(cfg.model, n, f"{role} pool")
            kw["parallel"] = par
        if self.draft_model is not None:
            kw["draft"], kw["draft_resident_bytes"] = self.draft_model, self.draft_resident
        return CostModel(cfg.model, dev, n, effective_step_overhead(dev, cfg.step_overhead),
                         power_cap_w=cap if cap is not None else cfg.power_cap_w, dvfs=cfg.dvfs,
                         prefill_only=role == "prefill", **kw)

    def endpoint_compress(self, cm: CostModel, cost, batch: list[Request]):
        """Compress each request's hand-off on the prefill GPU after the step."""
        c, m = self.cfg.kv_compression, self.cfg.model
        if c.ratio == 1.0 and not c.ops_per_value:
            return cost                       # "none": nothing to do
        ops = nbytes = 0.0
        for r in batch:
            if r.output_len <= 1 and not cm.encoder_only:
                continue                      # finished at prefill: nothing to hand off
            hb = m.handoff_bytes(r.prompt_len)
            ops += c.ops(hb, m.kv_bytes)
            nbytes += hb + hb / c.ratio      # read the KV, write the compressed copy
        return cm.compress_pass(cost, ops, nbytes) if nbytes else cost

    # ── population accounting (exact time-average for Little's law) ──────
    def _population(self, delta: int) -> None:
        now = self.env.now
        self._area += self.n_in_system * (now - self._area_t)
        self._area_t = now
        self.n_in_system += delta

    def finish(self, r: Request, t: float | None = None) -> None:
        r.finish = self.env.now if t is None else t
        self._population(-1)
        self.n_done += 1
        if self.successor:
            nxt = self.successor.get(r.rid)
            if nxt is not None and r.n_calls and (self.cfg.early_dispatch or self.cfg.tool_host_s):
                # brief INV-09: the wait is the tool's execution less what overlapped the decode, plus the host round trip
                lead_s = 0.0
                if self.cfg.early_dispatch and r.output_len > 1 and r.first_token is not None:
                    lead_s = r.lead_tokens * (r.finish - r.first_token) / (r.output_len - 1)
                r.host_s = self.cfg.tool_host_s * r.n_calls
                nxt.think = max(0.0, r.tool_exec_s - lead_s) + r.host_s
            if nxt is not None:
                ev = self._tool_wait(nxt.think)
                if nxt.rid in self.pending:       # a join: also waits for its sub-agents
                    ev.callbacks.append(lambda _e, x=nxt: self._dependency_met(x))
                else:
                    ev.callbacks.append(lambda _e, x=nxt: self._release(x))
        if self.agent:
            for c in self.spawned.get(r.rid, ()):
                ev = self._tool_wait(c.think)
                ev.callbacks.append(lambda _e, x=c: self._release(x))
            for j in self.joins.get(r.rid, ()):
                self._dependency_met(j)
        if self.n_done + len(self.rejected) == len(self.requests):
            self.done.succeed()

    # ── processes ────────────────────────────────────────────────────────
    def arrivals(self):
        for r in self.roots:
            yield self.env.timeout(max(0.0, r.arrival - self.env.now))
            self.arrive(r)

    def _hold(self, dur: float, kind: str):
        """Brief INV-37: ``dur`` seconds on one host core (queueing for it first)."""
        with self.host_pool.request() as rq:
            yield rq
            yield self.env.timeout(dur)
        self.host_stats.busy[kind] += dur
        sec = int(self.env.now)
        self.host_stats.per_second[sec] = self.host_stats.per_second.get(sec, 0.0) + dur

    def host_job(self, serial: float, nm: int):
        """One engine step's host work: the serial part on one core and, in parallel, ``nm`` grammar masks over at most ``mask_threads`` cores."""
        hc = self.host_cfg
        evs = [self.env.process(self._hold(serial, "step"))]
        if nm > 0 and hc.mask_s_per_token > 0:
            k = min(hc.mask_threads, nm)
            evs += [self.env.process(self._hold(nm * hc.mask_s_per_token / k, "mask")) for _ in range(k)]
        yield simpy.AllOf(self.env, evs)

    def _call_work(self, r: Request):
        """A call's tokenisation and prefix hashing run before the request can be queued for an engine."""
        hc, t0 = self.host_cfg, self.env.now
        yield self.env.process(self._hold(hc.call_base_s + r.prompt_len * (hc.tokenise_s_per_token + hc.hash_s_per_token), "call"))
        self.host_stats.calls += 1
        self.host_stats.call_delay_s += self.env.now - t0
        r.cpu_s += self.env.now - t0
        self._route(r)

    def _tool_wait(self, think: float):
        """The event a tool wait of ``think`` seconds ends with. On the same host (``tool_cpu_share`` above 0) the tool needs a core
        for that share of its wait, so a busy host stretches the wait."""
        hc = self.host_cfg
        if hc is None or hc.tool_cpu_share <= 0.0 or think <= 0.0:
            return self.env.timeout(think)
        return self.env.process(self._tool_proc(think))

    def _tool_proc(self, think: float):
        t0 = self.env.now
        yield self.env.process(self._hold(think * self.host_cfg.tool_cpu_share, "tool"))
        rest = think - (self.env.now - t0)
        self.host_stats.tools += 1
        self.host_stats.tool_delay_s += max(0.0, -rest)
        if rest > 0.0:
            yield self.env.timeout(rest)

    def arrive(self, r: Request) -> None:
        self._population(+1)
        if self.host_cfg is not None:
            self.env.process(self._call_work(r))
            return
        self._route(r)

    def _route(self, r: Request) -> None:
        if self.scheduled:
            if self.cfg.mode == "disagg":
                pf, dc = self.prefill[0], self.decode[0]
                if dc.full_need(r) > dc.kv_cap or pf.full_need(r) > pf.kv_cap:
                    self._reject(r)
                    return
                if r.after is not None and self.cfg.decode_resident:     # brief INV-50: the tool-result prefill runs where the KV is parked
                    for i in self.decode:
                        if r.after in i.parked:
                            i.submit(r)
                            return
                if r.after is not None and self.cfg.prefill_affinity and r.after in self.pf_of:
                    self.pf_of[r.after].submit(r)
                    return
                min(self.prefill, key=lambda i: i.load()).submit(r)
                return
            inst = self.colocated[0]
            if inst.full_need(r) > inst.kv_cap:
                self._reject(r)
                return
            if r.after is not None and self.cfg.tool_wait_kv != "discard":    # KV parked by the previous step
                for i in self.colocated:
                    if r.after in i.parked:
                        i.submit(r)
                        return
            min(self.colocated, key=lambda i: i.load()).submit(r)
            return
        units = r.prompt_len + r.output_len
        if self.cfg.mode == "disagg":
            if units > self.decode[0].kv_cap:
                self._reject(r)
                return
            min(self.prefill, key=lambda i: i.load()).submit(r)
        else:
            if units > self.colocated[0].kv_cap:
                self._reject(r)
                return
            min(self.colocated, key=lambda i: i.load()).submit(r)

    def _release(self, r: Request) -> None:
        """A closed-loop turn: it arrives now, ``think`` seconds after its predecessor finished."""
        r.arrival = self.env.now
        self.arrive(r)

    def _dependency_met(self, x: Request) -> None:
        """One of the things a join waits for (its tool wait, a sub-agent's last step) is done."""
        self.pending[x.rid] -= 1
        if self.pending[x.rid] == 0 and x.rid not in self.dead:
            self._release(x)

    def _reject(self, r: Request) -> None:
        self._population(-1)
        self.rejected.append(r)
        if self.agent:
            self._reject_dependants(r)
        else:
            nxt = self.successor.get(r.rid)
            while nxt is not None:                # its later turns can never be sent
                self.rejected.append(nxt)
                nxt = self.successor.get(nxt.rid)
        if self.n_done + len(self.rejected) == len(self.requests):
            self.done.succeed()

    def _reject_dependants(self, r: Request) -> None:
        """Everything that can now never be released: later steps, sub-agents it would spawn, steps that join it."""
        stack = [r]
        self.dead.add(r.rid)
        while stack:
            x = stack.pop()
            deps = [self.successor.get(x.rid)] + self.spawned.get(x.rid, []) + self.joins.get(x.rid, [])
            for d in deps:
                if d is not None and d.rid not in self.dead:
                    self.dead.add(d.rid)
                    self.rejected.append(d)
                    stack.append(d)

    def transfer(self, r: Request) -> tuple[float, float, float]:
        """(seconds, bytes on the link, link joules)."""
        link, c, m = self.cfg.link, self.cfg.kv_compression, self.cfg.model
        nbytes = m.handoff_bytes(r.prompt_len)
        if self.draft_model is not None:      # speculative decoding: the draft's KV crosses too
            nbytes = nbytes + r.prompt_len * self.draft_model.kv_bytes_per_token
        if c is not None:                     # compressed on the GPU already
            nbytes = nbytes / c.ratio
        return link.transfer_time(nbytes), nbytes, nbytes * 8 * link.pj_per_bit * 1e-12

    def handoff(self, r: Request, src: "ScheduledPrefillInstance") -> None:
        """Brief 20A2: a prefilled request goes to the least-loaded decode instance, which pulls its KV when it
        has room for it."""
        min(self.decode, key=lambda i: i.load()).offer(r, src)

    def kv_transfer(self, r: Request, src=None, dst=None):
        stats = self.link_stats
        with self.link.request() as grant:
            yield grant
            r.kv_start = self.env.now
            stats.wait += r.kv_start - r.handoff_start
            t, nbytes, joules = self.transfer(r)
            if self.cfg.kv_stream and r.prefill_start is not None:      # brief INV-50: layer by layer under the prefill
                last = self.cfg.link.latency + (t - self.cfg.link.latency) / self.cfg.model.n_layers
                t_eff = max(last, t - max(0.0, r.handoff_start - r.prefill_start))
                stats.hidden += t - t_eff
                t = t_eff
            yield self.env.timeout(t)
        stats.busy += t
        stats.bytes += nbytes
        stats.transfers += 1
        stats.energy += joules
        if self.cfg.kv_compression is not None:
            stats.handoff_bytes += self.cfg.model.handoff_bytes(r.prompt_len)
        r.kv_ready = self.env.now
        self.tracer.span("kv-link", "kv", f"kv r{r.rid} {nbytes / 1e6:.0f} MB", r.kv_start, t)
        if dst is not None:                   # scheduled pools: the decode instance reserved room before the pull
            src.free_held(r)
            dst.land(r)
            return
        min(self.decode, key=lambda i: i.load()).submit(r)

    def sampler(self):
        while True:
            row = {"t": self.env.now, "in_system": self.n_in_system,
                   "link_queue": len(self.link.queue), "link_busy": self.link.count}
            for inst in self.instances:
                row[f"{inst.name}.queue"] = len(inst.queue)
                row[f"{inst.name}.running"] = len(inst.running)
                row[f"{inst.name}.kv"] = inst.kv_used / inst.kv_cap
            self.samples.append(row)
            self.tracer.counter("population", {"in_system": self.n_in_system,
                                               "link_queue": len(self.link.queue)}, self.env.now)
            yield self.env.timeout(self.cfg.sample_dt)

    def run(self) -> SimResult:
        self.env.run(until=self.done)
        self._population(0)
        res = SimResult(self.cfg, self.requests, self.instances, self.link_stats,
                        self.env.now, self._area, self.samples,
                        self.tracer.export() if self.cfg.trace else None, self.rejected)
        res.host = self.host_stats
        return res


def simulate(cfg: SimConfig, workload: list[Request]) -> SimResult:
    """Convenience wrapper: build, run, return. ``workload`` is mutated in place."""
    return Simulation(cfg, workload).run()
