# Disaggregated_Inference_Sim

A [SimPy](https://simpy.readthedocs.io/) discrete-event simulator of
**prefill/decode-disaggregated LLM serving**, built as the companion code for the
[LLM Inference Simulators](https://github.com/BrendanJamesLynskey/LLM_Hub_Inference_Simulators)
presentation series.

The goal is **learnability**: a small, readable, fully tested simulator that
shows how a serious architecture simulator is structured. It has a pluggable cost
model, a discrete-event engine, passive probes, metrics with hot-spot attribution,
Chrome traces, an exact accelerated path, and a test ladder from unit tests to
queueing theory.

* Roofline cost model for prefill and decode (Llama-3-8B/70B; H100, A100 and later
  parts; NVLink, PCIe, InfiniBand and Ethernet links).
* Prefill pool → shared KV-transfer link → decode pool with continuous batching
  and KV-capacity admission; a colocated (vLLM-v0 style) baseline on the same GPUs.
* TTFT / TPOT / ITL / E2E percentiles, goodput and SLO attainment, utilisation,
  MFU/MBU, a per-stage latency breakdown, and **hot-spot attribution**.
* **Power and energy**: static power plus pJ per FLOP, per HBM byte and per link bit;
  DVFS and per-pool power caps as a third "power roof"; average and peak power,
  joules per token and the static/compute/memory/link energy split.
* Chrome trace-event export for [Perfetto](https://ui.perfetto.dev).
* An **exact fast path** (2.0–2.5× faster, bit-identical results) and experiment
  accelerators: analytic capacity bounds, bisection search, and parallel sweeps.
* **Heterogeneous pools** (added 2026-10-04): a device and device count per pool
  (`--prefill-device h100 --decode-device a100`), the Splitwise idea.
* **KV hand-off compression and PPA** (added 2026-10-04): fp8 / fp4 compression of the KV hand-off on the
  prefill GPU (`--kv-compress`), an elementwise pass with its own roofline time and energy; PPA (area, silicon cost,
  perf/W, perf/mm², perf/$) with FHE_Accelerator_Sim's method.
* **Causal Encoder-Decoder (CED)** (added 2026-10-05, for
  [Modern Architectures 06](https://brendanjameslynskey.github.io/Arch_06_Asymmetric_Causal_Encoder_Decoder/)):
  the encoder-only prefill of DeepSeek-V4.1-Flash ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969), section 2.2).
  `--model llama3-70b-ced` (or `--ced-encoder-layers E` on any attention model): a prompt token runs only the causal
  encoder and the decoder's K/V projections; the last `--ced-replay` (default 128) prompt tokens are replayed through
  the decoder on the prefill instance (`--ced-replay-on prefill`, the paper) or as the decode instance's first step
  (`--ced-replay-on decode`, the asymmetric P/D deployment of
  [SGLang RFC #39963](https://github.com/sgl-project/sglang/issues/39963), where a prefill instance holds only the
  encoder's weights and the first token comes from the decode pool). Off by default: every other run is unchanged.
* **Scheduling and KV-memory levers** (added 2026-10-06, brief 20A1; colocated mode, all off by default):
  `--batch-policy prefill-priority|decode-priority|chunked` with `--max-num-batched-tokens` (Sarathi-Serve's
  chunked prefill, [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)); `--kv-policy oracle|pow2|max|paged`
  with `--kv-block-size` and `--preemption recompute|swap` over `--host-link` (vLLM's PagedAttention and the
  baselines it compares against, [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)); `--prefix-caching`, an
  LRU cache of shared prompt segments (SGLang's RadixAttention, [arXiv:2312.07104](https://arxiv.org/abs/2312.07104)),
  fed by `chat_sessions` workloads (shared system prompts, closed-loop multi-turn sessions: `--turns`, `--think`,
  `--system-prompts`, `--system-len`, `--prefix-share`). Validation presets `mistral-7b`, `yi-34b`, `opt-13b`,
  `a100-40g` and `pcie4`. With every lever off, every earlier number is unchanged.
* **Levers, part II, and the trade-off sweep** (added 2026-10-06, brief 20A2; all off by default):
  - the levers above in **disaggregated pools**: a prefill pool with prefix caching and chunking, a decode pool with
    paged KV and preemption that pulls each hand-off only once it has room for it;
  - **parallelism inside an instance**: `--tp`, `--pp` (`--microbatches`), `--ep` (`--expert-imbalance`), per pool with
    `--prefill-tp` / `--decode-tp`: ring all-reduces ([Megatron-LM](https://arxiv.org/abs/1909.08053)), GPipe bubbles
    ([arXiv:1811.06965](https://arxiv.org/abs/1811.06965)) and MoE all-to-all ([GShard](https://arxiv.org/abs/2006.16668))
    on NVLink, memory checked per GPU; a `mixtral-8x7b` MoE shape;
  - **quantisation as a performance lever**: `--weight-format`, `--kv-format` and `--compute-format` (bf16, fp8, int8,
    int4, fp4), native compute rates from the datasheets, `h200` and `b200` presets. Accuracy is not simulated;
  - **speculative decoding**: `--speculative mtp|llama3.2-1b --gamma G --alpha A`, checked against the closed forms of
    [Leviathan et al.](https://arxiv.org/abs/2211.17192);
  - named workloads (`--workload chat|coding-agent|offline-batch|long-rag|voice`, with their SLOs) and
    `examples/tradeoffs.py`, a sweep of levers × workloads × hardware that writes `examples/tradeoffs.json`: every
    metric, Pareto flags and each lever's effect, the number source of the trade-offs site.
* **A GB200 preset** (added 2026-10-14, brief 34): `gb200`, one Blackwell GPU of a GB200 superchip in an NVL72 rack,
  from [NVIDIA's GB200 NVL72 page](https://www.nvidia.com/en-us/data-center/gb200-nvl72/) (the superchip column
  halved): 186 GB of HBM3e at 8 TB/s, 2.5 PFLOPS dense BF16 (the page states BF16 and FP8 sparse only; halved for
  dense), FP8 and FP4 units at 2× and 4×, NVLink 5; a 1,200 W board limit (Blackwell's "up to 1,200 W" TGP,
  [NVIDIA's Blackwell Ultra blog](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/),
  Table 2). Its power coefficients are **illustrative**, B200's. Device presets: `h100`, `a100`, `a100-40g`, `h200`,
  `b200` and `gb200`. The NVL72's 72-GPU NVLink domain
  is **not modelled**: no parallel width is limited by a scale-up domain on any device (results.md section 28).
* **Agent sessions, the tool-wait KV policy and an SRAM-heavy ASIC preset** (added 2026-12-04, brief INV-02; all off by
  default): `--workload agent` / `agent-measured` replay INV-01's agent traces (the Inference Architecture Lab's
  `model/agent_traces.py`, the second driven by INV-03's measured statistics) as closed-loop sessions with tool waits that
  hold no request, prompt growth, fan-out with a join and a structured-output flag; `--tool-wait-kv keep|swap|discard|adaptive`
  (InferCept, [arXiv:2402.01869](https://arxiv.org/abs/2402.01869)); per-task metrics (critical-path latency split into
  model, queue and tool time, steps, tokens, energy including static power during waits, cost per successful task under a
  labelled parse-failure model); the `sram-asic` device (a generic SRAM-heavy inference chip, **illustrative**, Python only);
  the `t4` and `l4` small-GPU presets (NVIDIA datasheet peaks, dense; idle and dynamic power **illustrative**; Python only; brief INV-07, `tests/test_small_gpu_presets.py`, which also pins `a100-40g`);
  and `examples/agentic.py`, the sweep. See the section "Agent sessions" below. With every new option off, every earlier
  number is bit-identical (`tests/test_bit_identical_inv02.py`).
* A JavaScript port (`web/sim_engine.js`) that runs live in
  [deck 05](https://brendanjameslynskey.github.io/InfSim_05_Disaggregated_Inference/)
  and is tested to match the Python exactly, every feature up to brief 34. **Agent sessions, the tool-wait KV policy and
  `sram-asic` (brief INV-02) are not in the JavaScript port or the Rust port yet; a later brief adds them, and no parity is
  claimed until then.**
* 233 tests (187 before brief INV-02, which added 15 bit-identical digests and 31 agent tests): unit, invariant, analytic (M/D/1, Little's law), behavioural,
  property-based (Hypothesis), power and energy, differential (fast path vs
  baseline, JS vs Python), the cost model pinned against an operator trace
  of the real Llama-3-8B, and (13, added 2026-10-04, `tests/test_hetero_pools.py`) heterogeneous pools, hand-off
  compression and PPA: identical pools reproduce the homogeneous run bit-exactly, compression shrinks the link bytes
  by its ratio and costs prefill-GPU time, the area model against FHE_Accelerator_Sim, and JS parity on 8
  configurations; and (24, added 2026-10-05, `tests/test_ced.py`) the CED option: closed-form prefill FLOPs, the
  encoder-only residency, replay settings inert when CED is off (bit-identical runs), every request's stages and
  timestamps in both replay placements, the fast path exact, and JS parity on 10 configurations; and (48, added
  2026-10-06, `tests/test_levers.py`; 48 since 2026-10-29) the scheduling and KV-memory levers: inert settings and the new scheduler at
  default levers bit-identical to the old colocated instance, the mixed step's closed forms (chunks sum to the whole
  prompt plus KV re-reads), memory never over-committed, each paper's ordering, LRU eviction, closed-loop sessions,
  and JS parity on 15 configurations (preemption, swap, prefix hits, evictions and LRU ties all exercised); and (62,
  added 2026-10-06, `tests/test_levers_2.py`) the second set: the scheduled disaggregated pools at default levers
  bit-identical to the old ones, memory never over-committed in either pool, the hand-off waiting for decode blocks,
  the prefill pool's cache, every unsupported combination raising, Leviathan et al.'s closed forms (their Table 1 to
  the printed digits, the acceptance draws converging, a verify step's FLOPs), the all-reduce, pipeline and
  all-to-all costs, per-GPU memory, the MoE expert count, the formats, and JS parity on 22 configurations (24 since brief 34); and (3, added 2026-10-14, `tests/test_gb200.py`) the GB200 preset: its figures, the JS device table equal to the Python presets field for field (every preset), and JS run parity on 2 GB200 configurations in `tests/test_levers_2.py`.
* Every number below comes from [`examples/results.md`](examples/results.md),
  written by `examples/results.py`.

> **Cost model corrected on 2026-10-03.** An operator trace of the real model, in
> [Torch_Sim_Frontend](https://github.com/BrendanJamesLynskey/Torch_Sim_Frontend), found two
> errors. Every step was charged the whole input-embedding table (1.05 GB too much per step
> for Llama-3-8B, 6.4% of a batch-1 decode step), where a lookup reads only one row per token.
> And decode attention left out each new token's attention to itself (`ctx + batch`
> positions, not `ctx`). Both are fixed in Python, in the JavaScript port and in the
> [Rust port](https://github.com/BrendanJamesLynskey/Rust_DES_Kernel). Every table here was
> regenerated: decode steps are 1–6% shorter, decode is still memory-bound, and no hot-spot,
> SLO verdict, power-bound flag or J/token ranking changed. `examples/results.md` has the
> before/after figures, rerun on the pre-fix commit.

> **Prefill routing corrected on 2026-10-28.** A cross-check from the
> [Hardware System Design Explorer](https://github.com/BrendanJamesLynskey/HW_System_Design_Explorer) found that the
> prefill router measured an instance's load by its queued prompts alone, not the batch it was prefilling. A prompt
> arriving just after an instance had taken its whole queue saw that instance as empty and joined it while other
> instances sat idle: in one four-instance design they were 99 %, 99 %, 62 % and 0 % busy. Load is now the prompt
> tokens still to prefill, queued or in flight, in Python, the JavaScript port and the Rust port; runs with one
> prefill instance are unchanged. Every affected table was regenerated. Most moved by under a quarter (the
> `--prefill 2` report's mean TTFT 185.8 → 155.7 ms; the two-prefill device presets' TTFT 10–18 % shorter).
> The exception is section 18, where two-GPU prefill instances with 1.1-second steps had starved the decoder-only
> model: its best rate rises from 0.82 to 5.98 req/s, so CED's advantage there falls from 16× to 2.2×.
> In section 26's trade-off sweep the "2P (TP2) + 1D (TP4)" lever on real-time voice goes from 47 % less goodput
> per GPU than the baseline to 60 % more (on long-context RAG from 0 % to +3 %), and its TTFT p99 penalty shrinks on
> every workload (coding agent +89 % → +48 %, voice +85 % → +35 %).

---

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
pytest                                   # 233 tests, about two minutes

disagg-sim                               # one disaggregated run (70B, 4xH100 per instance)
disagg-sim --compare                     # colocated vs disaggregated, same request stream
disagg-sim --compare --sweep-rate 2 3 4 5 6 8
disagg-sim --prefill 2 --rate 6 --link eth-25g   # watch the hot-spot move to the KV link
disagg-sim --trace run.json              # open in https://ui.perfetto.dev
disagg-sim --fast                        # exact accelerated decode path
disagg-sim --dvfs --decode-power-cap 250 # energy savings that cost (almost) no latency
disagg-sim --power-cap 400 --dvfs        # cap everything: watch TTFT pay for it

# heterogeneous pools; compressing the KV hand-off on the prefill GPU
disagg-sim --model llama3-8b --devices-per-instance 1 --prefill-device h100 --decode-device a100 --ppa
disagg-sim --model llama3-8b --devices-per-instance 1 --link eth-25g --rate 14 --kv-compress fp8

# Causal Encoder-Decoder: prefill runs the encoder only; replay on prefill (the paper) or on decode (SGLang RFC)
disagg-sim --model llama3-70b-ced --prompt 8192 --output 128 --rate 3
disagg-sim --model llama3-70b-ced --ced-replay-on decode --prefill-devices-per-instance 2 --prompt 8192 --output 128 --rate 3

# scheduling and KV memory: chunked prefill, paged KV with preemption, prefix caching (colocated or disaggregated)
disagg-sim --mode colocated --model mistral-7b --device a100 --devices-per-instance 1 --prefill 1 --decode 0 \
           --prompt 2666 --prompt-cv 1.17 --output 481 --output-cv 0.59 --rate 2 --batch-policy chunked --max-num-batched-tokens 512
disagg-sim --mode colocated --model opt-13b --device a100-40g --devices-per-instance 1 --prefill 1 --decode 0 \
           --prompt 161 --prompt-cv 1 --output 338 --output-cv 1 --rate 6 --kv-policy paged --preemption swap --host-link pcie4
disagg-sim --mode colocated --model mistral-7b --device a100 --devices-per-instance 1 --prefill 1 --decode 0 \
           --prompt 384 --prompt-cv 0.19 --output 6 --output-cv 0.19 --turns 4 --rate 4 --prefix-caching

# agent sessions (--requests counts sessions, --rate is sessions per second): prefix cache + adaptive KV policy over tool waits
disagg-sim --mode colocated --model llama3-8b --devices-per-instance 1 --workload agent --requests 12 --rate 0.05 --kv-policy paged --prefix-caching --tool-wait-kv adaptive
disagg-sim --mode colocated --model llama3-8b --device sram-asic --devices-per-instance 8 --workload agent-measured --requests 24 --rate 0.1 --kv-policy paged

# levers II: parallelism, formats, speculative decoding, named workloads; the sweep
disagg-sim --model opt-13b --device a100-40g --devices-per-instance 1 --prompt 161 --prompt-cv 1 --output 338 \
           --output-cv 1 --rate 4 --kv-policy paged
disagg-sim --mode colocated --model llama3-70b --tp 4 --weight-format fp8 --compute-format fp8 --workload chat --rate 2
disagg-sim --mode colocated --model llama3-8b --devices-per-instance 1 --speculative mtp --gamma 3 --alpha 0.7 --rate 1
disagg-sim --mode colocated --model mixtral-8x7b --devices-per-instance 2 --tp 2 --ep 2 --expert-imbalance 1.25


python examples/benchmark_acceleration.py   # measure every acceleration technique
python examples/results.py               # regenerate examples/results.md (every quoted number)
python examples/tradeoffs.py             # the trade-off sweep -> examples/tradeoffs.json (about an hour, 2 workers)
```

Example report (`disagg-sim --prefill 2 --rate 6 --link eth-25g`):

```
utilisation  prefill-0 37%  prefill-1 23%  decode-0 100%  kv-link 96%
where time goes  prefill 1%  kv_wait 81%  kv_transfer 1%  decode 18%
hot-spot     stage=kv_wait -> kv-link (busy 96%)   busy>90%: decode-0, kv-link
```

---

## What's in the box

| Module | Role |
|--------|------|
| `src/disagg_sim/hardware.py` | `ModelSpec`, `Accelerator`, `Link`, `Parallel`, storage formats, KV hand-off compression (`KVCompression`), and the roofline `CostModel` (the only place that knows about time) |
| `src/disagg_sim/workload.py` | `Request` and all its timestamps; lognormal lengths; Poisson arrivals; sessions with shared prefixes (`chat_sessions`); named workloads (`WORKLOADS`); JSON replay |
| `src/disagg_sim/sim.py` | SimPy processes for prefill, decode and colocated instances; the KV link as a `simpy.Resource`; routers; `FastDecodeInstance`; `ScheduledInstance` (batching policy, paged KV, preemption, speculative decoding), its pool versions `ScheduledPrefillInstance` / `ScheduledDecodeInstance`, and `PrefixCache` |
| `src/disagg_sim/speculative.py` | Speculative decoding: Leviathan et al.'s closed forms and the acceptance draws (bit-identical in JS); the opt-in prompt-lookup (n-gram) drafter of brief INV-22 (acceptance as a function of the repeated-n-gram share, calibrated on one GPU run; Python only) |
| `src/disagg_sim/metrics.py` | Percentiles, goodput, utilisation, MFU/MBU, stage breakdown, hot-spot attribution, Little's law |
| `src/disagg_sim/agent_metrics.py` | Per-task metrics of agent sessions: critical-path latency (model / queue / tool), steps, tokens, energy per task, cost per successful task under a retry model |
| `src/disagg_sim/data/` | The two vendored INV-01 agent traces (`agent_trace_realistic.jsonl`, `agent_trace_measured.jsonl`) and how they were generated (`agent_traces.meta.json`) |
| `src/disagg_sim/ppa.py` | Area, silicon cost and perf/W, perf/mm², perf/$ per pool (FHE_Accelerator_Sim's method, illustrative) |
| `src/disagg_sim/trace.py` | Chrome trace-event export |
| `src/disagg_sim/search.py` | Analytic capacity bounds, parallel sweeps, bisection for the maximum sustainable load |
| `src/disagg_sim/cli.py` | The `disagg-sim` command |
| `web/sim_engine.js` | The browser port used in the deck |
| `examples/benchmark_acceleration.py` | Speed and exactness of each acceleration technique |
| `examples/results.py` | Regenerates `examples/results.md`, the source of every quoted number (with before/after for the 2026-10-03 correction) |
| `examples/tradeoffs.py` | The trade-off sweep: levers × workloads × hardware → `examples/tradeoffs.json` (every metric, Pareto flags, effects) |
| `examples/agentic.py` | The agentic sweep: agent sessions × systems (H100, B200, sram-asic) × models × levers → `examples/agentic.json` and `agentic_*.png` |
| `examples/agentic_report.py`, `examples/agentic_coefficients.py` | Render the sweep as markdown (results.md section 29); export the coefficients the investigation site's calculators use |
| `tests/` | The verification ladder (`test_agentic.py`: agent sessions, tool-wait policies, sram-asic; `test_bit_identical_inv02.py`: every earlier number unchanged) |

### Measured acceleration (i7-3770, 8 threads, Python 3.12, SimPy 4.1, power model on)

| Technique | Result |
|-----------|--------|
| One event per batch step (not per token / per layer) | 37.1k events instead of 506k / 3.0M |
| Fast path: incremental state + lazy bookkeeping + macro-steps | 2.0–2.5× faster, bit-identical |
| Probe sampling 5 ms → off | 1.9× faster |
| Parallel sweep, 8 processes | 1.6× (short runs; overhead-bound) |
| Analytic bracket + bisection vs 40-point grid | 7 runs instead of 40, 6.5× less time |

### Power and energy (Llama-3-70B, 4×H100 per instance, 4 req/s)

| Configuration | TTFT p99 | TPOT p99 | SLO met | Avg power | J / token |
|---------------|----------|----------|---------|-----------|-----------|
| Colocated, 2 instances | 630 ms | 25.9 ms | 97.8% | 2,993 W | 3.09 |
| Disaggregated 1P1D | 854 ms | 15.2 ms | 99.7% | 2,687 W | 2.77 |
| … `--dvfs` | 854 ms | 15.2 ms | 99.7% | 2,570 W | 2.65 |
| … `--dvfs --decode-power-cap 250` | 854 ms | 17.2 ms | 99.7% | 2,503 W | 2.59 |
| 1P1D `--power-cap 400 --dvfs` | 1,240 ms | 15.2 ms | 95.3% | 2,190 W | 2.26 |
| 2P1D `--power-cap 400 --dvfs` | 689 ms | 15.1 ms | 100% | 2,593 W | 2.68 |

The power coefficients in `hardware.py` are **illustrative**, chosen so prefill runs
near the H100's 700 W TDP and decode near 300 W. Calibrate them for real hardware by
regressing measured power (DCGM) on FLOP and byte rates.

### Heterogeneous pools and hand-off compression (results.md sections 10, 14 and 15)

Llama-3-8B shape, one device per instance, 1P1D, 8 req/s, 800 requests:

| Configuration | TTFT p99 | TPOT p99 | SLO met | J / token |
|---------------|----------|----------|---------|-----------|
| H100 prefill + H100 decode | 353.6 ms | 8.8 ms | 100.0% | 0.326 |
| H100 prefill + A100 decode | 353.6 ms | 16.8 ms | 100.0% | 0.299 |

Compressing the KV hand-off on the prefill GPU helps only where the link is the bottleneck (GQA KV over 25 GbE at
14 req/s: hand-off p99 9,657.8 ms → 166.6 ms with fp8, SLO 41.0% → 100.0%); the extra pass on the GPU costs almost
nothing. Sections 11–13 and 27 were retired on 2026-10-29; the other sections keep their numbers.

### Causal Encoder-Decoder (results.md sections 16–18)

Llama-3-70B shape split 40 + 40 (`llama3-70b-ced`), **illustrative** (DeepSeek-V4.1-Flash is a 552B MoE). A prompt
token touches 34.90B matmul parameters against 69.50B for a generated token (0.502; the paper:
8B vs 16B). One 8,192-token prefill: 564.3 ms decoder-only, 288.3 ms CED, 283.5 ms encoder only. Highest request rate with
90% of requests inside both SLOs, best split of 6 instances of 4×H100 (TTFT SLO = 5× the decoder-only unloaded
prefill; TPOT 25 ms; the prompt:output ratios are illustrative stand-ins for agent loops):

| Prompt : output | Decoder-only req/s | CED, replay on prefill | gain | CED, replay on decode | gain |
|---|---|---|---|---|---|
| 2,048 : 512 | 25.72 (4P2D) | 39.20 (3P3D) | 1.52× | 41.07 (3P3D) | 1.60× |
| 4,096 : 256 | 13.33 (4P2D) | 27.01 (4P2D) | 2.03× | 27.90 (4P2D) | 2.09× |
| 8,192 : 128 | 8.03 (5P1D) | 13.23 (4P2D) | 1.65× | 13.44 (4P2D) | 1.67× |
| 16,384 : 64 | 3.81 (5P1D) | 6.89 (5P1D) | 1.81× | 8.29 (5P1D) | 2.18× |

With the replay on decode a prefill instance holds 71.9 GB of weights instead of 141.1 GB: on two H100s that leaves
KV room for 220,048 tokens instead of 8,835. Gains above 2× are queueing (a fixed TTFT SLO), not FLOPs.

### Scheduling and KV-memory levers (results.md sections 19–22)

Validated against their papers, colocated instances; section 22 lists what reproduces and what does not.

* **Chunked prefill** (Mistral-7B on 1×A100, ShareGPT-like lengths, 2.02 req/s): ITL p99 246.1 ms with
  prefill-priority, 51.1 ms with a 512-token budget, 10.0 ms with decode-priority (whose TTFT p50 is 496,500 ms);
  TTFT p50 249.4 ms against 268.3 ms chunked. Capacity under the strict 100 ms TBT SLO: 1.31 → 4.25 req/s (3.24×;
  the paper reports 2.6–3.5×); under the relaxed 0.5 s SLO 1.68×. Chunking costs only 0.4% here against the paper's
  measured ~25% at 512 tokens, so the model never prefers the larger relaxed-SLO budget the paper chose.
* **Paged KV** (OPT-13B on one A100-40GB, ShareGPT means, 6 req/s): 27.04 requests batched against 16.98 with exact
  reservation and 4.99 with 2,048-token reservation; 97.3% of allocated KV holds tokens (paper 96.3%), 20.3% for
  max-length reservation (paper 20.4%). Sustainable rate 2.16× exact reservation (paper 1.7–2.7×). Swap costs
  0.037 s/GB with 1-token blocks against 0.031 with 64.
* **Prefix caching** (Mistral-7B on 1×A100): 4-turn chat throughput 2.48× with 4–8-token outputs and 1.27× with
  256–512 (paper: noticeable against almost none); a 1,024-token shared system prompt gives a 66.8% hit rate,
  3.19× lower TTFT p50 and 2.21× throughput; longer think times (reuse distance) cut an LRU cache's hit rate from
  68.8% to 23.1% when KV memory is tight.

All coefficients are the simulator's illustrative roofline ones; the papers measured real systems on other models
and traces, so only orderings and ranges are compared.

### Levers II and the trade-off sweep (results.md sections 23–26)

* **The levers in disaggregated pools** (OPT-13B, one A100-40GB per instance, ShareGPT lengths, 4 req/s): a 1P1D
  decode pool with reserved KV moves 652 output tok/s with TTFT p99 80,827 ms (prefills wait for decode memory); with
  paged KV and recompute 836 tok/s and TTFT p99 156.2 ms, 652 preemptions. Prefix caching in the prefill pool hits
  65.8% of prompt tokens on 4-turn chat against 74.6% colocated: replies are generated on the decode pool, so the next
  turn recomputes them.
* **Parallelism** (Llama-3-70B, H100s): a batch-1 decode step takes 18.3 ms on TP4 and 18.2 ms on TP8, 61.5% of it
  all-reduce (first-order α-β cost, latency-bound at small batch). On 4 GPUs a 64-row decode step is 22.8 ms on TP4
  and 48.1 ms on TP2 × PP2 with 2 micro-batches (the weights are re-read per micro-batch; no cross-step pipelining).
  Mixtral-8x7B: one decode token touches 2.00 experts per layer, 16 tokens 7.92; an expert imbalance of 1.5 under EP2
  stretches a prefill from 211.5 ms to 296.4 ms.
* **Formats** (Llama-3-70B, 4 GPUs, accuracy not simulated): FP8 W8A8 halves the 8,192-token prefill on H100 (564.3 →
  282.4 ms) and cuts a batch-1 decode step from 13.5 to 7.0 ms; INT4 weight-only 3.9 ms but keeps the BF16 prefill;
  FP4 W4A4 on B200 prefills in 62.5 ms.
* **Speculative decoding**: the closed forms reproduce Leviathan et al.'s Table 1 to the printed digits; simulated
  tokens per verify pass are within 0.8% of their equation (1); simulated low-load speed-ups match their Theorem 3.8
  (Llama-3-70B, MTP draft, α 0.8, γ 5: 3.26× predicted and simulated). It hurts when the verify pass turns
  compute-bound: Llama-3-8B on an A100 at batch 512, 512-token contexts, 0.60×.
* **The sweep** (8 GPUs, Llama-3-70B; 24 levers × 5 workloads × H100/H200/B200; 350 points in 56 min): on chat the
  H100 baseline serves 1.420 req/s per GPU within SLO; chunked 2048 + paged + prefix cache + FP8 raises that by
  +361%. Disaggregation with paged decode and a prefix-cached prefill pool gives +2577% on real-time voice (a 25 ms
  TPOT SLO that prefill stalls break) but -33% on offline batch. A 512-token chunk budget helps chat (+28%) and hurts
  the coding agent (-24%). Prices per GPU-hour and α are illustrative parameters.

### Device presets on the standard workload (results.md section 28)

Llama-3-70B, 4 GPUs per instance, 1P1D, InfiniBand NDR hand-off, 800 requests (the workload of sections 3–8):

| Device | Dense BF16 | HBM | Prefill 2,048 | TTFT p99 at 4 req/s | TPOT p99 at 4 req/s | SLO met at 8 req/s | Prefill bound |
|---|---|---|---|---|---|---|---|
| H100-SXM | 0.989 PF | 80 GB | 133.9 ms | 854.2 ms | 15.2 ms | 21.0% | 7.49 req/s |
| H200-SXM | 0.989 PF | 141 GB | 133.9 ms | 854.2 ms | 10.6 ms | 21.0% | 7.49 req/s |
| B200 | 2.25 PF | 180 GB | 59.1 ms | 258.4 ms | 6.5 ms | 100.0% | 17.02 req/s |
| GB200 | 2.5 PF | 186 GB | 53.3 ms | 212.3 ms | 6.5 ms | 100.0% | 18.91 req/s |

GB200 differs from B200 here only in compute (1.111×), memory (186 GB against 180 GB) and board limit: decode, which
is bandwidth-bound, is unchanged. Its 72-GPU NVLink domain is not modelled.

### Agent sessions, tool waits and an SRAM-heavy ASIC (results.md section 29)

Brief INV-02 (2026-12-04), for the [Inference Architecture Lab](https://github.com/BrendanJamesLynskey/Inference_Architecture_Lab)'s system-level rung (R4).
`--workload agent` replays INV-01's `realistic` trace preset (about 50 tool-calling steps per task, a shared system prompt, tool
results appended each step, tool waits, 5% of steps fanning out to three sub-agents); `agent-measured` replays the same generator driven by INV-03's
measured statistics (one author's sessions on one provider). A step is one request, released a tool wait after the last; the session holds no request
meanwhile. `--tool-wait-kv keep|swap|discard|adaptive` decides what happens to its KV cache during that wait. Task metrics (`agent_metrics.py`): latency on the
critical path split into model, queue and tool time, steps and tokens per task, energy per task (static power shared by latency, so waits cost energy), cost per
successful task under a labelled parse-failure model, at p50 / p95 / p99. The `sram-asic` device is a generic chip with 1 GiB of SRAM per chip over
HBM, its figures stated rules over CACTI and INV-05 numbers, **illustrative**, and **Python only: the JavaScript and Rust ports do not include agent
sessions, the tool-wait policy or this device yet; a later brief adds them, and no parity is claimed.** `examples/agentic.py` writes `examples/agentic.json`
and charts (`agentic_pareto_*.png`: tokens/s/user against tokens/s/device; `agentic_levers_*.png`; `agentic_trend_*.png`).

Lever table, Llama-3-8B on one H100 per instance, two instances, 0.1 sessions per second, 16 sessions, `agent` trace (the other five model/system
pairs and the measured trace are in section 29):

| Lever | Task latency p50 / p99 | Cost per successful task | Energy per task | tok/s/user | Steps within SLO |
|---|---|---|---|---|---|
| Baseline: paged KV, KV freed at tool waits, no cache | 503 s / 4145 s | $0.379 | 71.7 kJ | 31 | 17% |
| Prefix caching | 260 s (-48%) / 1372 s | $0.128 (-66%) | 23.6 kJ (-67%) | 83 | 100% |
| Keep KV pinned over tool waits | 263 s (-48%) / 1557 s | $0.143 (-62%) | 23.8 kJ (-67%) | 81 | 86% |
| Swap KV to host over tool waits | 285 s (-43%) / 1769 s | $0.151 (-60%) | 24.9 kJ (-65%) | 66 | 88% |
| Adaptive per wait (InferCept-style) | 272 s (-46%) / 1617 s | $0.149 (-61%) | 24.4 kJ (-66%) | 73 | 89% |
| Chunked prefill, 2,048-token budget | 474 s (-6%) / 3992 s | $0.359 (-5%) | 72.4 kJ (+1%) | 33 | 18% |
| Speculative, MTP head, gamma 3, alpha 0.7 | 409 s (-19%) / 3842 s | $0.344 (-9%) | 69.3 kJ (-3%) | 42 | 16% |
| FP8 KV cache | 462 s (-8%) / 3939 s | $0.354 (-7%) | 69.1 kJ (-4%) | 36 | 18% |
| INT4 KV cache | 457 s (-9%) / 3851 s | $0.342 (-10%) | 68.5 kJ (-4%) | 39 | 19% |
| Disaggregated 1P1D, no prefix cache | 571 s (+14%) / 5333 s | $0.427 (+13%) | 77.8 kJ (+9%) | 100 | 3% |
| Prefix cache + adaptive | 265 s (-47%) / 1513 s | $0.140 (-63%) | 22.2 kJ (-69%) | 75 | 98% |
| All levers (prefix cache, adaptive, chunked, FP8 KV, speculative) | 185 s (-63%) / 963 s | $0.071 (-81%) | 16.6 kJ (-77%) | 219 | 98% |

Three findings, each with its method and caveat in section 29: (1) keeping a session's KV between calls (a prefix cache, or pinning it across waits) is worth more than every
other lever, and what is done with it during a wait matters little once a cache exists; (2) which KV policy wins depends on the context length: on the measured trace
pinning collapses (kept contexts are dropped when the device fills) and swapping wins; (3) the illustrative SRAM chip decodes about 4x faster per user, yet its task latency
improves only 23% because a task is mostly tool waiting, and its cost and energy per task are about 2x the H100's, most of the energy being the static power of idle chips. All
numbers are single simulated runs with one seed, the cost model is a roofline with illustrative coefficients, prices are illustrative, and the parse-failure probability
(0.05) is an assumption.

**Ports.** JavaScript: everything up to brief 34, bit-exact (agent sessions, the tool-wait policy and `sram-asic` are Python only). Rust
([Rust_DES_Kernel](https://github.com/BrendanJamesLynskey/Rust_DES_Kernel)): heterogeneous pools only,
bit-exact; KV hand-off compression and the CED option are **Python and JS only, not in the Rust port**; the Rust
side rejects hand-off compression by name and the `*-ced` models as unknown models. The scheduling and KV-memory levers (sections 19–21) are also **Python and JS
only**: the JS port is bit-exact on every one of them, and Rust_DES_Kernel rejects a configuration that turns any of
them on ("... are Python and JS only, not in the Rust port"), closed-loop sessions and the validation presets
included. So are the brief-20A2 levers (the levers in disaggregated pools, parallelism, formats, speculative
decoding, `mixtral-8x7b`, `llama3.2-1b`, `h200`, `b200`): bit-exact in JS (22 more parity configurations), rejected
by Rust through `SimConfig.lever_summary`. The `gb200` preset (2 more parity configurations) is not in the Rust port,
which rejects it as an unknown device.

`examples/results.py --keep-timings` regenerates sections 1–8 and 10–22 and keeps section 9 (wall
clock) from the previous run; `--pools-from-json` re-renders 10, 14 and 15 from `examples/results_pools.json`,
`--ced-from-json` re-renders 16–18 from `examples/results_ced.json`, `--levers-from-json` re-renders 19–22
from `examples/results_levers.json` and `--levers2-from-json` re-renders 23–25 from `examples/results_levers2.json`.
Section 26 is always rendered from `examples/tradeoffs.json`, which only `examples/tradeoffs.py` writes.
Section 28 (the device presets) is always rerun. Section 29 (agent sessions) is rendered from `examples/agentic.json`, which only
`examples/agentic.py` writes; `python examples/results.py --agentic-only` rewrites just that section.

---

## Lever screening and idle-power gating (brief INV-06)

`examples/screening.py` screens every lever of the agent sweep (prefix caching, the tool-wait KV policies keep, swap and adaptive,
chunked prefill, speculative decoding, FP8 and INT4 KV, the LM-head skip, disaggregation, structured output, offered load) on the 12
cells of Llama-3-8B and 70B, H100, B200 and `sram-asic`, `agent` and `agent-measured`: 2,124 runs, one-at-a-time and stacked at the
reference point, then each lever re-run with one uncertain input moved at a time (static power x0.5 and x2, tool waits x0.25 and x4,
shared prefix 1,000 and 32,000 tokens, sub-agent fan-out none and doubled, offered load 0.03 and 0.3 sessions/s, host-link bandwidth
x0.5 and x2, speculative acceptance 0.5 and 0.9; the parse-failure probability 0.01 and 0.2 is a re-scoring of the same runs).
It is a screen, not a full factorial: interactions between two moved inputs are not measured. The output is `examples/screening.json`;
`--rank-out DIR` writes the ranking and routing table (`inv06_screening.md` and `.json`, kept in the Inference Architecture Lab's
`results/investigation/`).

New opt-in option `SimConfig.idle_gate_saving` / `--idle-gate-saving F` (default 0.0): the fraction of a device's static power (`idle_w`)
saved while it is not executing a step, which is what clock enables and power gating through tool waits would do. It changes the
static-energy accounting only (timing, latency and tokens/s are untouched); wake-up latency and gating entry thresholds are not
modelled. The saving is a parameter of a hardware design with **no source: an assumption** (0.5 in the sweep, 0.25 to 0.75 in its
range). With it off every earlier number is **bit-identical** (`tests/test_bit_identical_inv06.py` reruns the digests of
`tests/fixtures/inv02_golden.json`, computed before agent sessions existed, on 15 configurations, and checks the saving against its
closed form when on). `tests/test_screening.py` checks the screening knobs are neutral at their neutral values.

## Tool-calling levers (brief INV-09, opt-in)

Agent workloads can carry tool-call events: `agent_sessions(..., tools=toolcalls.ToolModel(...))` (or `AgentPreset.tools`) replaces each step's recorded wait by a modelled one (calls per step, call tokens, a duration per call by category) drawn from the fitted `tool_calls` block of the author's own agent sessions (`src/disagg_sim/data/inv09_tool_fit.json`; measured in `Inference_Architecture_Lab`, `results/investigation/inv09_tool_call_stats.md`). Workload-side levers (`ToolModel`): `parallel` (the wait is the longest call, LLMCompiler, arXiv:2312.04511), `jump_forward` (grammar-fixed call tokens are not decoded, SGLang, arXiv:2312.07104; they join the next step's prefill), `result_cap` / `result_ratio` (a workload change with an accuracy risk that is not modelled), `multi_share`, `partial_frac`. System-side levers (`SimConfig`, all default off): `early_dispatch` (the tool starts when its first call is complete, Conveyor, arXiv:2406.00059), `tool_host_s` (host round trip per call, an assumption), `resume_priority`, `tool_wait_hint` (the adaptive KV policy uses the step's predicted wait, InferCept arXiv:2402.01869, Autellix arXiv:2502.13965 for the idea). `toolcalls.decompose(result)` splits the critical-path latency into queueing, first prefill, model decode, tool-call decode, result prefill, tool execution and host round trip. With every option off every earlier number is bit-identical (`tests/test_toolcalls_inv09.py`, against the golden digests). `examples/tool_screen.py` is the screen (752 runs, about 30 minutes with two workers; output in `examples/tool_screen_out/`, tables in the investigation repository's `inv09_tool_calling.md`): on the best software stack the tool execution itself is 82% of task time, and the system-side tool levers together give about +4% task latency p50.

## Memory-hierarchy sweep and parallelism on the two-level memory (brief INV-08)

`examples/memory_hierarchy.py` asks where the weights and the KV cache of a token-in, token-out inference system for agent workloads should
live. One generic accelerator family is built from the `sram-asic` structure and INV-05's node table (same 1,000 TFLOP/s BF16 logic die for
every placement; on-chip SRAM of 0.25, 0.5 or 1 GiB at 40 TB/s per GiB; no DRAM, one HBM3e stack, four stacks or an LPDDR5X pool) and run
on Llama-3-8B, Llama-3-70B and Mixtral-8x7B (8 experts, top 2, expert imbalance 1.2 assumed), on the `agent` and `agent-measured` workloads,
with INV-06's best software stack on (prefix caching, adaptive tool-wait KV policy, chunked prefill, FP8 KV), against H100 and B200 on the
same stack. Seven weight placements (all weights in SRAM over N chips with KV in SRAM or in attached HBM or LPDDR; SRAM as a cache over HBM
or LPDDR; HBM only), three KV placements (as the device holds it, parked to host DRAM over PCIe Gen5, parked to a local LPDDR5X pool) and
three SRAM sizes make 45 configurations per model and workload; chips per model come from a stated capacity rule. It is a screen, not a
factorial: 1,259 runs (306 at the reference load, 390 over five offered loads for the Pareto chart, 403 capacity probes, 160 tool-wait
probes), the rest of the sensitivities are exact re-scorings of the same runs. Outputs: `examples/memory_hierarchy.json` (with every
assumption in `meta.assumptions`), `examples/memory_hierarchy_cache.jsonl`, and three PNGs (cost per successful task against model size,
tokens/s/user against tokens/s/device, sensitivity); `memory_hierarchy_report.py` writes the JSON and `memory_hierarchy_plots.py` the PNGs
(system Python, no simulator import). Results and caveats are in `examples/results.md` section 31 and in the Inference Architecture Lab's
`results/investigation/inv08_memory_hierarchy.md`.

Two simulator changes, both opt-in and neutral at their defaults: a two-level (SRAM plus DRAM) device can now run with tensor, pipeline and
expert parallelism (before, `CostModel` refused it; each pipeline slot's bytes are split between the stage's SRAM and DRAM, the same way as
without parallelism), and `Accelerator.sram_holds_kv` (default True) set False keeps the KV in the DRAM tier only (the SRAM then holds weights
only, and the KV capacity counts the DRAM only). With both off every earlier number is **bit-identical**: `tests/test_bit_identical_inv08.py`
reruns the digests of `tests/fixtures/inv02_golden.json` (14 configurations, computed before agent sessions existed) and four two-tier and
parallel configurations whose digests (`tests/fixtures/inv08_golden.json`) were computed on commit cd00617, before this change. One
refusal was lifted on purpose: `test_two_tier_memory_is_not_modelled_with_ced` replaces the test that expected a ValueError for two-tier
memory with parallelism.

Limits that decide how far to trust the chip-count and SRAM results. (1) The simulator runs one step at a time per instance: successive steps
are not overlapped across pipeline stages, so a pipelined all-SRAM system (up to 80 stages) keeps one stage busy while the rest wait. The
sensitivity "ideal pipeline overlap" divides busy time by the stage count: a bound, not a model. (2) The embedding table sits in the first
stage and the LM head in the last, which can double the chips an SRAM placement needs. (3) Speculative decoding is not modelled with pipeline
parallelism, so the primary stack omits it; it is run for the single-stage systems and reported separately. (4) Capacity is an extrapolation
from a probe run by the utilisation law, not a simulated saturation, and the latency target is not re-checked at the extrapolated load.
(5) The chip price per hour is a stated rule on an assumed die area and DRAM cost, and decides the ranking of the generic chip against the
GPUs: see the sensitivity table.

## Pipeline overlap across stages (brief INV-10, opt-in)

`Parallel.pp_microbatches` (CLI `--pp-microbatches M`, default 1 = off) splits each step's sequences into M independent micro-batches that
cycle through the `pp` pipeline stages in steady state, so up to min(M, pp) stages work at once. Per micro-batch each stage takes its roofline
time on its `tp` chips (layers' weights re-read per micro-batch; the first stage also reads the embedding rows, the last the LM head and its
FLOPs: the stage imbalance), plus its scale-up traffic and one activation hop (tokens per micro-batch x hidden x 2 bytes over the scale-up
link, none after the last stage). A micro-batch's trip is L = the sum of stage times; the busiest stage works M x its time; the step takes the
larger of the two (no drain between steps) plus the step overhead. Energy counts the work done; the stage-seconds busy are kept per instance
(`stage_busy`, `parallel_report` gives `stage_busy_frac`), and with `idle_gate_saving` each stage is gated on its own idle time. Simplifications
(ASSUMPTIONS, also in `CostModel._parallel_overlap`): equal micro-batches; MoE experts touched counted over the whole step; the two-tier SRAM
split keeps the whole step's fractions; no activation buffers reserved in memory; steady state (the first step after an idle gap pays the same
period, which is conservative); speculative decoding still refused with pipeline parallelism. Sources for the idea, checked against their
abstracts: GPipe (arXiv:1811.06965, batch splitting), Megatron-LM (arXiv:2104.04473, interleaved pipeline schedule), vLLM docs (pipeline
parallelism exists as `pipeline_parallel_size`); the formula is this simulator's own.

With the option off (every earlier configuration, and `pp_microbatches=1` spelled out) every number is **bit-identical**:
`tests/test_bit_identical_inv10.py` compares five pipeline-parallel runs (plain and two-tier devices, a mixture-of-experts model, an explicit
`microbatches`) with digests in `tests/fixtures/inv10_golden.json` computed on commit 50e3d37, before this change; the INV-02 (14 cases) and
INV-08 (4 cases) fixtures still pass; four INV-08 capacity probes re-run on the new code reproduce the cached records field for field.
`tests/test_pp_overlap_inv10.py` (13 tests): a hand-computed step time at three points and with a link, the ideal-pipeline bound (balanced
stages, free link, compute-bound, M = 64: within 1%), fill and drain (small batches gain less), stage imbalance, energy and stage-busy
accounting, memory (KV capacity unchanged, never over-committed).

`examples/pipeline_overlap.py` re-runs INV-08's capacity probes of every pipelined placement (the cheapest configuration of each per cell)
with M in {2, 4, pp} (67 runs, `examples/pipeline_overlap.json`, cache and log beside it) and scores them with INV-08's rules. Results and
what they mean: `examples/results.md` section 32 and the Inference Architecture Lab's `results/investigation/inv10_pipeline_overlap.md`.

## Scheduling placement: host or on-chip (brief INV-12, opt-in)

`SimConfig.sched` (CLI `--sched none|host|onchip|overlapped`, default `none` = off) charges every engine step the time of the scheduling
decision that precedes it. `host`: the step waits for `sched_rtt_s` (host-link round trip) plus host scheduler time
`sched_host_base_s + sched_host_per_seq_s x batch + sched_host_per_session_s x sessions held` (a simple linear form: an ASSUMPTION). `onchip`:
`sched_onchip_cycles` device cycles at `sched_clock_hz` (default 200 cycles at 1 GHz: ASSUMPTION, range 50 to 2,000). `overlapped`: the host decides step n+1
while the device runs step n (the zero-overhead scheduler of SGLang v0.4, read from its blog post), so only the part of the decision longer than the previous
step is exposed; the first step after an idle gap exposes it in full. Two decisions that need device data are counted as events and added to the next step's
decision: the prefix-cache hit check at an admission and the KV-policy choice (keep, swap, discard) at a tool wait (`sched_host_event_s` of host work plus a
round trip on `host` and `overlapped`, the cycles on `onchip`). Host-link traffic per decision is counted (`sched_step_bytes_per_seq` = 8 each way, `sched_event_bytes`
= 64: ASSUMPTIONS), not timed. The wait is idle device time (static power charged, or gated by `idle_gate_saving`); no dynamic energy; `metrics.sched_report(res)`
gives decisions, events, exposed seconds and bytes. Not with `fast_forward`.

With the option off every number is **bit-identical**: `tests/test_sched_inv12.py` (23 tests) runs the 14 INV-02 golden cases (digests of
`tests/fixtures/inv02_golden.json`) with the new fields at their defaults, compares default against explicit-off field for field, and checks that a zero-cost `host`
run equals off; then the orderings (off <= onchip <= overlapped <= host on an open-loop workload), `overlapped` = `onchip` plus the first step's decision when the
decision is below the step time, the excess exposed when it is above, a hand-computed host and on-chip step time, monotonic in round trip, events priced, bad inputs refused.

`examples/sched_placement.py` sweeps it (480 runs: H100, INV-08's four-HBM-stack chip and 1 GiB-SRAM chip x Llama-3-8B and 70B x `agent` and `agent-measured` x 0.1 and 1.0
sessions/s x round trip 2, 10, 50 µs x host base 20 µs, 200 µs, 2 ms; `examples/sched_placement.json`, cache beside it). Results: `examples/results.md` section 33 and the
Inference Architecture Lab's `results/investigation/inv12_who_schedules.md`.

## A third agent workload: `--workload agent-public` (brief INV-13)

`--workload agent-public` replays the same generator driven by INV-11's `fit_params.agent_public` (4,497 sampled public agent trajectories; the Inference Architecture
Lab's `results/investigation/inv11_public_traces.json`): a 1,119-token shared prefix, about 40 steps a session, no sub-agents. The public data has no timestamps, so the
tool waits are **borrowed** (an assumption): a lognormal with the median (1,116 ms) and log-sigma (1.78) of INV-09's fitted interactive tool durations (one author's sessions);
`max_context` 131,072 is also an assumption. `wait_scale` 0.25 and 4 give the sensitivity. Every key the fit left out, its value and why: `src/disagg_sim/data/agent_traces.meta.json`.
Nothing else changes: the preset is a new key and a new trace file, so every earlier workload, config and number is bit-identical (`tests/test_agent_public_inv13.py` re-checks the 14 INV-02
golden digests and the SHA-256 of the two earlier trace files, and pins the preset). `examples/three_workloads.py` re-runs INV-06's reference cells, INV-08's cheapest-placement screen,
INV-09's tool levers and INV-12's host-scheduling cells on it and reads the two earlier workloads from their own sweeps (`examples/three_workloads_cache.jsonl`); results:
`examples/results.md` section 34 and the Inference Architecture Lab's `results/investigation/inv13_three_workloads.md`.

## Speed-first against capacity-first: a crossover map (brief INV-15)

`examples/speed_vs_capacity.py` maps where a speed-first SRAM design beats a capacity-first HBM design over two workload axes: the whole-task input-to-output token ratio and
the tool share of task time. The generation-heavy agent is `src/disagg_sim/reasoning.py` (`agent-reasoning`, an ASSUMPTION, parametric; not a registry preset, so every
earlier workload, config and number is bit-identical: `tests/test_reasoning_inv15.py` re-checks the 14 INV-02 golden digests and the SHA-256 of the two earlier trace files). Six shapes
from a coding-agent shape (about 309 to 1) to a reasoning-heavy one (about 2 to 1; output 160 to 4,500 tokens a step, the upper end inside the published thinking-token averages of
arXiv:2501.19393 Table 8) by six tool shares, Llama-3-70B and 8B, INV-08's four-HBM-stack chip against INV-08's SRAM-plus-HBM placement with INV-10's pipeline overlap at M = pp, H100 and
B200 as the reference, one seed, 666 runs (INV-20 re-runs the map with a measured capacity, and its figures replace this map's cost ratios) (`examples/speed_vs_capacity_cache.jsonl`); `--report` writes `examples/speed_vs_capacity.json`. Results: `examples/results.md` section 35 and the
Inference Architecture Lab's `results/investigation/inv15_speed_vs_capacity.md`.

## Model churn: a smaller KV per token, or a mixture of experts (brief INV-16)

`ModelSpec.kv_scale` (default 1.0, off) multiplies the KV bytes per token, so a published KV design is the multiple that reproduces its KV size: multi-head latent attention
(576 cached values a token a layer, from the DeepSeek-V3 config), a sliding-window hybrid (Gemma 3's one global layer in six with 1,024-token windows, 0.19 of dense on the `agent`
trace, an ASSUMPTION because a capped layer is not a multiple of context). Two models were added to `MODELS`: `mixtral-8x22b` (config.json: 141B parameters, 39B active) and
`deepseek-v3-shape` (an approximation, stated in the source). `examples/model_churn.py` re-runs INV-15's cells (3 x 3, the same axes) per shape, the three measured presets, INV-08's
placement winner check, a KV-multiplier ladder down to 1/16 of dense GQA at the cell nearest a crossover, and a second seed of INV-15's 70B map (869 new runs on top of INV-15's 666, two
workers, `nice`, 8 GiB cap); `--report` writes `examples/model_churn.json`. With the option off every earlier number is bit-identical: `tests/test_model_churn_inv16.py` re-checks
the 14 INV-02 and 4 INV-08 golden digests, the SHA-256 of the two earlier trace files, and that INV-15's cached jobs keep their identity. Results: `examples/results.md` section 36
and the Inference Architecture Lab's `results/investigation/inv16_model_churn.md`.
## Per-stage pipeline: does stage fill hold? (brief INV-18, opt-in)

`Parallel.pipeline = "stages"` (CLI `--pipeline stages`; fields `pipeline_mb_rows`, `pipeline_launch_s`; `pp_microbatches` is how many micro-batches the running rows are split into, default pp) makes every pipeline stage its own server
(`sim.StagedInstance`, `CostModel._parallel_stages`). A micro-batch of rows moves stage to stage over the stage link (`LINKS`, labelled illustrative), different micro-batches occupy different stages at once, and a row's
next token cannot start before its previous one has left the last stage (asserted at every launch). Limits that bind, each counted: the per-token dependency, the micro-batch size, the KV capacity (the smallest of the stages', `CostModel.kv_capacity_per_stage`) and the stage-link bandwidth and latency.
Colocated, chunked batching only (other combinations raise `ValueError`). With the option off every earlier number is bit-identical: `tests/test_bit_identical_inv18.py` (digests of the INV-10 overlap runs, computed on 53c82e8) beside the INV-02, INV-08 and INV-10 fixtures and the trace hashes of `tests/test_reasoning_inv15.py`.
Tests (`tests/test_pipeline_stages_inv18.py`): a hand-computed 2-stage flow, a hand-computed single request, the dependency rule, throughput rising with sessions until the stage bound and then flat, KV capacity binding the running rows, the link bound, the launch-rate bound.

`examples/stage_fill.py` replaces INV-10's assumed bubble filling with simulation: INV-15's speed-first design at 1x to 24x the INV-15 probe's sessions (40 k sessions at 3 k per second), Llama-3-70B and 8B, three INV-15 cells each, 42 runs, one seed
(`examples/stage_fill_cache.jsonl`; `--report` writes `examples/stage_fill.json`). Results: `examples/results.md` section 37 and the Inference Architecture Lab's `results/investigation/inv18_stage_fill.md`.

Reading (each figure: method, then caveat):

1. **The pipeline fills past INV-10's assumption: 0.49 to 1.61 sessions per chip at 70B and 8.9 to 16.6 at 8B meeting the 30 ms per-token target, 185% to 314% (70B) of the stage-fill reading.** Method: the saturation runs, scored with INV-08's rule, nothing extrapolated above a simulated point. Rung R4. Caveat: INV-10's reading started from a probe that held about 14 sessions in progress.
2. **Stage busy time does not bind: 70B busiest stage 34% to 38% busy at up to 900 sessions in progress (per-token p95 reaches 31 ms; the coding anchor misses the target at 16x); 8B is KV-bound (92% to 99% used, busiest stage 81% to 93%).** Rung R4. Caveat: 70B capacity is a lower bound (the grid stops at 24x).
3. **Superseded by INV-20: the 70B cost ratio at the simulated fill is 3.2x to 3.8x (INV-15: 19.9x to 46.8x; stage-fill reading 3.5x to 4.6x); 8B 1.57x, 0.30x and 0.27x.** Rung R4. Caveat: the capacity-first side is INV-15's old probe, which holds at most about 300 sessions in progress; the ratios are biased towards speed-first; INV-20's measured capacities replace them (70B: capacity-first cheaper by 1.3x to 47x, section INV-20 below).

Assumptions (labelled in the code): the scheduling overhead of a micro-batch is latency, not a stage hold; each micro-batch carries 1/pp of the chunk budget (at least half of that); the running-row limit is lifted in the saturation runs; busy and link fractions are the steady-window means.

## Auditing the capacity probe: why two readings differ and how noisy a cost ratio is (brief INV-19)

`examples/probe_audit.py` re-runs the dense `agent` four-stack cell at 4 to 48 sessions for both KV modes (the 2.75x between INV-08 and INV-15 was one cell sitting 0.6 points under the 90% latency target at 40 sessions, after which the probe fell to 16 sessions; the two probes are the same code), and six cells (INV-15's 70B coding and reasoning anchors at 2% and 50% tool share, the dense `agent` preset, one 8B cell) for five seeds under the old probe and under a new opt-in one. `examples/capacity_bisect.py` brackets the capacity by bisection on the session count (a measured run on each side, no utilisation-law factor; `memory_hierarchy.score(..., extrapolate=False)`); above 40 sessions the arrival rate grows as 3 n / 40 per second so the burst keeps its length. The old probe and `score`'s default are untouched and bit-identical: `tests/test_capacity_bisect_inv19.py` re-checks a SHA-256 of `score` over every cached record of INV-08, INV-15 and INV-16 (fixture `tests/fixtures/inv19_score_golden.json`, computed on origin/main before the change), the 14 INV-02 and 4 INV-08 golden digests and the earlier job identities. 603 recorded runs (588 in `probe_audit_cache.jsonl`, 15 superseded ones in `probe_audit_stale_rate3_cache.jsonl`), 1 to 2 workers, `nice`, 8 GiB cap; `--report` writes `examples/probe_audit.json`. Results: `examples/results.md` section 38 and the Inference Architecture Lab's `results/investigation/inv19_probe_audit.md`.

## The corrected crossover map (brief INV-20)

Brief INV-20 (2026-12-05), rung R4 (simulation; nothing measured). No simulator code changed: `examples/corrected_map.py` re-runs INV-15's map with INV-19's bracketing probe (`capacity_bisect`, `score(extrapolate=False)`) for both designs: 70B on the full 6 x 6 grid with 2 seeds, 8B on a 3 x 3 grid with 1 seed, and the three measured workloads at 70B with 2 seeds (174 brackets; INV-15's, INV-16's and INV-19's cached runs are reused where the job is identical), plus the speed-first design under INV-18's per-stage pipeline at the two 70B anchor cells (one seed) and INV-16's KV ladder at its one cell. `python examples/corrected_map.py --plan | --wait | --phase stages | ladder | extend | --report` -> `corrected_map.json`.

1. **With a measured capacity the capacity-first design is cheaper per successful task in all 36 of 36 cells of the 70B map and in every one of the 72 cell-seeds, by 1.3x to 47x at the simulator's price rule; the gap is 1.3x to 1.7x in the coding corner and 13x to 47x in the reasoning corner. INV-40 reprices the map with 2026 and 2027 memory prices: 36 of 36 cells at 2026 middle prices and 31 of 36 at the reported spot price of HBM.** Per cell, the geometric mean over two seeds of the speed-first cost over the capacity-first cost; the range over single seeds is 1.1x to 50x. The three measured workloads give 2.1x (`agent`), 1.5x (`agent-measured`) and 4.0x (`agent-public`). At 8B (3 x 3 cells, one seed) the gap is 2.3x to 17x. Rung R4. Caveat: The speed-first cost holds only if its cluster is kept at 534 to 3,308 sessions in progress (the capacity-first chip holds 25 to 469). The price rule is an assumption. 9 of 174 brackets did not close, so those ratios are upper bounds.
2. **There is no cost crossover on this map: the closest cell is the coding shape (309 input tokens per output token) at a 2% tool share at 1.3x (1.1x to 1.6x over two seeds), and no seed of any cell favours the speed-first design.** The band from the seed spread never reaches 1: the lowest single-seed ratio is 1.1x. In the coding column the ratio is 1.3x to 1.7x across the tool-share axis, so the coding corner is near parity but on the capacity-first side. To be level on cost, the speed-first chip's price per hour would have to be 77% of what the price rule gives it at the nearest cell and 2% at the farthest. Rung R4. Caveat: Two seeds. The speed-first chip's price is INV-08's assumed rule (an H100 at $3.00 an hour). A crossover could appear with a lower price or with workloads outside the map. INV-18's per-stage model, bracketed the same way at one seed, puts the speed-first design at 4.7x the capacity-first cost at the coding anchor against 1.2x in the map's model and 16x the capacity-first cost at the reasoning anchor against 14x in the map's model: the map's model is the kinder reading for the speed-first design, so the near-parity of the coding corner is not robust to the model of the pipeline.
3. **The break-even value of time is $1.38 to $71 an hour at 70B and $0.97 to $8.90 at 8B: the faster design has the lower total cost for someone waiting at a developer's wage, and not for an unattended agent.** At $0 an hour capacity-first has the lower total in all 39 70B points (the map and the three measured workloads). At a loaded developer cost of $57, $93 and $147 an hour speed-first has the lower total in 38, 39 and 39 of 39 points. INV-17 had $83 to $912 an hour. Rung R4. Caveat: The wage is for someone idle for the whole task. The speed-first cost needs its cluster kept full. Tool time is the same on both designs, so v* rises with tool share, from $1.38 to $5.94 at 2% to $3.64 to $71 at 90%.

Run notes: brackets run in 2 worker processes (`nice`, `systemd-run MemoryMax=8G`, load gate); a first pass with a ceiling of 2,560 sessions left 14 speed-first brackets open; a re-run of those with a ceiling of 10,240 sessions in two workers was killed by the 8 GB cap after 4 closed, and one more (the nearest to parity) was re-run with one worker. Nine brackets stay open (upper-bound ratios of 3.2x or more) and are flagged in the JSON. The earlier records stay in `corrected_map_brackets.jsonl`; the later line of a key replaces the earlier in the report. Tests: `tests/test_corrected_map_inv20.py`. Write-up and correction of INV-15, INV-16 and INV-17: `Inference_Architecture_Lab/results/investigation/inv20_crossover_map.md`.

## Reference-system bottlenecks (brief INV-25)

Rung R4 (simulation; nothing measured). No simulator code changed: `examples/reference_bottlenecks.py` brackets the capacity (INV-19's `capacity_bisect`) of Llama-3-70B, Llama-3-8B and Mixtral-8x7B on H100 and B200 (the simulator's chips-per-instance rule, two instances scaled to an 8-GPU node, INV-06's stack with the parked KV going to host DRAM over each GPU's PCIe link) for the `agent-measured`, `agent-public` and an INV-15 reasoning-heavy workload, and logs every step of the capacity run through an opt-in wrapper on `ScheduledInstance.sched_step` (installed only by the script; bit-identical results, tested) to split a task's wall time and the device's time and energy into prefill, decode, queueing, host link and tool wait. Extra runs per cell: a host scheduler at INV-12's 200 µs case, KV kept instead of parked, 2 and 8 sessions (the idle-power cross-check against INV-04b), and at the first count that misses the target the HBM capacity, the HBM bandwidth or the compute doubled in turn (the doubling that regains the 90% target names the limit). `python examples/reference_bottlenecks.py --plan | --wait [--only 70b,8b,mixtral] [--workloads ...] [--extras light,sched,keep,c2,c8,cf-kvcap,cf-bw,cf-flops] | --report` -> `reference_bottlenecks.json`. Tests: `tests/test_reference_bottlenecks_inv25.py`. Write-up: `Inference_Architecture_Lab/results/investigation/inv25_reference_bottlenecks.md`.

## Usage mix and independently timed workloads (brief INV-24)

Brief INV-24 (2026-12-05), rung R4 (simulation). Three agent workload presets, additive (new registry keys and trace files; every earlier case of the INV-02 golden digests and both older trace files are re-checked in `tests/test_usage_mix_inv24.py`): `agent-timed-public-interactive` and `agent-timed-public-unattended` (TraceLab, 52 users, Claude Code; the unattended preset is sessions with fewer than 3 typed messages and 50 or more steps) and `agent-measured-subagent` (the author's sub-agent class). Built by the Lab's `scripts/inv24_presets.py`: the INV-01 generator, with tool waits drawn from the observed quantiles (a lognormal with the observed median misses the mean by a factor of 2 to 4), the mean new input or long output set to the observed mean where the fitted sigma is above 2, and the parent tasks ordered so that every prefix is a stratified sample of per-task tool time. `examples/usage_mix.py` runs INV-13's decisive cells (234 runs), INV-20's two designs with INV-19's bracketing probe (44 brackets, 70B two seeds and 8B one seed on the presets; 70B one seed on seven weighted mixes) and writes `examples/usage_mix.json`; the run cache holds 595 simulations. Two protocol notes: the interactive preset fails the uniform 2 s first-token target at every load for the capacity-first design (one call in four to five is a cold first call), so a `-first10` variant allows 10 s to the first token of a session's first call (an assumption; same simulation, different attainment test); and five capacity-first brackets whose burst fell back to a whole-run window are re-checked at steady Poisson arrivals (`--phase steady`). Findings are in the Lab's `results/investigation/inv24_usage_mix.md`.

## Prompt-lookup (n-gram) drafter (brief INV-22, opt-in)

Brief INV-22 (2026-12-05), rung R4 (simulation), calibrated on one measured GPU run (Colab L4, 4 Dec 2026, one repeat). `Speculative(drafter="lookup")` (`--drafter lookup --ngram-share S
[--ngram-curve power|linear]`, `src/disagg_sim/speculative.py`) models vLLM's `ngram` method (prompt lookup: the last 2 to 4 tokens are searched for earlier in the request's own text, the tokens that
followed are the draft, the target verifies them in one pass; CPU only, no draft model): no draft compute, no draft weights, no draft KV; a CPU search of `lookup_s_per_token` seconds
(default 1e-8, an assumption) per context token per row per step added to the step; acceptance by the repeated-4-gram share `ngram_share` of the context, `q_j(s) = s ** theta_j` (the chance that at
least j drafted tokens are accepted, one draw per step, positions nested), the exponents fitted to the L4 run's server log (pooled per-position acceptance 0.809, 0.615, 0.540, 0.504) and the share of
that run's prompts (0.3658); `curve="linear"` is the proportional bracket through the same point. `drafter="head"` (the default) is the earlier model and every earlier number is bit-identical
(the golden digests of INV-02, INV-06, INV-07, INV-08 and INV-10 and `tests/test_ngram_drafter_inv22.py`).

`examples/ngram_drafter.py` (252 runs, seed 1, 2 workers, about 8 minutes) runs the speculative lever with both drafters on INV-06's twelve cells (8B and 70B, H100, B200 and the SRAM chip,
`agent` and `agent-measured`): the head, the lookup at six shares on both curves, its CPU cost at a tenth and ten times, and both drafters on top of the four other levers -> `examples/ngram_drafter.json`,
results section 40 and the Inference Architecture Lab's `results/investigation/inv22_ngram_drafter.md` (the L4 check, the tables and the prediction for the next GPU run).

Reading (each figure: method, then caveat). (1) On the datasheet L4 preset the lookup gives -30.6% and -23.9% energy per task at 2 and 8 concurrent sessions
against the measured -33.1% and -25.1% and the committed head prediction's +6.6% and +10.1%; this is a consistency check (the acceptance comes from the same run),
and speed is overstated at 8 concurrent sessions (tokens/s/user +206% against +127%). (2) At a share of 0.26 the lookup changes energy per task by -25.6% to -9.7% (calibrated curve)
or -24.0% to -8.2% (proportional curve), the head by -24.0% to -3.3%; it is ahead of the head in 12 and 11 of 12 cells, and costs energy in every cell when nothing repeats
(+2.0% to +11.8%). No share was measured on any agent trace, so it is an axis. (3) The CPU search cost decides the outcome on the fastest chip: at ten times the assumed cost the lookup costs energy
in 2 of 12 cells. Caveats: one run fixes the acceptance at one share (neither curve is tested at another); one seed; every row verifies gamma + 1 positions even without a match.
## The coding corner under two pipeline models and other model shapes (brief INV-21)

Brief INV-21 (2026-12-05), rung R4 (simulation; nothing measured). No simulator code changed: `examples/coding_corner.py` brackets the speed-first design under INV-18's per-stage pipeline (`--pipeline stages`) at the 70B coding shape (309 to 1) and the 99 to 1 shape, six tool shares, seeds 1 and 2 (24 brackets), the Mixtral-8x22B and DeepSeek-V3 shapes at both shapes and three tool shares (seed 1, 24 brackets), and INV-16's KV ladder with a ceiling of 10,240 sessions. `python examples/coding_corner.py --phase stages | shapes | ladder --wait` then `--report` (writes `examples/coding_corner.json`). Results: per-stage 2.1x to 6.5x the capacity-first cost in the coding column against 1.3x to 1.7x in the map's model; no crossover; the closed KV ladder 1.3x to 1.7x. Section 42 of `examples/results.md`; tests `tests/test_coding_corner_inv21.py`; write-up in `Inference_Architecture_Lab/results/investigation/inv21_coding_corner.md`.

## Measured device model and projection (brief INV-07, opt-in)

The default device multiplies datasheet peaks by two constant efficiencies (`flops_eff`, `bw_eff`). With
`--device-model fitted:FILE` the constants are replaced by curves fitted to GPU microbenchmarks, and the power coefficients by
fitted ones. With the option off, every number is **bit-identical** to before (`tests/test_bit_identical_inv07.py` reruns
the digests of `tests/fixtures/inv02_golden.json`, computed before the model existed, on 15 configurations).

* **Where the file comes from.** `scripts/device_bench/bench.py` in
  [Decoder_Architecture_Explorer](https://github.com/BrendanJamesLynskey/Decoder_Architecture_Explorer) measures a GPU
  (memory bandwidth against transfer size and for paged KV-block gathers; matmul against M, N, K in bf16 and fp8; attention;
  host link; the real vLLM step; idle and loaded power); `fit.py` fits and writes the JSON (schema `device_fit_v1`, documented in
  that repo's `docs/investigation.md`), with about 20% of the points held out and the error on them reported. Until a real run
  exists no measured file is in this repository: `tests/fixtures/device_fit_synthetic_h100.json` is made of round numbers written
  by hand, flagged `"synthetic": true`, and the simulator puts "SYNTHETIC data" in the device name of any run that uses it.
* **How a step is timed** (`CostModel._fit_tc_tm`; the module docstring of `src/disagg_sim/fitted.py` has the forms):
  compute time is the step's FLOPs over the peak times the matmul efficiency at M = tokens in the step, N = d_ff, K = d_model
  (the model's largest matmul: an assumption); memory time is the weight bytes at the streaming efficiency for that transfer size
  plus the KV bytes at the decode-attention efficiency for (context per sequence, sequences), or at the streaming efficiency in a
  step that also prefills; the step takes the larger, plus the fitted per-step overhead (replacing `--step-overhead`). Energy uses
  the fitted idle power with the model loaded and the fitted joules per FLOP and per byte. `--device-model` applies to every pool whose
  device is the preset the file was fitted on, and also replaces `--host-link` by the measured pinned host-to-device
  bandwidth and latency. Prefill attention is timed at the matmul efficiency (its curve is fitted and reported only).
  Tensor/pipeline parallelism and the two-tier SRAM memory are refused with a fit (a `ValueError`), not silently approximated.
* **Projection to an unmeasured device.** `--device-model fitted:h100.json --project b200` runs on the B200 preset's datasheet
  peaks (bandwidth, FLOPs, memory, board limit, as the preset has them) and its own power coefficients, with the **H100's
  measured efficiency curves and per-step overhead**. The assumption is that a GPU reaches the same fraction of its own peak at the
  same shape (the same M, N, K, transfer size and context). It is not measured for the target, and the device name in every
  report reads "B200 [projected from H100 efficiencies]". Where it is likely to be wrong: a part with a different ridge point changes
  the shape at which a kernel stops being latency-bound, a new generation brings new kernels, and the per-step overhead is a host
  property carried over unchanged. The check on it is a later measurement on the target (`docs/investigation.md` in the lab
  repository, "Confirmation loop"). `--project` sets `--device` to the target.
* **Presets** `t4`, `l4` (Python only; datasheet peaks, illustrative idle and dynamic power) and `a100-40g` are pinned in
  `tests/test_small_gpu_presets.py`.

## Modelling assumptions (read before trusting a number)

* By default a tensor-parallel group is treated as one larger device, with **no all-reduce cost**. With
  `--tp/--pp/--ep` (brief 20A2) the communication is priced first-order: α-β ring all-reduces (2(n−1) latencies
  of the link's 5 µs each, so small steps are latency-bound and TP8 is pessimistic against NVSwitch systems'
  in-switch reductions), not overlapped with compute; pipeline stages run GPipe micro-batches within a step, with
  no pipelining across steps (serving engines keep several batches in flight), so pipeline parallelism shows its
  cost and not its throughput; expert load imbalance stretches only expert FLOPs.
* Storage formats change bytes (block scales included) and, on a device with units for the compute format, the
  FLOP rate and energy per FLOP (iso-power); weight-only formats dequantise for free. **Accuracy is not simulated.**
* Speculative decoding accepts each drafted token independently with probability α (Leviathan et al.'s
  assumption); α is a parameter, not a property of the draft. A verify pass's tokens arrive together (their ITLs
  after the first are 0).
* KV is transferred **after** the whole prefill (no layer-wise streaming), FCFS over
  `channels` independent link channels.
* By default each sequence reserves its full KV (prompt + output) at admission, with no
  pre-emption, swapping, prefix caching or chunked prefill. The brief-20A1 levers add those to
  colocated instances and (brief 20A2) to disaggregated pools, where the prefill pool's cache holds prompt
  segments but not replies (they are generated on the decode pool). They are
  roofline-priced: chunking costs only its weight and KV re-reads plus the step overhead (no kernel
  or tile-quantisation penalty, so chunking overhead is far below Sarathi-Serve's measured ~25% at
  512 tokens); paged attention has no kernel slowdown; swapping costs blocks × link latency + bytes /
  bandwidth, serialised before the next step; a cached segment rounds up to whole KV blocks; prefix
  caching with swap preemption is not modelled.
* Agent sessions (brief INV-02): a step is one request, released a tool wait after the previous one finishes; the
  session holds no request meanwhile. A sub-agent's first step is released by the parent's spawning step and the parent's
  next step joins the sub-agents (the later of its own wait and the slowest sub-agent). The KV policy over a wait is
  `--tool-wait-kv`: "discard" is what the simulator did before (freed; a prefix cache may still hold the segment), "keep"
  pins it (a kept context is dropped if the device runs out of room, and then recomputes), "swap" parks the whole context in
  host memory over `--host-link` (host memory unlimited; the transfer is added to the next step of the instance, as for swap
  preemption), "adaptive" picks per wait by a waste estimate in token-seconds of device KV memory (InferCept's idea, a
  simplification of its cost model). Keep, swap and adaptive route the resumed step to the instance that holds its KV and
  are colocated-mode only. Per-task energy shares each batched step's dynamic energy by tokens in the step and the static
  power of the whole cluster by task latency; a retry model (an unstructured step fails to parse with probability `p`,
  default 0.05, an **assumption**; retried up to 3 times; a masked step never fails) is applied after the simulation and does
  not load the system. Prices per device-hour are illustrative.
* The `sram-asic` preset is a two-level memory (SRAM, then HBM) with static placement: the weights fill the SRAM first and the
  SRAM left over holds as much of a step's KV traffic as fits. No migration, no tensor parallelism and no CED with it, and an
  instance of n chips is one bigger device. Every number is illustrative and pinned in `tests/test_agentic.py`.
* Efficiency factors (MFU/MBU derating) are constants, not shape-dependent, **unless the opt-in measured device model is on** (`--device-model fitted:FILE`, below). Its power coefficients are illustrative until a fit replaces them.
* Disaggregated TPOT includes the KV transfer and decode queueing (DistServe's definition); TTFT
  does not (the first token leaves the prefill pool), except under CED with the replay on decode, where
  the first token comes from the decode pool and TTFT includes the hand-off.
* The CED models are dense Llama-3 shapes split half and half (DeepSeek-V4.1-Flash is a MoE with
  compressed sparse attention). A replayed token is charged a whole decoder layer (its local K/V
  included, standing in for the paper's sliding-window branch), and CED does not change the KV size:
  the paper's KV savings come from cross-layer sharing and FP4, which are not modelled.
* The accuracy of compressed KV is not modelled.
* DVFS is continuous (compute clock fraction `s ≥ s_min`, energy per op ∝ s²); real parts
  have discrete operating points, voltage floors and transition latency. Static power is
  charged for the whole run (no power gating).

Each of these is an exercise in deck 05, slide 10.

---

## How the measurements are made

The tools and methods this repository measures with are explained, with their overheads, accuracy and pitfalls, in [SimEng 12: Measurement Tools and Methods](https://brendanjameslynskey.github.io/SimEng_12_Measurement_Tools_and_Methods/) and the series glossaries:

* [roofline cost model](https://brendanjameslynskey.github.io/LLM_Hub_Inference_Simulators/#g-roofline)
* [queueing-theory checks (M/D/1)](https://brendanjameslynskey.github.io/LLM_Hub_Inference_Simulators/#g-queueing)
* [hot-spot attribution](https://brendanjameslynskey.github.io/LLM_Hub_Inference_Simulators/#g-hotspot)
* [Perfetto traces](https://brendanjameslynskey.github.io/LLM_Hub_Inference_Simulators/#g-perfetto)
* [calibrating power coefficients with DCGM](https://brendanjameslynskey.github.io/SimEng_12_Measurement_Tools_and_Methods/#card-dcgm)

## Capacity-first without HBM, and a GB10 preset (brief INV-26)

Rung R4 (simulation; nothing measured). Additive and opt-in: every earlier job and number is unchanged (the bit-identical tests and a re-simulated cached run in `tests/test_memory_without_hbm_inv26.py` pin it). `hardware.GB10` is a Python-only device preset for the DGX Spark's GB10 from NVIDIA's public figures (128 GB LPDDR5x unified at 273 GB/s, 140 W TDP); its BF16 and FP8 rates (125 and 250 TFLOP/s dense) and 25 W of static power are marked assumptions, since the page lists only "up to 1 PFLOP FP4" with sparsity. `memory_hierarchy.NOHBM` adds placements for a chip without HBM, built from the Hardware System Design Explorer catalogue's units: `lp2`, `lp4`, `lp8` (LPDDR5X-9600, x128 channels of 32 GB and 153.6 GB/s), `ddr5-8` (eight DDR5-6400 channels) and `lp4-sram` (1 GiB SRAM in front of `lp4`, the static two-level placement); DRAM PHY area beyond four HBM3e PHYs is added to the die. Opt-in job fields: `tp_force` (more chips per instance than the capacity rule, to buy bandwidth) and `weight_fmt` (weights and compute in a format, W8A8 for `fp8`). `examples/memory_without_hbm.py` brackets every variant (INV-19's probe), against the HBM capacity-first chip, the speed-first chip and the GPUs, for Llama-3-70B and 8B on the `agent-measured` and `agent-public` workloads, with INV-25's doubling test: `python examples/memory_without_hbm.py --plan | --wait | --report` -> `memory_without_hbm.json`. Tests: `tests/test_memory_without_hbm_inv26.py`. Write-up: `Inference_Architecture_Lab/results/investigation/inv26_memory_without_hbm.md`.

## The agentic scenario (brief INV-28)

Brief INV-28 (2026-12-06), rung R4 (simulation). `examples/agentic_scenario.py` scores design points on the scenario AGS-1, defined in the Lab's `docs/agentic_scenario.md`: two workloads (`agent-timed-public-interactive-first10`, `agent-timed-public-unattended`), INV-19's bracketing probe with the scenario's rules (90% of calls inside 2 s and 30 ms, a 10 s first call for interactive turns, and for unattended sessions a median task time under load of at most 1.25 times its light-load value, an assumption), and INV-25's doubling test at the first failing count. Design points: INV-20's capacity-first and speed-first chips (cached INV-24 runs answer), H100 and B200 (parked-KV stack), INV-26's no-HBM chips, and an opt-in `gb10` placement (the GB10 preset, one box, an assumed price of $4,000 over three years) added only inside the script; no earlier job changes. 26 brackets, 205 simulations (`agentic_scenario_cache.jsonl`, `agentic_scenario_brackets.jsonl`, `agentic_scenario.json`). Tests: `tests/test_agentic_scenario_inv28.py`. Findings are in the Lab's `results/investigation/inv28_agentic_scenario.md`.

## Follow-ups to the usage mix, the screen and the reference bottlenecks (brief INV-30)

Rung R4, examples only; no simulator code changed. (1) `examples/usage_mix.py` records the KV the sessions hold over every session's whole life (`kv_demand_run`, `--phase kvrun` re-simulates the capacity-point run of each mix bracket into `usage_mix_kv_run.jsonl`): the steady window of a burst run covers the first minutes of sessions that last tens of minutes, so its contexts are the early ones, about a third of a session's average; `demand_run` is checked in `tests/test_usage_mix_inv24.py`. Every other field of `usage_mix.json` is unchanged. (2) `examples/screening.py` summarises per-cell gains by the geometric mean of the per-cell ratios (lever over baseline), keeps the median beside it in the JSON, and ranks by the geometric mean of the three metrics' ratios; the movement of a gain when one input moves (percentage points) stays a median; checked in `tests/test_screening.py`. (3) `examples/reference_bottlenecks.py` is run on `--workloads timed-interactive,timed-unattended,subagent` (12 more cells; same cache files).

## Step log for the load-release study (brief INV-32)

`examples/load_release.py` records one row per step of one instance (start, chip busy seconds, compute and memory joules, chips, decode rows, prefill tokens, prompts finishing) for the capacity-first and speed-first chips at Llama-3-70B and 8B on the measured interactive and TraceLab interactive workloads, at INV-26's and INV-28's capacity counts and at light load (`--plan`, `--run`; about 2.5 minutes), run-length encoded, into `examples/load_release_raw.json` (git-ignored; the Lab keeps the copy `results/investigation/inv32_raw.json`). Rung R4 (simulation; nothing measured). No library code changes: the script wraps three cost-model methods, `ScheduledInstance.sched_step` and `Instance.account_power` read-only, so a run with the wrappers times exactly what one without them does. The lab repository's `scripts/inv32_load_release.py` turns the log into core-rail current steps.

## INV-08's design points with the bracketing probe (brief INV-36)

`examples/inv08_bracketed.py` measures INV-08's shortlisted configurations again with the bracketing capacity probe of INV-19 (`capacity_bisect`): seed 1 (seeds 2 and 3: INV-38 and INV-41 below), a run on each side of the largest session count that meets the latency target, a light-load run per configuration. Opt-in and additive: nothing in `memory_hierarchy.py` changes and INV-08's results are untouched. `--plan`, `--stage a|b`, `--models`, `--skip-heavy`, `--wait`, `--report` -> `examples/inv08_bracketed.json`. Tests: `tests/test_inv08_bracketed_inv36.py`. `--set inv41` (INV-41: every configuration that met the target at seed 1, for the sensitivity, robustness, KV and placement tables at three seeds). `--set inv44` (INV-44: the configurations that met the target at no count of 4 sessions or more at seed 1, at another seed) and `--light-only --seed N [--models ... --placements ... --presets ...]` (INV-44: the light-load run of brackets made without one). `--set inv38 --seed N` (INV-38): the four-stack chip, H100, B200 and the best SRAM placement of each cell again at seed N, `--report` -> `examples/inv08_bracketed_seedN.json`. Results: `examples/results.md` sections 43, 44, 45 and 46 and the Inference Architecture Lab's `results/investigation/inv36_inv08_bracketed.md`.
## Rack-swing step logs (brief INV-42)

`examples/rack_swings.py` reuses the step logger of `examples/load_release.py` for the `agent-measured-subagent` preset on the capacity-first chip (4 HBM3e stacks) at Llama-3-70B and 8B: fan-out bursts (k = 1, 4 and 8 sessions per instance arriving together, five rotations of the preset's parent-task order each, both instances of a run logged) and steady runs at three arrival rates and three seeds (`--plan`, `--run`; about 7 minutes for the 44 runs kept), run-length encoded, into `examples/rack_swings_raw.json` (git-ignored; the Lab keeps the copy `results/investigation/inv42_raw.json`). Rung R4 (simulation; nothing measured). No library code changes and the simulator's defaults are untouched; the rotation registers extra presets (`agent-measured-subagent-rotN`) in the registry at run time. Note: a run's `seed` changes arrival times, not which tasks a burst takes, so bursts with different seeds are the same session draw; the rotation is what makes draws differ. The lab repository's `scripts/inv42_memory_rail_rack_swings.py` builds the rack from the logs.

## Per-instance session draws and the speed-first chip (brief INV-43)

`examples/rack_swings_draws.py` follows `examples/rack_swings.py` (INV-42) for the rack-swing study. Every burst run takes its own random order of the sub-agent preset's 40 parent tasks (`shuffled_preset`, seeded by the draw number; the preset is registered as `agent-measured-subagent-drawN` at run time), so a rack of 23 to 71 instances can take a distinct session draw per instance (a run holds two instances, both logged): fan-out bursts of k = 1, 4 and 8 sessions per instance on the capacity-first chip at Llama-3-70B and 8B, 12 draws for k = 1, 12 (70B) or 36 (8B) draws for k = 4 and 8. It also logs the speed-first chip (1 GiB SRAM and one HBM3e stack, a pipelined instance of 280 chips at 70B and 24 at 8B; instance 0 only, step-averaged) for bursts of 8, 32 and 128 sessions over three draws and for steady Poisson load over three seeds (`--plan`, `--run`, `--kind`; about 25 minutes for the 144 runs), run-length encoded, into `examples/rack_swings_draws_raw.json` (git-ignored; the Lab keeps the copy `results/investigation/inv43_raw.json`). Rung R4 (simulation; nothing measured). No library code changes and the simulator's defaults are untouched. The lab repository's `scripts/inv43_memory_staging_speed_rack_draws.py` builds the racks from the logs.

## Per-stage log of the pipelined instance (brief INV-46, opt-in)

`Instance.stage_log_window = (t_lo, t_hi)` (default `None`: nothing is recorded and every earlier number is bit-identical, tests/test_stage_log_inv46.py) makes an instance that uses pipeline overlap (INV-10, `Parallel.pp_microbatches` above 1) append one row to `Instance.stage_log` for every step that starts inside the window: start, step seconds, micro-batches, period, the busy seconds of a first, a middle and a last stage per micro-batch (`OverlapStepCost.stage_times`, returned by `CostModel._parallel_overlap`) and the dynamic watts of a busy stage's chips. The simulator still step-averages power; a study that wants a stage's pulses lays the micro-batches out evenly over the period (the schedule the step-time formula assumes). `examples/rack_swings_stages.py` runs the speed-first chip of INV-43 at about a dozen and about 150 sessions in progress, three seeds, 70B and 8B (12 runs) and keeps a 5 s window of rows.

## Host-CPU starvation (brief INV-37, opt-in)

`SimConfig.host_cpu = hostcpu.HostCpu(...)` (default `None`: every earlier number is bit-identical, tests/test_host_cpu_inv37.py runs the golden digests with it off, and a host that costs nothing changes no summary number) puts a pool of host cores in front of the scheduled colocated instances. The simulated slice gets `cores_per_node x accelerators / 8` cores. Four kinds of work queue for them: per call, `call_base_s` plus `tokenise_s_per_token` and `hash_s_per_token` times the prompt length, before the request reaches an engine; per step, the scheduler (`step_base_s + step_per_seq_s x batch`) and `detok_s_per_token` per emitted token on one core; per step, `mask_s_per_token` per constrained token (`mask` = "structured" rows marked by the trace, "all", or "none") over at most `mask_threads` cores; and, with `tool_cpu_share` above 0, a core for that share of each tool wait (a busy host stretches the wait). With `overlap` the next step's work is issued when a step begins and only what is still running at its end stalls the device (SGLang's zero-overhead scheduler, vLLM V1 async scheduling); the first step after an idle gap waits in full. Not combined with `sched`, `fast_forward`, disaggregation or staged pipelines. `SimResult.host` carries core-seconds by kind, step stalls, call delays and tool delays; `Request.cpu_s` the host wait each request saw.

`examples/host_cpu_starvation.py` repeats INV-25's capacity runs (`reference_bottlenecks_brackets.jsonl`, 26 cells) with the host model at 4 to 64 cores per 8 accelerators in six variants (serving work only, every token masked, costs x4, no overlap, all three, tools on the host) and, for cells that still lose capacity, larger counts (`--plan`, `--wait`, `--extend`, `--report`; about 600 runs, a few hours at two workers). Unit costs are inputs with a source or the word ASSUMPTION in the lab repository's `results/investigation/inv37_host_cpu.md`, which also turns the log (`examples/host_cpu_starvation.json`, git-ignored; the Lab keeps the copy) into the answer to RQ-28. Rung R4; nothing measured on hardware. Reading: host work is at most 0.5% of task time, and 16 cores per 8 accelerators (about 2 per accelerator) keep every cell at its capacity; tools on the host, or host work that is not overlapped with the device step, bind.

## Latency at concurrency (brief INV-47)

`examples/latency_at_concurrency.py` runs the lab's design points (capacity-first four-stack HBM3e chip, speed-first SRAM chip, H100 and B200 nodes, an LPDDR5X appliance, and the speed-first chip at BF16 weights beside the FP8 one) at Llama-3-8B and Llama-3-70B with FP8 weights (`weights_fp8`, `weight_fmt` fp8; the BF16 chip counts kept for the HBM chips and the GPUs through `tp_force`, as INV-26's FP8 cells) on the two AGS-1 workloads (`usage_mix.INT + F10`, `UNA`), at 1, 2, 4, ... 128 sessions offered in a burst (INV-19's probe, `capacity_bisect.probe_job`), three seeds (`--plan`, `--wait`, `--designs`, `--sizes`, `--seeds`). Beside the run's own record each run stores the per-request quantiles of the steady window that the record lacks (time to first token for all calls, first calls and later calls; time per output token), and a light-load run per series gives the AGS-1U task deadline. `--adaptive` adds counts above 128 while the top count still meets the target (up to 1,024) and bisects each knee to within 12.5% (`settle`, `next_n`); `--crosscheck` re-runs INV-28's cached 70B LPDDR5X FP8 jobs through the wrapper and compares the record's fields (they agree); `--report` -> `examples/latency_at_concurrency.json` (git-ignored; the Lab keeps the copy as `inv47_raw.json`). Rung R4; nothing measured on hardware. Tests: `tests/test_latency_at_concurrency_inv47.py`. Results: the Inference Architecture Lab's `results/investigation/inv47_latency_at_concurrency.md`.

## One session's step, term by term (brief INV-47b)

`examples/inv47b_step_trace.py` takes INV-47's single-session job for a design and size and splits its decode step into the chip's own work (roofline of the weights and KV read, and the arithmetic), the tensor-parallel all-reduces (latency and data), the stage hops and the per-step overhead, from the same arithmetic as `CostModel._parallel` and `_parallel_overlap`; it raises if they do not add up to `step_mixed` (tests/test_inv47b_step_trace.py), and the run's median time per token equals the step. At the default link (NVLink 5 preset, 5 microseconds a ring step) 88% of the speed-first 70B step is all-reduce latency (160 all-reduces of 60 microseconds each, seven chips a layer). `--sweep` repeats the single session with the link latency per step at 5, 2, 1, 0.5 and 0.2 microseconds (`inv47b_step_trace_sweep.json`). `INV47B_LINK_US=1 python examples/latency_at_concurrency.py ...` runs INV-47's jobs for the three designs on the NVLink 5 preset with that latency into `latency_at_concurrency_link1us_cache.jsonl`; with it unset nothing changes (tests/test_inv47b_step_trace.py). The default link latency is unchanged, so every earlier result stands as run.

## Part of

The [LLM Inference Simulators](https://github.com/BrendanJamesLynskey/LLM_Hub_Inference_Simulators)
series on the [LLMs hub](https://github.com/BrendanJamesLynskey/LLMs).

## Licence

MIT — see [`LICENSE`](LICENSE).

## INV-48: a hybrid design point (SRAM weights, DRAM KV tier)

Opt-in placements `hyb-hbm1`, `hyb-hbm2`, `hyb-hbm4` and `hyb-lpddr` in `examples/memory_hierarchy.py`: the speed-first chip (1 GiB SRAM, `sram_holds_kv` False, weights in SRAM over N chips, the KV in the attached DRAM tier of one, two or four HBM3e stacks or the LPDDR5X pool) with the chip count set by SRAM capacity (`choose_chips_hybrid`: the heaviest layer stage and the whole weight set fit 90% of 90% of the SRAM; the embedding table is in the DRAM tier and not charged; 160 chips at Llama-3-70B BF16 against 280, 20 against 24 at 8B). The job key `ttft` adds the first-token quantiles to a run's record. `examples/inv48_hybrid.py` brackets the designs in INV-40's cells (`--plan`, `--wait`, `--report`; `--which heavy|light|pass2|link1`, `--park`), `examples/inv48_step_trace.py` splits one session's decode step into its terms at 5, 2, 1 and 0.5 microseconds per ring step (INV-47b's arithmetic). Every earlier job is unchanged (`tests/test_hybrid_inv48.py`). The write-up is the Inference Architecture Lab's `results/investigation/inv48_hybrid_sram_kv.md`.

## INV-49: one evidenced link-latency default

`hardware.LINK_LATENCY_US` is one table of the latency per all-reduce ring step for each link class (scale-up switch, Ethernet scale-up, board SerDes, in package) at a low, a middle and a high value, with the sources in the comment above it; `hardware.link_at(base, level, cls)` registers a copy of a `LINKS` preset at one of them. A ring all-reduce on n chips pays `2 (n - 1)` steps. The legacy presets (5 microseconds on every NVLink entry) are unchanged so that every earlier result reproduces; new work takes the middle value (0.4 microseconds for the scale-up switch). `examples/inv49_link_default.py` brackets the capacity-first, speed-first and hybrid designs in INV-40's headline cells at the three values (`--plan`, `--report`, `--extra`), `inv49_seeds.py` and `inv49_8b.py` add seeds and the 8B cell, and `inv49_knees.py <microseconds>` runs INV-47's knee on interactive 70B turns (seed 1, capacity-first, speed-first, B200) through `latency_at_concurrency.py`'s `INV47B_LINK_US`. Tests: `tests/test_link_latency_inv49.py`. The write-up is the Inference Architecture Lab's `results/investigation/inv49_link_latency_default.md`.

## INV-55: other attention types and the memory limit

`examples/inv55_attention_types.py` (`--multiples`, `--run --stage 1..11`, `--bind`, `--report`) runs the 70B body with the KV bytes and the attention arithmetic of latent attention (MLA), 8K and 32K sliding windows and 1-in-4 and 1-in-8 hybrids (constant-state layers), at FP8 weights and an FP8 KV cache, on the capacity-first chip (INV-51's three), the speed-first chip (INV-52's 112) and, new, 8 B200 or H100 GPUs with the KV parked to host memory, each against the grouped-query run of the same design, case and seed (INV-51's and INV-52's brackets are the references and are read, not re-run). A window's KV multiple is the workload's decode-weighted mean of min(context, window) over context (`--multiples`, `examples/inv55_multiples.json`). Two opt-in `ModelSpec` options, default 1.0 and bit-identical (the products stay integers): `attn_flops_scale` (decode attention arithmetic as a multiple of dense, 4.25 for absorbed latent attention) and `attn_prefill_scale` (prompt attention arithmetic; 1.25 for latent attention), reached through the job keys `attn_flops_scale` and `attn_prefill_scale` beside the existing `kv_scale`. The first runs (KV bytes only, `_b` in the report) are kept as the sensitivity. Tests: `tests/test_inv55_attention_types.py`, `tests/test_inv55_attention_flops.py`.

## INV-54: 4-bit weights with the 8-bit KV cache

`examples/inv54_4bit_weights.py` (stages 1 to 7, `--bind`, `--sizing`, `--check`, `--report`) runs INV-52's set with block-scaled 4-bit floating-point weights (`QUANT_FORMATS["fp4"]` = 0.53125 bytes a weight, 4.25 bits; existing format, unchanged): speed-first and hybrid (48 chips a copy at 70B, 5 at 8B by the unchanged rules), 16 chips of 8-channel LPDDR5X, and capacity-first on one, two and three chips. The KV cache is FP8 in every job (the primary stack's `kv-fp8`); `--check` builds each design's simulation and prints the bytes it will use. Three opt-in job keys of `examples/memory_hierarchy.py`, absent from every earlier job: `weights_fp4` (sizing at 4.25 bits), `fp4_x` (FP4 matmul rate of the generic chip as a multiple of BF16, default 4.0, twice FP8 as the B200 listing) and `weight_read_scale` (a new `ModelSpec` field, default 1.0 and bit-identical: weight traffic per step times the factor while residency stays at the stored bytes; the derated runs use 1.345, so reads cost as if 0.714 bytes a weight, the practitioners' 1.4x a precision step against 8 bits). Test: `tests/test_fourbit_weights_inv54.py`. Results and write-up are in the Inference Architecture Lab (`results/investigation/inv54_4bit_weights.md`).

## INV-52: the SRAM-weights many-chip designs at 8-bit weights

`examples/inv52_sram_fp8.py` (stages 1 to 6, `--bind`, `--sizing`, `--report`) brackets the speed-first chip (1 GiB of SRAM a chip, KV in HBM3e; 112 chips a copy at 70B and 10 at 8B at FP8 by the unchanged `choose_chips` rule) and the INV-48 hybrid (80 chips a copy at 70B, 10 at 8B by `choose_chips_hybrid`) with FP8 weights and FP8 compute in the INV-40 cells at the INV-49 middle (0.4 microseconds a ring step) and high (1.8) values, with INV-51's capacity-first FP8 brackets (and, new, the 8B capacity-first chip at FP8) as the same-precision reference. No simulator source changed: it uses the existing `weights_fp8` and `weight_fmt` job keys. Test: `tests/test_inv52_sram_fp8.py`.

## INV-51: many chips with the weights and the KV in external DRAM

`examples/inv51_multichip_dram.py` (stages 1 to 10, `--bind`, `--report`) runs LPDDR5X chips of 4 and 8 channels (FP8 weights at 70B) over 4 to 32 chips an instance and a GDDR6 many-chip chip in the INV-40 cells at the INV-49 link values and the old 5 microseconds, with capacity-first and B200 references. Two opt-in additions, neutral at their defaults: the placement `gddr6` (32 GB at 0.512 TB/s and 190 MB of SRAM in front; energy, PHY area and cost per GB are assumptions, `memory_hierarchy.GDDR6_UNIT`) with the link `eth-mesh` (200 GB/s, the Ethernet class latency through `link_at("eth-mesh", level, "ethernet-scale-up")`), and the job key `pp_force` (pipeline stages with `tp_force` chips each). Test: `tests/test_inv51_multichip_dram.py`.

## INV-50: a decode pool beside a prefill pool, and a configurable many-chip system

`examples/inv50_decode_beside_gpus.py` (stages 1 to 8, `--hand`, `--light`, `--verify`, `--report`) pairs three decode designs (the INV-48 hybrid, 16 LPDDR5X chips, the capacity-first chip) with a prefill pool of B200s, or (stage 8, the configurable system) with a prefill group of the same chip, in the INV-40 cells at the INV-49 default link, with INV-49 and INV-51's brackets as the references. Opt-in additions to `SimConfig`, all off by default (every earlier result reproduces): `decode_resident` (a session's KV stays on the decode pool over a tool wait and the tool-result prefill runs there; only first calls cross the link; needs `tool_wait_kv` keep, swap or adaptive), `kv_stream` (the hand-off streamed layer by layer under the prefill), `prefill_pool_budget` (the prefill pool's own token budget) and `prefill_affinity` (a step goes to the prefill instance that served its session's previous step). Test: `tests/test_disagg_resident_inv50.py`.

## INV-53: speculative decoding on a pipeline of chips

`examples/inv53_speculative.py` (stages 1 to 6, `--check`, `--cutoff`, `--placement`, `--report`) runs INV-52's like-for-like designs (speed-first 112 chips a copy at 70B, hybrid 80, capacity-first 3; 8-bit weights and the 8-bit KV cache of the primary stack) with a speculative setting: a draft head on the target's own chips (`hdKaNN`), prompt lookup at the INV-22c yields (`lk279`, `lk380`) and a separate Llama-3-8B draft on the same chips (`sm4a70`). `Simulation` refused speculation with pipeline parallelism; the new opt-in `Speculative.on_parallel` (default False, `repr=False`, bit-identical) allows it and prices the draft on the target's layout: a head runs on one stage's tp chips with that stage's all-reduces, a separate model is spread over the stages and each of its passes traverses the ring (layers rounded to a multiple of the stage count); stage-busy seconds are carried through `spec_cost` on a pipeline. Opt-in job keys of `examples/memory_hierarchy.py`: `spec_k`, `spec_alpha`, `spec_draft`, `spec_drafter`, `spec_share`. `--cutoff` and `--placement` are arithmetic on the cost model (the decode batch at which a verify pass stops paying; a draft on one extra chip behind a host round trip, not simulated). Test: `tests/test_speculative_pipeline_inv53.py`. Results and write-up are in the Inference Architecture Lab (`results/investigation/inv53_speculative.md`).
