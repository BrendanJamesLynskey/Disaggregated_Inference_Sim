"""Requests and the synthetic workloads that generate them."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Request:
    """One inference request, plus every timestamp the simulator stamps on it.

    Stamps are ``None`` until the request reaches that point. In colocated mode
    the KV-transfer stamps stay ``None`` because there is no transfer.
    """

    rid: int
    arrival: float
    prompt_len: int
    output_len: int

    prefill_start: float | None = None
    first_token: float | None = None
    prefill_done: float | None = None  # CED with the replay on decode: prefill ends before the first token
    kv_start: float | None = None      # link granted
    kv_ready: float | None = None      # KV landed on the decode instance
    decode_start: float | None = None  # admitted into a decode batch
    finish: float | None = None

    tokens_out: int = 0
    last_token: float | None = None
    itls: list[float] = field(default_factory=list, repr=False)
    adm_step: int | None = field(default=None, repr=False)   # used by FastDecodeInstance

    # Shared prefixes (brief 20A1; read only when SimConfig.prefix_caching is on). ``prefix`` is the
    # chain of cacheable segments the prompt starts with, ((key, tokens), ...) from the root (a system
    # prompt, then earlier turns of the same session); ``emit_key`` names the segment this request adds
    # (the rest of its prompt plus its output), which the next turn's chain ends with.
    prefix: tuple = field(default=(), repr=False)
    emit_key: str | None = field(default=None, repr=False)
    # Closed-loop sessions: released ``think`` seconds after request ``after`` (a rid) finishes.
    after: int | None = field(default=None, repr=False)
    think: float = field(default=0.0, repr=False)
    # ScheduledInstance state: prompt tokens to (re)compute, done so far, tokens out at (re)admission,
    # private KV units held, pinned prefix segments and the tokens they cover, units parked in host memory
    target: int = field(default=0, repr=False)
    done_prompt: int = field(default=0, repr=False)
    base_out: int = field(default=0, repr=False)
    alloc: int = field(default=0, repr=False)
    nodes: list = field(default_factory=list, repr=False)
    covered: int = field(default=0, repr=False)
    swapped_units: int = field(default=0, repr=False)
    # Speculative decoding (brief 20A2): this request's acceptance-draw generator state (None until first used)
    rng: int | None = field(default=None, repr=False)
    # Agent sessions (brief INV-02; every field is inert at its default, so a workload without them runs as before).
    # ``task`` names the session (parent agent and its sub-agents), ``agent`` the agent inside it (0 = parent) and
    # ``step`` the model call within that agent. ``structured`` marks a step whose output is a masked tool call.
    # ``spawn_of``: a sub-agent's first step is released when request ``spawn_of`` (the parent's spawning step)
    # finishes; ``after_all``: a step that also waits for the last steps of its sub-agents (a join), on top of
    # ``after`` + ``think``. ``energy_j`` / ``dev_s``: dynamic joules and device-seconds attributed to the request
    # (filled only when the simulation tracks them).
    task: int | None = field(default=None, repr=False)
    agent: int = field(default=0, repr=False)
    step: int = field(default=0, repr=False)
    structured: bool = field(default=False, repr=False)
    spawn_of: int | None = field(default=None, repr=False)
    after_all: tuple = field(default=(), repr=False)
    energy_j: float = field(default=0.0, repr=False)
    dev_s: float = field(default=0.0, repr=False)
    # Tool calls (brief INV-09; inert at their defaults). Stamped on the step that ends in a tool wait: its calls, their
    # tokens, the tokens after the first call is complete (``lead_tokens``), the wait's execution time and a predicted
    # wait for the KV policy; ``host_s`` is stamped by the simulator (the host round trip charged after the step).
    n_calls: int = field(default=0, repr=False)
    call_tokens: int = field(default=0, repr=False)
    lead_tokens: int = field(default=0, repr=False)
    tool_exec_s: float = field(default=0.0, repr=False)
    wait_hint: float | None = field(default=None, repr=False)
    host_s: float = field(default=0.0, repr=False)
    jumped_tokens: int = field(default=0, repr=False)
    cpu_s: float = field(default=0.0, repr=False)    # brief INV-37: seconds of host-CPU wait on this request (call work, step stalls)

    # ── derived latencies ────────────────────────────────────────────────
    @property
    def ttft(self) -> float:
        return self.first_token - self.arrival

    @property
    def tpot(self) -> float | None:
        """Mean time per output token after the first (DistServe's definition)."""
        if self.output_len < 2:
            return None
        return (self.finish - self.first_token) / (self.output_len - 1)

    @property
    def e2e(self) -> float:
        return self.finish - self.arrival

    @property
    def handoff_start(self) -> float:
        """When prefill finished: the first token, except under CED with the replay on decode."""
        return self.prefill_done if self.prefill_done is not None else self.first_token

    def stages(self) -> dict[str, float]:
        """Where this request's time went, stage by stage. Sums to e2e."""
        handoff = self.kv_ready if self.kv_ready is not None else self.first_token
        s = {
            "prefill_queue": self.prefill_start - self.arrival,
            "prefill": self.handoff_start - self.prefill_start,
            "kv_wait": 0.0,
            "kv_transfer": 0.0,
            "decode_queue": 0.0,
            "decode": 0.0,
        }
        if self.kv_start is not None:
            s["kv_wait"] = self.kv_start - self.handoff_start
            s["kv_transfer"] = self.kv_ready - self.kv_start
        if self.decode_start is not None:
            s["decode_queue"] = self.decode_start - handoff
            s["decode"] = self.finish - self.decode_start
        return s


@dataclass(frozen=True)
class LengthDist:
    """Token-length distribution: lognormal with a given mean and coefficient of
    variation, clipped to [lo, hi]. ``cv=0`` gives a fixed length."""

    mean: float
    cv: float = 0.0
    lo: int = 1
    hi: int = 32768

    def sample(self, rng: random.Random) -> int:
        if self.cv <= 0:
            x = self.mean
        else:
            sigma2 = math.log(1 + self.cv ** 2)
            x = rng.lognormvariate(math.log(self.mean) - sigma2 / 2, math.sqrt(sigma2))
        return int(min(self.hi, max(self.lo, round(x))))


def poisson_workload(rate: float, n: int, prompt: LengthDist, output: LengthDist,
                     seed: int = 0) -> list[Request]:
    """``n`` requests with exponential inter-arrival times (Poisson process)."""
    rng = random.Random(seed)
    t, reqs = 0.0, []
    for i in range(n):
        t += rng.expovariate(rate)
        reqs.append(Request(i, t, prompt.sample(rng), output.sample(rng)))
    return reqs


def chat_sessions(rate: float, n: int, prompt: LengthDist, output: LengthDist, seed: int = 0, *,
                  turns: int = 1, think: float = 0.0, system_prompts: int = 0, system_len: int = 0,
                  share: float = 1.0) -> list[Request]:
    """``n`` requests in sessions with shared prefixes, for prefix caching (brief 20A1).

    Sessions start as a Poisson process at ``rate`` per second; each has ``turns`` turns (the last
    session is cut at ``n`` requests). ``prompt`` is the *new* input of a turn and ``output`` its reply.
    With probability ``share`` a session opens with one of ``system_prompts`` system prompts (chosen
    uniformly) of ``system_len`` tokens. Turn k's prompt is the system prompt, every earlier turn's input
    and output, then its own input, so its ``prefix`` chain is (system prompt, turn 0, ..., turn k-1).
    Turns after the first are closed-loop: released ``think`` x Exp(1) seconds after the previous turn
    finishes (``after`` / ``think``), so the reuse distance is set by the think time and the load.
    ``arrival`` of a released turn is a placeholder until the simulator releases it. With ``turns=1`` and
    no system prompt this draws the same requests as ``poisson_workload``.
    """
    rng = random.Random(seed)
    t, reqs = 0.0, []
    sid = 0
    while len(reqs) < n:
        t += rng.expovariate(rate)
        sys_seg = ()
        if system_prompts and system_len and (share >= 1.0 or rng.random() < share):
            sys_seg = ((f"sys{rng.randrange(system_prompts)}", system_len),)
        chain, hist = sys_seg, sum(x for _, x in sys_seg)
        prev = None
        for k in range(turns):
            if len(reqs) >= n:
                break
            new, out = prompt.sample(rng), output.sample(rng)
            gap = think * rng.expovariate(1.0) if (k and think > 0) else 0.0
            r = Request(len(reqs), t if k == 0 else 0.0, hist + new, out, prefix=chain,
                        emit_key=f"s{sid}t{k}" if turns > 1 else None, after=prev, think=gap)
            reqs.append(r)
            chain = chain + ((f"s{sid}t{k}", new + out),)
            hist += new + out
            prev = r.rid
        sid += 1
    return reqs


def agent_sessions(tasks: list[dict], rate: float, n_tasks: int, seed: int = 0, *, system_variants: int = 1,
                   wait_scale: float = 1.0, tools=None) -> list[Request]:
    """``n_tasks`` agent sessions replayed from INV-01 trace tasks (``model/agent_traces.py`` JSONL; one dict per task).

    Sessions start as a Poisson process at ``rate`` per second and take the trace's parent tasks in order, cycling;
    a parent's sub-agents are the tasks that name it as ``parent``. Every step is one request. A step's prompt is the
    context before it (``prefix_reused_tokens``: the shared system prompt and tool definitions, then every earlier
    step's new input and output) plus its ``new_input_tokens`` (the tool result appended); its ``output_tokens`` is
    the reply; ``structured`` marks a masked tool call. The prefix chain is (shared system segment, step 0, step 1,
    ...), so prefix caching and the tool-wait KV policies see exactly what a real session would reuse.

    A step ends in a tool wait of ``tool_wait_ms`` x ``wait_scale``: the next step is released that long after this one
    finishes (``after`` / ``think``; the session holds no request meanwhile). A sub-agent forked after parent step k
    starts when step k finishes, with the parent's chain up to and including step k as its prefix, and runs its own
    steps and waits; the parent's step k+1 is released when both its own tool wait is over and every sub-agent's last
    step has finished (``after_all``: a join; the wait and the sub-agents run concurrently, so a long sub-agent run
    stretches the task). ``system_variants`` distinct system prompts (the trace's length each) are chosen uniformly.

    ``tools`` (a ``toolcalls.ToolModel``; brief INV-09) replaces each step's recorded wait by a modelled one: calls per
    step, a duration per call from its category, and the tokens of the call; see that module. ``None`` (the default)
    changes nothing.
    """
    parents = [t for t in tasks if t.get("parent") is None]
    if not parents:
        raise ValueError("agent_sessions needs at least one parent task")
    kids: dict[int, list[dict]] = {}
    for t in tasks:
        if t.get("parent") is not None:
            kids.setdefault(t["parent"], []).append(t)
    rng = random.Random(seed)
    trng = tools.rng(seed) if tools is not None else None
    t0, reqs = 0.0, []

    def run_agent(task, sid, agent_no, chain, hist, spawn_rid):
        """Append one agent's steps; returns (first rid, last rid). ``chain`` / ``hist``: the prefix and its tokens."""
        prev, first, prev_wait = None, None, 0.0
        forks: dict[int, list[dict]] = {}
        for c in kids.get(task["task"], ()):
            forks.setdefault(c["fork_step"], []).append(c)
        join: tuple = ()
        carry = 0                                 # (tools) jump-forward tokens appended to the next step's prefill
        for k, st in enumerate(task["steps"]):
            new, out = st["new_input_tokens"], st["output_tokens"]
            tev = None
            if tools is not None:
                if k > 0:
                    new = tools.shrink_result(new)
                new += carry
                carry = 0
                if k + 1 < len(task["steps"]):
                    tev = tools.draw_step(trng, out)
                    if k in forks:                # a spawning step keeps its call tokens: the sub-agents inherit its context
                        tev["jump"] = 0
                    out -= tev["jump"]
                    carry = tev["jump"]
            r = Request(len(reqs), 0.0, hist + new, out, prefix=chain, emit_key=f"a{sid}.{agent_no}.{k}", after=prev,
                        think=prev_wait * wait_scale if prev is not None else 0.0, task=sid, agent=agent_no, step=k,
                        structured=bool(st["structured"]), spawn_of=spawn_rid if prev is None else None,
                        after_all=join)
            reqs.append(r)
            if first is None:
                first = r.rid
            chain = chain + ((r.emit_key, new + out),)
            hist += new + out
            prev, prev_wait, join = r.rid, st["tool_wait_ms"] / 1000.0, ()
            if tev is not None:
                prev_wait = tev["exec_s"]
                r.n_calls, r.call_tokens, r.lead_tokens = tev["n"], tev["call_tokens"], tev["lead_tokens"]
                r.tool_exec_s, r.wait_hint, r.jumped_tokens = tev["exec_s"] * wait_scale, tev["hint_s"] * wait_scale, tev["jump"]
            if k in forks:                        # sub-agents spawned by this step's tool call
                lasts = []
                for j, c in enumerate(forks[k]):
                    _, last = run_agent(c, sid, agent_no * 100 + j + 1, chain, hist, r.rid)
                    lasts.append(last)
                join = tuple(lasts)
        return first, prev

    for sid in range(n_tasks):
        t0 += rng.expovariate(rate)
        task = parents[sid % len(parents)]
        shared = task["shared_prefix_tokens"]
        sys_seg = ((f"asys{rng.randrange(system_variants)}", shared),) if shared else ()
        first, _ = run_agent(task, sid, 0, sys_seg, shared, None)
        reqs[first].arrival = t0
    return reqs


def _extras(r: Request) -> dict:
    return {"chain": [list(c) for c in r.prefix], "emit": r.emit_key, "after": r.after, "think": r.think}


def dump_workload(reqs: list[Request], path: str | Path) -> None:
    """Rows of [arrival, prompt, output]; a fourth column (prefix chain, emitted key, closed-loop
    predecessor and think time) only when some request has one (the JS port reads the same rows)."""
    Path(path).write_text(json.dumps(workload_rows(reqs)))


def workload_rows(reqs: list[Request]) -> list[list]:
    if not any(r.prefix or r.emit_key or r.after is not None for r in reqs):
        return [[r.arrival, r.prompt_len, r.output_len] for r in reqs]
    return [[r.arrival, r.prompt_len, r.output_len, _extras(r)] for r in reqs]


def load_workload(path: str | Path) -> list[Request]:
    rows = json.loads(Path(path).read_text())
    out = []
    for i, row in enumerate(rows):
        r = Request(i, float(row[0]), int(row[1]), int(row[2]))
        if len(row) > 3:
            x = row[3]
            r.prefix = tuple((k, int(v)) for k, v in x["chain"])
            r.emit_key, r.after, r.think = x["emit"], x["after"], float(x["think"])
        out.append(r)
    return out


# ───────────────────────────────────────────── named workloads (brief 20A2) ──
@dataclass(frozen=True)
class WorkloadPreset:
    """A named workload: length distributions, session shape and the SLOs it is judged by. Every number is a
    parameter with its rationale; the SLOs are this simulator's choices unless a source is named."""

    key: str
    label: str
    prompt: LengthDist            # each turn's new input
    output: LengthDist
    ttft_slo: float               # seconds
    tpot_slo: float               # seconds per output token
    turns: int = 1
    think: float = 0.0            # mean seconds between a reply and the next turn
    system_prompts: int = 0
    system_len: int = 0
    share: float = 1.0
    rationale: str = ""

    def generate(self, rate: float, n: int, seed: int = 0) -> list[Request]:
        """``n`` requests; ``rate`` is the arrival rate of sessions (of requests when ``turns`` is 1)."""
        if self.turns == 1 and not self.system_prompts:
            return poisson_workload(rate, n, self.prompt, self.output, seed=seed)
        return chat_sessions(rate, n, self.prompt, self.output, seed=seed, turns=self.turns, think=self.think,
                             system_prompts=self.system_prompts, system_len=self.system_len, share=self.share)


WORKLOADS = {w.key: w for w in (
    WorkloadPreset(
        "chat", "Chat", LengthDist(161.31, 1.0, hi=1024), LengthDist(337.99, 1.0, hi=1024), ttft_slo=1.0, tpot_slo=0.05,
        turns=3, think=10.0, system_prompts=8, system_len=512,
        rationale="ShareGPT turn lengths (means 161 in, 338 out, as vLLM's evaluation, arXiv:2309.06180 section 6.1); "
                  "three turns 10 s apart behind one of eight 512-token system prompts (our choice). SLOs: 1 s to the "
                  "first token, 50 ms a token (20 tokens/s, faster than reading); DistServe's chatbot SLOs on A100s "
                  "were 0.25-4 s and 0.1-0.2 s (arXiv:2401.09670, Table 1)."),
    WorkloadPreset(
        "coding-agent", "Coding agent", LengthDist(512, 0.8, hi=4096), LengthDist(160, 0.6, hi=1024), ttft_slo=1.5,
        tpot_slo=0.04, turns=8, think=2.0, system_prompts=2, system_len=6144,
        rationale="An agent loop: a 6,144-token prefix (tools, instructions, repository context) shared by every "
                  "session, eight turns of tool output (mean 512) and short actions (mean 160), 2 s of tool time "
                  "between turns: long prompts, short outputs, heavy prefix reuse (our choice of numbers)."),
    WorkloadPreset(
        "offline-batch", "Offline batch", LengthDist(2048, 0.5, hi=8192), LengthDist(256, 0.5, hi=2048), ttft_slo=60.0,
        tpot_slo=0.5,
        rationale="Bulk summarisation or labelling: nobody is waiting, so the SLOs are loose (60 s, 0.5 s a token) "
                  "and throughput and cost per token decide (our choice)."),
    WorkloadPreset(
        "long-rag", "Long-context RAG", LengthDist(7904, 0.50, hi=15360), LengthDist(230, 0.48, hi=1024),
        ttft_slo=5.0, tpot_slo=0.05, system_prompts=4, system_len=1024,
        rationale="Retrieved documents make the prompt long: lengths fitted to arxiv_summarization's median and 90th "
                  "percentile (7,059 / 12,985 in, 208 / 371 out; Sarathi-Serve, arXiv:2403.02310, Table 2; lognormal "
                  "means 7,904 and 230, cv 0.50 and 0.48), behind one "
                  "of four 1,024-token instruction prefixes. SLOs: 5 s, 50 ms (DistServe's summarisation: 15 s, "
                  "0.15 s on A100s)."),
    WorkloadPreset(
        "voice", "Real-time voice", LengthDist(64, 0.5, hi=512), LengthDist(48, 0.5, hi=256), ttft_slo=0.3,
        tpot_slo=0.025, turns=6, think=3.0, system_prompts=4, system_len=1024,
        rationale="A spoken conversation: short utterances and replies, six turns 3 s apart, a 1,024-token persona "
                  "prompt. People minimise the silence between turns (Stivers et al., PNAS 2009, "
                  "doi:10.1073/pnas.0903616106), so the first token gets 300 ms and the stream 25 ms a token to keep "
                  "speech synthesis fed (our choice)."),
)}


# ─────────────────────────────────────────────── agent workloads (brief INV-02) ──
DATA = Path(__file__).parent / "data"


@dataclass(frozen=True)
class AgentPreset:
    """A named agent workload: INV-01 trace tasks (a JSONL file in ``data/``, written by ``model/agent_traces.py`` of
    the Inference Architecture Lab; the generating command and commit are in ``data/agent_traces.meta.json``), the SLOs
    each model call is judged by, and the tool-structure flag. ``generate(rate, n)`` takes ``rate`` sessions per second
    and ``n`` sessions (not requests: a session is tens of steps)."""

    key: str
    label: str
    trace_file: str
    ttft_slo: float
    tpot_slo: float
    system_variants: int = 1
    rationale: str = ""
    # Which fraction of steps is structured is the trace's own (``structured`` per step); these two are the sweep's knobs.
    structured_all: bool = False       # force every step to be a structured (masked) call
    wait_scale: float = 1.0            # scale every tool wait
    tools: object = None               # brief INV-09: a toolcalls.ToolModel replacing the recorded waits (None: as recorded)

    def tasks(self) -> list[dict]:
        return [json.loads(line) for line in (DATA / self.trace_file).read_text().splitlines() if line.strip()]

    def generate(self, rate: float, n: int, seed: int = 0, *, tasks: list[dict] | None = None) -> list[Request]:
        reqs = agent_sessions(tasks if tasks is not None else self.tasks(), rate, n, seed,
                              system_variants=self.system_variants, wait_scale=self.wait_scale, tools=self.tools)
        if self.structured_all:
            for r in reqs:
                r.structured = True
        return reqs


AGENT_WORKLOADS = {w.key: w for w in (
    AgentPreset(
        "agent", "Agent (INV-01 realistic trace preset)", "agent_trace_realistic.jsonl", ttft_slo=2.0, tpot_slo=0.03,
        rationale="INV-01's `realistic` generator: about 50 tool-calling steps per session (Manus, 'Context Engineering "
                  "for AI Agents', manus.im/blog, 2025), a 6,000-token system prompt and tool definitions shared by "
                  "every session, tool results of a few hundred to thousands of tokens appended each step, lognormal "
                  "tool waits (median 1.5 s), 5% of steps spawning three sub-agents that share the parent's prefix; "
                  "everything but the step count is an assumption (model/agent_traces.py). SLOs are assumptions: 2 s "
                  "to the first token of each call (its context is mostly cached) and 30 ms a token (33 tokens/s), "
                  "chosen so a call does not dominate a 1.5 s tool wait; DistServe's chatbot SLOs (arXiv:2401.09670, "
                  "Table 1) are the nearest published figures, for people."),
    AgentPreset(
        "agent-measured", "Agent (measured trace statistics, interactive class)", "agent_trace_measured.jsonl",
        ttft_slo=2.0, tpot_slo=0.03,
        rationale="The same generator driven by the `interactive` class of results/investigation/inv03_trace_stats.json "
                  "(INV-03): lognormal fits to one author's own agent sessions on one provider, so the lengths, the "
                  "tool waits and the cached share (98.5% of later-step input read from cache) are one person's "
                  "workload, not a population. Same SLOs as `agent` (assumptions)."),
    AgentPreset(
        "agent-public", "Agent (public trajectories, INV-11 fit)", "agent_trace_public.jsonl", ttft_slo=2.0, tpot_slo=0.03,
        rationale="The same generator driven by `fit_params.agent_public` of results/investigation/inv11_public_traces.json "
                  "(INV-11): lognormal fits to 4,497 sampled trajectories from three published agent datasets (two SWE-agent "
                  "sets and one OpenHands set; tokens counted with one open tokenizer), so the shape is "
                  "independent of one author's sessions but the scale is that of benchmark tasks (a 1,119-token shared prefix "
                  "and 40 steps a session, against 27,525 tokens and 11 steps for `agent-measured`). The data has no timestamps, "
                  "so the tool waits are BORROWED: a lognormal with the median (1,116 ms) and log-sigma (1.78) of INV-09's fitted "
                  "`interactive` duration mixture (one author's tool durations, an assumption here), and `max_context` is 131,072 "
                  "(Llama-3.1 context, as for `agent-measured`; the fit has none). No sub-agents (the datasets have none). "
                  "Same SLOs as `agent` (assumptions)."),
    AgentPreset(
        "agent-timed-public-interactive", "Agent (TraceLab, Claude Code, interactive)", "agent_trace_timed_interactive.jsonl",
        ttft_slo=2.0, tpot_slo=0.03,
        rationale="Brief INV-24. The same generator driven by the `agent-timed-public-interactive` block of "
                  "results/investigation/inv23_timed_public_traces.json (INV-23: TraceLab, 52 users, Claude Code sessions with 3 or more typed "
                  "messages, 1,273 sessions, 232,699 model calls). Tool waits are the dataset's own timings: each wait is drawn from the "
                  "observed quantiles (median 155 ms, p90 12.9 s, p99 233 s, mean 12.3 s), because a lognormal cannot hold that shape; "
                  "the mean new input per later step is the observed 12,097 tokens (the fit's sigma is above 2). `max_context` 131,072 "
                  "(a stated choice, as for the other presets; TraceLab contexts reach 200,000). Same SLOs as `agent` (assumptions)."),
    AgentPreset(
        "agent-timed-public-unattended", "Agent (TraceLab, Claude Code, unattended, 50+ steps)", "agent_trace_timed_unattended.jsonl",
        ttft_slo=2.0, tpot_slo=0.03,
        rationale="Brief INV-24. As `agent-timed-public-interactive`, from the `agent-timed-public-unattended` block (232 sessions with fewer than "
                  "3 typed messages and 50 or more steps, 25,400 model calls): observed tool-wait quantiles (median 56 ms, p90 4.2 s, "
                  "p99 166 s, mean 7.5 s), mean long output the observed 1,245 tokens. The unattended rule (under 3 typed messages) cannot tell "
                  "sub-agent files, headless runs and short tasks apart. `max_context` 131,072. Same SLOs as `agent` (assumptions)."),
    AgentPreset(
        "agent-measured-subagent", "Agent (measured trace statistics, sub-agent class)", "agent_trace_measured_subagent.jsonl",
        ttft_slo=2.0, tpot_slo=0.03,
        rationale="Brief INV-24. The same generator driven by the `subagent` class of results/investigation/inv03_trace_stats.json (INV-03: "
                  "one author's sub-agent sessions, 783 sessions, 91,274 model calls) with its tool waits drawn from the observed quantiles "
                  "(median 0.87 s, p90 170 s, mean 36 s; an 84% tool share of task time in the author's traces). One author, one provider: "
                  "the heavy-tail bracket for the unattended class. `max_context` 131,072 ends a session after about 24 steps (the class "
                  "averages 116). Same SLOs as `agent` (assumptions)."),
)}
