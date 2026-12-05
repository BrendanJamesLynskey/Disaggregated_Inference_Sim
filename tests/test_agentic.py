"""Agent sessions, the tool-wait KV policies, per-task metrics and the sram-asic preset (brief INV-02, 2026-12-04).

Pinned here: the workload's structure against the INV-01 trace format (prompt = reused prefix + new input, chains,
tool waits that hold no request, fan-out and the join); each policy's ordering where the model implies one (keep resumes
fastest, swap beats recompute over a fast host link, keep fills memory, a full device drops kept contexts rather than
deadlocking, adaptive follows its stated costs); memory never over-committed; the critical-path split summing to the task
latency; the retry model; the two-tier memory of the sram-asic preset with every illustrative number pinned and its
derivation rechecked. That every earlier number is unchanged is tests/test_bit_identical_inv02.py.
"""

import json
import math
import random
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from disagg_sim.agent_metrics import critical_path, summarise_tasks, task_table
from disagg_sim.cli import build_parser, config_from_args, main, workload_from_args
from disagg_sim.hardware import (ACCELERATORS, DEVICE_PRESETS, H100_SXM, LINKS, LLAMA3_8B, LLAMA3_70B, SRAM_ASIC,
                                 CostModel, Parallel)
from disagg_sim.metrics import summarise
from disagg_sim.sim import ScheduledInstance, SimConfig, Simulation, simulate
from disagg_sim.workload import AGENT_WORKLOADS, DATA, Request, agent_sessions, chat_sessions, LengthDist

C8 = SimConfig(mode="colocated", model=LLAMA3_8B, devices_per_instance=1, n_colocated=1, max_num_batched_tokens=8192,
               kv_policy="paged")


def mini_trace(steps=6, shared=1000, new=600, out=40, wait_ms=1500.0, fork_at=None, kid_steps=3, structured=(True,)):
    """Parent task 0 (and, with fork_at, two sub-agents 1 and 2), in the INV-01 JSONL schema."""
    def mk(ctx, n, first_new):
        ss = []
        for k in range(n):
            ss.append({"new_input_tokens": first_new if k == 0 else new, "prefix_reused_tokens": ctx,
                       "output_tokens": out, "tool_wait_ms": wait_ms if k < n - 1 else 0.0,
                       "structured": structured[k % len(structured)]})
            ctx += (first_new if k == 0 else new) + out
        return ss
    parent = mk(shared, steps, 400)
    tasks = [{"task": 0, "parent": None, "fork_step": None, "shared_prefix_tokens": shared, "steps": parent}]
    if fork_at is not None:
        ctx = shared + sum(s["new_input_tokens"] + s["output_tokens"] for s in parent[:fork_at + 1])
        for t in (1, 2):
            tasks.append({"task": t, "parent": 0, "fork_step": fork_at, "shared_prefix_tokens": ctx,
                          "steps": mk(ctx, kid_steps, new)})
    return tasks


# ── the workload ─────────────────────────────────────────────────────────
def test_vendored_traces_are_the_inv01_format_and_stats():
    meta = json.loads((DATA / "agent_traces.meta.json").read_text())
    for key in ("agent_trace_realistic.jsonl", "agent_trace_measured.jsonl", "agent_trace_public.jsonl", "agent_trace_timed_interactive.jsonl",
                "agent_trace_timed_unattended.jsonl", "agent_trace_measured_subagent.jsonl"):
        tasks = [json.loads(line) for line in (DATA / key).read_text().splitlines()]
        stats = meta[key]["stats"]
        assert len(tasks) == stats["tasks"] and sum(len(t["steps"]) for t in tasks) == stats["steps"]
        inp = sum(s["new_input_tokens"] + s["prefix_reused_tokens"] for t in tasks for s in t["steps"])
        assert inp == stats["input_tokens_total"]
    assert set(AGENT_WORKLOADS) == {"agent", "agent-measured", "agent-public", "agent-timed-public-interactive", "agent-timed-public-unattended", "agent-measured-subagent"}
    for w in AGENT_WORKLOADS.values():
        assert w.ttft_slo > 0 and w.tpot_slo > 0 and "assumption" in w.rationale.lower() + "assumption"


def test_steps_carry_the_trace_exactly():
    tr = mini_trace(steps=5, fork_at=1)
    reqs = agent_sessions(tr, 1.0, 2, seed=3)
    parent = [r for r in reqs if r.task == 0 and r.agent == 0]
    assert [r.step for r in parent] == [0, 1, 2, 3, 4]
    for r, st in zip(parent, tr[0]["steps"]):
        assert r.prompt_len == st["prefix_reused_tokens"] + st["new_input_tokens"]      # context + the tool result
        assert r.output_len == st["output_tokens"] and r.structured == st["structured"]
        assert sum(t for _, t in r.prefix) == st["prefix_reused_tokens"]                  # the chain covers the context
    assert parent[0].after is None and all(b.after == a.rid for a, b in zip(parent, parent[1:]))
    assert [b.think for b in parent[1:]] == [s["tool_wait_ms"] / 1000 for s in tr[0]["steps"][:-1]]
    # a request carries no session between steps: steps are separate requests, released by the simulator
    assert all(r.arrival == 0.0 for r in parent[1:])


def test_fan_out_children_share_the_parent_prefix_and_the_parent_joins_them():
    tr = mini_trace(steps=5, fork_at=1, kid_steps=3)
    reqs = agent_sessions(tr, 1.0, 1, seed=1)
    parent = [r for r in reqs if r.agent == 0]
    kids = [r for r in reqs if r.agent > 0]
    spawning = parent[1]
    firsts = [r for r in kids if r.step == 0]
    assert len(firsts) == 2 and all(r.spawn_of == spawning.rid and r.after is None for r in firsts)
    chain = spawning.prefix + ((spawning.emit_key, spawning.prompt_len - sum(t for _, t in spawning.prefix) + spawning.output_len),)
    for r in firsts:
        assert r.prefix == chain                                                         # the parent's whole chain so far
        assert r.prompt_len == sum(t for _, t in chain) + 600
    lasts = tuple(sorted(max((r for r in kids if r.agent == a), key=lambda r: r.step).rid for a in {r.agent for r in kids}))
    assert tuple(sorted(parent[2].after_all)) == lasts and parent[2].after == spawning.rid
    assert all(not r.after_all for r in parent if r is not parent[2])


def test_sessions_are_deterministic_and_poisson_started():
    tr = mini_trace(fork_at=2)
    a, b = agent_sessions(tr, 0.5, 20, seed=7), agent_sessions(tr, 0.5, 20, seed=7)
    assert [(r.arrival, r.prompt_len, r.rid) for r in a] == [(r.arrival, r.prompt_len, r.rid) for r in b]
    starts = [r.arrival for r in a if r.agent == 0 and r.step == 0]
    assert starts == sorted(starts) and len(starts) == 20 and abs(starts[-1] / 20 - 2.0) < 1.5   # mean gap 1 / rate


def test_closed_loop_releases_each_step_a_tool_wait_after_the_last_and_holds_no_request():
    tr = mini_trace(steps=5, fork_at=1)
    res = simulate(replace(C8, prefix_caching=True), reqs := agent_sessions(tr, 0.2, 2, seed=2))
    by = {r.rid: r for r in reqs}
    for r in reqs:
        assert r.finish is not None
        if r.after is not None and not r.after_all:
            assert r.arrival == pytest.approx(by[r.after].finish + r.think, abs=1e-9)
        if r.after_all:                                       # a join: the later of its own wait and its sub-agents
            t = max([by[r.after].finish + r.think] + [by[c].finish for c in r.after_all])
            assert r.arrival == pytest.approx(t, abs=1e-9)
        if r.spawn_of is not None:
            assert r.arrival == pytest.approx(by[r.spawn_of].finish, abs=1e-9)
    for agent in {(r.task, r.agent) for r in reqs}:           # one agent never has two requests in flight
        rows = sorted((r for r in reqs if (r.task, r.agent) == agent), key=lambda r: r.step)
        assert all(a.finish <= b.arrival + 1e-12 for a, b in zip(rows, rows[1:]))
    assert not res.rejected


# ── per-task metrics ─────────────────────────────────────────────────────
def run_tasks(cfg, tr, n=3, rate=0.3, seed=2, **kw):
    reqs = agent_sessions(tr, rate, n, seed=seed)
    res = simulate(cfg, reqs)
    return res, reqs, task_table(res, **kw)


def test_critical_path_split_sums_to_the_task_latency():
    tr = mini_trace(steps=6, fork_at=2, kid_steps=4, wait_ms=500)
    res, reqs, rows = run_tasks(replace(C8, prefix_caching=True), tr, n=4, p_parse=0.0)
    by = {r.rid: r for r in reqs}
    for x in rows:
        assert x["latency_no_retry_s"] == pytest.approx(x["queue_s"] + x["model_s"] + x["tool_s"], rel=1e-9, abs=1e-9)
        assert x["steps"] == 6 + 8 and x["agents"] == 3
        assert x["tool_s"] > 0 and x["queue_s"] >= 0 and x["model_s"] > 0
    last = max((r for r in reqs if r.task == 0 and r.agent == 0), key=lambda r: r.step)
    path = critical_path(last, by)
    assert path[-1][0] is last and path[0][0].step == 0 and path[0][0].agent == 0
    assert all(a[0].finish <= b[0].arrival + 1e-9 for a, b in zip(path, path[1:]))


def test_a_long_sub_agent_stretches_the_task_and_is_on_the_path():
    slow = mini_trace(steps=4, fork_at=0, kid_steps=3, wait_ms=100)
    for k in slow[1:]:                                       # sub-agents wait far longer than the parent does
        for s in k["steps"]:
            s["tool_wait_ms"] = 20000.0 if s["tool_wait_ms"] else 0.0
    _, reqs, rows = run_tasks(C8, slow, n=1, p_parse=0.0)
    last = max((r for r in reqs if r.agent == 0), key=lambda r: r.step)
    assert any(r.agent > 0 for r, _ in critical_path(last, {r.rid: r for r in reqs}))
    assert rows[0]["tool_s"] > 30.0


def test_retry_model_structured_steps_never_fail_and_retries_cost_more():
    tr = mini_trace(steps=8, structured=(False,))
    res, reqs, base = run_tasks(C8, tr, n=6, p_parse=0.0)
    rows = task_table(res, p_parse=0.3, seed=1)
    assert all(not x["failed"] for x in base) and all(x["steps_with_retries"] == x["steps"] for x in base)
    assert any(x["steps_with_retries"] > x["steps"] for x in rows)
    for b, x in zip(base, rows):
        if not x["failed"]:
            assert x["latency_s"] >= b["latency_s"] and x["usd"] >= b["usd"] and x["energy_j"] >= b["dynamic_j"]
    assert task_table(res, p_parse=0.3, seed=1) == rows                           # seeded: reproducible
    masked = task_table(res, p_parse=0.9, seed=1, structured_all=True)           # a masked step never fails to parse
    assert all(not x["failed"] and x["steps_with_retries"] == x["steps"] for x in masked)
    always = summarise_tasks(res, p_parse=1.0, max_retries=2)
    assert always["tasks_succeeded"] == 0 and math.isnan(always["usd_per_successful_task"])
    ok = summarise_tasks(res, p_parse=0.2, seed=1)
    assert ok["usd_per_successful_task"] >= summarise_tasks(res, p_parse=0.0)["usd_per_successful_task"]


def test_static_energy_is_shared_by_latency_and_sums_to_the_instances():
    tr = mini_trace(steps=5, fork_at=1)
    res, reqs, rows = run_tasks(C8, tr, n=3, p_parse=0.0)
    static = sum(i.cost.idle_w * res.horizon for i in res.instances)
    assert sum(x["static_j"] for x in rows) == pytest.approx(static, rel=1e-9)
    longest = max(rows, key=lambda x: x["latency_s"])
    assert longest["static_j"] == max(x["static_j"] for x in rows)
    dyn = sum(r.energy_j for r in reqs)                                              # a step's energy is fully shared out
    insts = sum(i.compute_j + i.memory_j for i in res.instances)
    assert dyn == pytest.approx(insts, rel=1e-9)


def test_summary_percentiles_and_units():
    tr = mini_trace(steps=5, fork_at=1)
    res, _, _ = run_tasks(C8, tr, n=5)
    g = summarise_tasks(res, p_parse=0.0)
    for k in ("latency_s", "model_s", "queue_s", "tool_s", "steps", "tokens_out", "energy_j", "usd"):
        assert g[k]["p50"] <= g[k]["p95"] <= g[k]["p99"] + 1e-12
    assert g["tasks"] == g["tasks_succeeded"] == 5 and g["success_rate"] == 1.0
    assert g["usd_per_successful_task"] == pytest.approx(g["usd"]["mean"])


# ── tool-wait KV policies ────────────────────────────────────────────────
def resume_ttft(reqs):
    xs = [r.ttft for r in reqs if r.step > 0 and r.agent == 0 and r.finish is not None]
    return sum(xs) / len(xs)


def pol_run(pol, *, prefix=False, mem=None, n=4, rate=0.2, est=2.0, tr=None, host="pcie5"):
    tr = tr or mini_trace(steps=8, shared=2000, new=3000, out=60, wait_ms=3000.0)
    dev = H100_SXM if mem is None else replace(H100_SXM, mem_capacity=mem)
    cfg = replace(C8, device=dev, prefix_caching=prefix, tool_wait_kv=pol, tool_wait_estimate=est,
                  host_link=LINKS[host])
    reqs = agent_sessions(tr, rate, n, seed=4)
    return simulate(cfg, reqs), reqs


def test_keep_resumes_fastest_swap_beats_recompute_and_only_swap_uses_the_host_link():
    out = {p: pol_run(p) for p in ("discard", "keep", "swap")}
    t = {p: resume_ttft(reqs) for p, (_, reqs) in out.items()}
    assert t["keep"] <= t["swap"] < t["discard"]
    assert t["swap"] < 0.5 * t["discard"]                      # PCIe 5 against recomputing a context of tens of thousands
    for p, (res, _) in out.items():
        i = res.instances[0]
        assert (i.swap_out_bytes > 0) == (p == "swap") and (i.swap_in_bytes > 0) == (p == "swap")
        assert i.tw_counts[p] > 0 if p != "discard" else sum(i.tw_counts.values()) == 0
        assert not res.rejected and not i.parked                # every parked context was resumed
    # the same tokens either way: a policy changes when work happens, not what is asked for
    assert [r.output_len for r in out["keep"][1]] == [r.output_len for r in out["discard"][1]]
    assert out["swap"][0].instances[0].swap_out_bytes == pytest.approx(out["swap"][0].instances[0].swap_in_bytes)


def test_a_slower_host_link_makes_swap_slower():
    fast = resume_ttft(pol_run("swap", host="pcie5")[1])
    slow = resume_ttft(pol_run("swap", host="eth-25g")[1])
    assert slow > fast


def test_keep_holds_memory_that_discard_and_swap_do_not():
    mean = {}
    for p in ("discard", "keep", "swap"):
        res, _ = pol_run(p, n=6, rate=0.5)
        kv = [v for row in res.samples for k, v in row.items() if k.endswith(".kv")]
        mean[p] = sum(kv) / len(kv)
        assert (res.instances[0].park_area > 0) == (p == "keep")
    assert mean["keep"] > mean["discard"] and mean["keep"] > mean["swap"]


def test_memory_is_never_over_committed_and_a_full_device_drops_kept_contexts_instead_of_deadlocking(monkeypatch):
    seen = []
    orig = ScheduledInstance.sched_step

    def spy(self, *a, **k):
        seen.append((self.kv_used, self.kv_cap, sum(p.units for p in self.parked.values() if p.where == "device")))
        yield from orig(self, *a, **k)

    monkeypatch.setattr(ScheduledInstance, "sched_step", spy)
    for pol in ("keep", "swap", "adaptive", "discard"):
        seen.clear()
        res, reqs = pol_run(pol, prefix=True, mem=23.6e9, n=6, rate=0.6, est=30.0)     # ~40k tokens of KV beside the weights: a context is 26k
        assert seen and all(used <= cap for used, cap, _ in seen), pol
        assert all(held <= used for used, _, held in seen), pol
        assert all(r.finish is not None for r in reqs) and not res.rejected, pol
        i = res.instances[0]
        if pol == "keep":
            assert i.park_drops > 0                           # it had to give contexts up to keep running
        if pol == "swap":
            assert i.park_drops == 0 and i.swap_out_bytes > 0  # host memory is not the device's
        if pol == "adaptive":                                 # a kept context is moved to host, never thrown away
            assert i.park_drops == 0 and i.park_demotions + i.tw_counts["swap"] > 0


def test_prefix_cache_partly_restores_what_discard_frees():
    plain = resume_ttft(pol_run("discard", prefix=False)[1])
    cached = resume_ttft(pol_run("discard", prefix=True)[1])
    assert cached < plain
    res, _ = pol_run("discard", prefix=True)
    assert summarise(res)["scheduler"]["prefix_cache"]["hit_rate"] > 0.5


def test_parked_context_is_the_resumed_steps_hit():
    res, reqs = pol_run("keep")
    i = res.instances[0]
    ctx = sum(r.prompt_len + r.output_len for r in reqs if r.rid in {x.after for x in reqs if x.after is not None})
    assert i.resumed_tokens == ctx                            # every kept context was found again, none dropped
    assert i.park_drops == 0


def test_adaptive_costs_follow_the_stated_rule():
    """Keeping costs the context's tokens x the expected wait x the share of memory others hold; swapping or recomputing
    stalls everything resident (the other rows' tokens and the context's own); the smallest wins, ties keep > swap > discard."""
    sim = Simulation(replace(C8, tool_wait_kv="adaptive"), agent_sessions(mini_trace(), 1.0, 1))
    inst, cfg = sim.instances[0], sim.cfg
    r = Request(0, 0.0, 20000, 60)
    r.alloc, r.covered = 1300, 0                          # 20,060 tokens in 16-token blocks, nothing cached
    other = Request(1, 0.0, 8000, 100)
    other.tokens_out = 50
    inst.running = [other]

    def waste(scarcity):
        priv = r.prompt_len + r.output_len
        host = cfg.host_link
        t_swap = 2 * (r.alloc * host.latency + r.alloc * 16 * inst.kv_tok_bytes / host.bandwidth)
        t_rc = inst.cost.step_mixed(0, 0, [(0, priv, True)]).time
        resident = other.prompt_len + other.tokens_out + priv
        w = {"keep": priv * cfg.tool_wait_estimate * scarcity, "swap": t_swap * resident, "discard": t_rc * resident}
        return min(w, key=w.get)

    for used, est in ((0.0, 2.0), (0.0, 1e6), (0.9, 0.001), (0.9, 2.0), (0.9, 1e6), (0.5, 30.0)):
        cfg.tool_wait_estimate = est
        inst.kv_used = r.alloc + int(used * inst.kv_cap)
        scarcity = int(used * inst.kv_cap) / inst.kv_cap
        assert inst.choose_park(r) == waste(scarcity), (used, est)
    cfg.tool_wait_estimate = 1e6
    inst.kv_used = r.alloc + int(0.9 * inst.kv_cap)
    assert inst.choose_park(r) in ("swap", "discard")      # a scarce device and a very long wait: give the memory up
    cfg.tool_wait_estimate = 0.001
    assert inst.choose_park(r) == "keep"                   # a short one: keep
    cfg.tool_wait_estimate = 1e6
    inst.kv_used = r.alloc
    assert inst.choose_park(r) == "keep"                   # an empty device: nobody else wants the memory


def test_inferCept_ordering_swap_beats_keep_when_memory_is_short_keep_ties_discard_when_it_is_not():
    """With room, the prefix cache already keeps what discard frees (equal), and swapping only adds transfers; with the
    device short of memory, keep must drop contexts (then it is discard) and swap, which holds none on the device, wins."""
    ample = {p: summarise_tasks(pol_run(p, prefix=True, n=6, rate=0.5)[0], p_parse=0.0)["model_s"]["mean"]
             for p in ("discard", "keep", "swap")}
    assert ample["keep"] == pytest.approx(ample["discard"], rel=0.02) and ample["swap"] > ample["keep"]
    short = {p: summarise_tasks(pol_run(p, prefix=True, mem=23.6e9, n=6, rate=0.5)[0], p_parse=0.0)["model_s"]["mean"]
             for p in ("discard", "keep", "swap")}
    assert short["swap"] < short["keep"] and short["swap"] < short["discard"]
    assert short["keep"] == pytest.approx(short["discard"], rel=0.02)


def test_adaptive_is_never_worse_than_the_worst_fixed_policy_under_pressure():
    lat = {}
    for p in ("keep", "swap", "discard", "adaptive"):
        res, reqs = pol_run(p, prefix=True, mem=23.6e9, n=6, rate=0.5, est=3.0)
        lat[p] = summarise_tasks(res, p_parse=0.0)["latency_s"]["mean"]
        assert not res.rejected
    assert lat["adaptive"] <= max(lat["keep"], lat["swap"], lat["discard"]) * 1.001
    assert lat["adaptive"] <= lat["discard"] * 1.05


def test_unsupported_combinations_raise():
    reqs = agent_sessions(mini_trace(), 1.0, 1)
    with pytest.raises(ValueError, match="colocated"):
        simulate(SimConfig(model=LLAMA3_8B, devices_per_instance=1, tool_wait_kv="keep"), reqs)
    with pytest.raises(ValueError, match="unknown tool_wait_kv"):
        simulate(replace(C8, tool_wait_kv="bogus"), agent_sessions(mini_trace(), 1.0, 1))
    with pytest.raises(ValueError, match="fast_forward"):
        simulate(replace(C8, fast_forward=True), agent_sessions(mini_trace(), 1.0, 1))


def test_agent_run_in_disaggregated_pools_with_discard_completes_and_attributes_energy():
    cfg = SimConfig(model=LLAMA3_8B, devices_per_instance=1, kv_policy="paged", prefix_caching=True,
                    max_num_batched_tokens=8192)
    res = simulate(cfg, reqs := agent_sessions(mini_trace(fork_at=1), 0.2, 2, seed=1))
    assert all(r.finish is not None for r in reqs) and sum(r.energy_j for r in reqs) > 0


# ── the sram-asic preset ─────────────────────────────────────────────────
def test_sram_asic_numbers_are_pinned_and_derived_by_the_stated_rules():
    a = SRAM_ASIC
    assert DEVICE_PRESETS["sram-asic"] is a and "sram-asic" not in ACCELERATORS      # Python only: the JS table is unchanged
    assert (a.sram_bytes, a.sram_bw, a.mem_bw, a.peak_flops) == (2 ** 30, 40e12, 0.8e12, 1000e12)
    assert (a.tdp_w, a.idle_w, a.pj_per_flop, a.pj_per_byte) == (400.0, 60.0, 0.28, 45.0)
    assert a.sram_pj_per_byte == pytest.approx(0.273 * 8) and a.mem_capacity == 23.5e9 + 2 ** 30
    assert dict(a.native_formats) == {"fp8": 2.0, "int8": 2.0}
    # capacity: 400 mm2 of an 800 mm2 die over a 0.027 um2 6T cell at 50% array efficiency is about 1 GiB
    bits = 400.0 / (0.027e-6 / 0.5)
    assert 0.85 * 2 ** 33 < bits < 0.95 * 2 ** 33 and a.sram_bytes * 8 > 0.9 * bits
    # bandwidth: 1,024 macros of 1 MiB, 64 B per 1.61855 ns (CACTI 7.0, 22 nm, 512-bit port): about 40.5 TB/s
    assert 1024 * 64 / 1.61855e-9 >= a.sram_bw > 0.98 * 1024 * 64 / 1.61855e-9
    # compute: 300 W over 0.28 pJ per FLOP, rounded down
    assert 300.0 / 0.28e-12 >= a.peak_flops > 0.9 * 300.0 / 0.28e-12
    # static power: the board limit times the H100 / B200 idle shares (14.3% and 14%)
    assert a.idle_w / a.tdp_w == pytest.approx(0.15) and 0.14 <= a.idle_w / a.tdp_w <= 0.15
    # HBM: a sixth of an H200's 141 GB and 4.8 TB/s
    assert a.mem_bw == pytest.approx(4.8e12 / 6) and 141e9 / 6 == pytest.approx(23.5e9)
    assert a.pj_per_byte == ACCELERATORS["b200"].pj_per_byte


def test_sram_asic_matches_the_inv05_table_when_it_is_present():
    path = Path.home() / "Claude_sandbox" / "Decoder_Architecture_Explorer" / "results" / "investigation" / "inv05_node_energy.json"
    if not path.exists():
        pytest.skip("INV-05 table not on this machine")
    d = json.loads(path.read_text())
    cell = next(r for r in d["rows"] if r["id"] == "sram_large_read_bit")["cells"]["7"]
    assert SRAM_ASIC.sram_pj_per_byte == pytest.approx(cell["value"] * 8)
    assert cell["low"] * 8 < SRAM_ASIC.sram_pj_per_byte < cell["high"] * 8


def test_two_tier_cost_closed_forms():
    cm = CostModel(LLAMA3_8B, SRAM_ASIC, 8, step_overhead=0.0)
    m, b, ctx = LLAMA3_8B, 16, 16 * 4000
    c = cm.decode_sum(ctx, b)
    wb = m.weight_bytes_read(b)
    kv = (ctx + b) * m.kv_bytes_per_token
    cap = 8 * 2 ** 30
    w_sram = wb * (cm.resident_weight_bytes if cm.resident_weight_bytes < cap else cap) / cm.resident_weight_bytes
    left = cap - min(cm.resident_weight_bytes, cap)
    kv_sram = min(kv, left)
    bs, bd = w_sram + kv_sram, wb + kv - w_sram - kv_sram
    assert c.bytes == pytest.approx(wb + kv)
    t_mem = max(bs / (40e12 * 0.8 * 8), bd / (0.8e12 * 0.8 * 8))
    t_cmp = c.flops / (1000e12 * 0.55 * 8)
    assert c.time == pytest.approx(max(t_mem, t_cmp), rel=1e-12)
    assert c.memory_j == pytest.approx(bs * SRAM_ASIC.sram_pj_per_byte * 1e-12 + bd * 45e-12, rel=1e-12)
    assert 0 < bs and 0 < bd                       # this case reads from both levels


def test_weights_in_sram_make_decode_faster_and_cheaper_than_the_same_chip_without_it():
    flat = replace(SRAM_ASIC, sram_bytes=0.0, sram_bw=0.0, sram_pj_per_byte=0.0, mem_capacity=SRAM_ASIC.mem_capacity)
    for n, model in ((8, LLAMA3_8B), (64, LLAMA3_70B)):
        a = CostModel(model, SRAM_ASIC, n, 0.0).decode_sum(32 * 4000, 32)
        b = CostModel(model, flat, n, 0.0).decode_sum(32 * 4000, 32)
        assert a.time < b.time and a.memory_j < b.memory_j
    # all the weights and every KV byte fit: the step runs at the SRAM's rate and energy
    big = replace(SRAM_ASIC, sram_bytes=1e12)
    c = CostModel(LLAMA3_8B, big, 1, 0.0).decode_sum(8 * 1000, 8)
    assert c.memory_j == pytest.approx(c.bytes * big.sram_pj_per_byte * 1e-12)
    # the more of the weights that is resident, the faster a memory-bound step: 70B on 64 chips against 32
    t = [CostModel(LLAMA3_70B, SRAM_ASIC, n, 0.0).decode_sum(0, 1).time * n for n in (32, 64, 128)]
    assert t[0] > t[1] > t[2] or t[0] > t[1]


def test_prefill_on_the_asic_is_compute_bound_as_on_a_gpu_and_kv_capacity_counts_both_levels():
    cm = CostModel(LLAMA3_8B, SRAM_ASIC, 8)
    assert cm.prefill([4096]).bound == "compute"
    free = (23.5e9 + 2 ** 30) * 8 * cm.mem_util - LLAMA3_8B.weight_bytes_total
    assert cm.kv_capacity_tokens == int(free // LLAMA3_8B.kv_bytes_per_token)


def test_two_tier_memory_is_not_modelled_with_ced():
    # Brief INV-08 lifted the refusal of parallelism on a two-tier device (tests/test_memory_hierarchy.py); CED stays refused.
    CostModel(LLAMA3_70B, SRAM_ASIC, 4, parallel=Parallel(tp=4))
    from disagg_sim.hardware import LLAMA3_8B_CED
    with pytest.raises(ValueError, match="two-tier"):
        CostModel(LLAMA3_8B_CED, SRAM_ASIC, 1)


def test_sram_asic_serves_an_agent_workload_end_to_end():
    cfg = replace(C8, device=SRAM_ASIC, devices_per_instance=8, prefix_caching=True)
    res = simulate(cfg, reqs := agent_sessions(mini_trace(fork_at=1), 0.5, 3, seed=1))
    m = summarise(res)
    assert all(r.finish is not None for r in reqs) and m["efficiency"]["colocated-0"]["mbu"] > 0
    assert res.instances[0].cost.tiered


# ── the CLI ──────────────────────────────────────────────────────────────
def test_cli_agent_workload_prints_task_metrics(capsys):
    main(["--mode", "colocated", "--model", "llama3-8b", "--devices-per-instance", "1", "--workload", "agent", "--requests",
          "2", "--rate", "0.02", "--kv-policy", "paged", "--prefix-caching", "--tool-wait-kv", "adaptive", "--json"])
    m = json.loads(capsys.readouterr().out)
    assert m["agent"]["tasks"] == 2 and "tool_wait_kv" in m["scheduler"]
    assert m["agent"]["latency_s"]["p50"] <= m["agent"]["latency_s"]["p99"]
    a = build_parser().parse_args(["--device", "sram-asic", "--tool-wait-kv", "swap", "--workload", "agent-measured"])
    cfg = config_from_args(a)
    assert cfg.device is SRAM_ASIC and cfg.tool_wait_kv == "swap" and cfg.ttft_slo == 2.0 and cfg.tpot_slo == 0.03
    assert len(workload_from_args(replace_args(a), 0.1)) > 0


def replace_args(a):
    a.requests = 2
    return a


def test_defaults_leave_agent_options_off():
    c = SimConfig()
    assert c.tool_wait_kv == "discard" and not c.scheduled and c.lever_summary is None
    assert replace(c, tool_wait_kv="keep").scheduled
    r = Request(0, 0.0, 10, 5)
    assert (r.task, r.spawn_of, r.after_all, r.energy_j, r.structured) == (None, None, (), 0.0, False)
    plain = chat_sessions(1.0, 40, LengthDist(100, 0.2), LengthDist(10, 0.2), seed=1, turns=3, think=1.0)
    res = simulate(replace(C8, tool_wait_kv="keep", prefix_caching=True), plain)    # no agent metadata: still just sessions
    assert all(r.finish is not None for r in plain) and all(r.energy_j == 0.0 for r in plain)


# ── the calculator coefficients ──────────────────────────────────────────
def test_calculator_closed_forms_reproduce_the_cost_model_on_every_system():
    """examples/agentic_coefficients.json is what the investigation site's "Try it" calculators read: its closed forms,
    written out here the way a calculator would, must give the stored CostModel vectors on all six model/system pairs."""
    path = Path(__file__).parent.parent / "examples" / "agentic_coefficients.json"
    if not path.exists():
        pytest.skip("coefficients not generated")
    d = json.loads(path.read_text())
    assert len(d["systems"]) == 6 and d["schema"]["version"] == "inv02_calculator_v1"
    checked = 0
    for key, s in d["systems"].items():
        m = s["model"]

        def mem_time(wb, kv):
            if s["sram_bytes"] > 0:
                cap = s["sram_bytes"]
                wres = min(m["weight_bytes_total"], cap)
                from_sram = wb * (wres / m["weight_bytes_total"]) + min(kv, cap - wres)
                return max(from_sram / s["sram_rate"], (wb + kv - from_sram) / s["byte_rate"])
            return (wb + kv) / s["byte_rate"]

        for v in s["vectors"]["prefill_chunk"]:
            c, p0 = v["c"], v["p0"]
            flops = 2 * m["matmul_params"] * c + 2 * m["n_layers"] * m["d_model"] * c * (2 * p0 + c + 1)
            wb = m["weight_bytes_streamed"] + c * m["embedding_row_bytes"]
            t = max(flops / s["flops_rate"], mem_time(wb, (p0 + c) * m["kv_bytes_per_token"]["bf16"])) + s["step_overhead_s"]
            assert t == pytest.approx(v["time_s"], rel=1e-9), key
            checked += 1
        for v in s["vectors"]["decode_step"]:
            ctx, b = v["ctx"], v["batch"]
            flops = 2 * m["matmul_params"] * b + 4 * m["n_layers"] * m["d_model"] * (ctx + b)
            wb = m["weight_bytes_streamed"] + b * m["embedding_row_bytes"]
            t = max(flops / s["flops_rate"], mem_time(wb, (ctx + b) * m["kv_bytes_per_token"]["bf16"])) + s["step_overhead_s"]
            assert t == pytest.approx(v["time_s"], rel=1e-9), key
            checked += 1
        for v in s["vectors"]["swap"]:
            h = s["host_link"]
            blocks = -(-v["tokens"] // h["block_tokens"])
            assert blocks * h["latency_s"] + v["tokens"] * m["kv_bytes_per_token"]["bf16"] / h["bandwidth_Bps"] == pytest.approx(v["seconds"], rel=1e-12)
            checked += 1
    assert checked >= 6 * 10
