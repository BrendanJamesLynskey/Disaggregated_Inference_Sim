"""Brief INV-37 (RQ-28): an opt-in host-CPU resource for the scheduled colocated instances.

Default off (``SimConfig.host_cpu = None``): every earlier number is reproduced bit for bit. When on, the host is a pool of
``cores`` cores shared by every instance of the simulated node slice, and four kinds of host work queue for those cores:

* per call (when a request arrives, before it can be queued for the engine): ``call_base_s`` plus ``tokenise_s_per_token`` and
  ``hash_s_per_token`` times the prompt length (the whole prompt is tokenised and its prefix blocks hashed on every call);
* per engine step (serial, one core): ``step_base_s + step_per_seq_s * batch`` for the scheduler and
  ``detok_s_per_token`` for each token the step emits (detokenisation, stop-string match, streaming);
* per engine step (parallel): ``mask_s_per_token`` for each emitting row whose output is constrained, spread over at most
  ``mask_threads`` cores (``mask`` = "structured": rows marked ``Request.structured``; "all"; "none");
* tools on the same host (``tool_cpu_share`` above 0): a tool call occupies one core for ``tool_cpu_share`` of its wait.

With ``overlap`` the work for step n+1 is issued when step n starts (SGLang's zero-overhead scheduler, vLLM V1 async scheduling:
arXiv sources in the Lab's references) and only the part still running when step n ends stalls the device; without it the step waits
for its host work in full (vLLM V0 style). The first step after an idle gap always waits in full.

Every unit cost is an input with a source or the word ASSUMPTION in the Lab's INV-37 write-up; none is calibrated here.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HostCpu:
    cores_per_node: float = 32.0          # host cores for ``node_accels`` accelerators; the simulated slice gets its share
    node_accels: int = 8
    call_base_s: float = 100e-6
    tokenise_s_per_token: float = 1.0e-6
    hash_s_per_token: float = 0.154e-6
    step_base_s: float = 200e-6
    step_per_seq_s: float = 1e-6
    detok_s_per_token: float = 10e-6
    mask_s_per_token: float = 40e-6
    mask: str = "structured"              # "structured" | "all" | "none"
    mask_threads: int = 16
    overlap: bool = True
    tool_cpu_share: float = 0.0

    def cores_for(self, accels: int) -> int:
        return max(1, round(self.cores_per_node * accels / self.node_accels))


class HostStats:
    """Core-seconds by kind and the seconds the engines and calls waited (all instances summed)."""

    def __init__(self, cores: int):
        self.cores = cores
        self.busy = {"call": 0.0, "step": 0.0, "mask": 0.0, "tool": 0.0}
        self.step_stall_s = 0.0           # device idle time caused by host work (summed over instances)
        self.steps_stalled = 0
        self.steps = 0
        self.call_delay_s = 0.0
        self.calls = 0
        self.tool_delay_s = 0.0
        self.tools = 0
        self.per_second: dict[int, float] = {}    # core-seconds finished in each simulated second (kind-summed)
