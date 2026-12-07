"""INV-49: INV-47's burst knees (70B, seed 1, interactive turns, capacity-first, speed-first, B200) at one latency per ring step.

    python examples/inv49_knees.py <us per step> [--report]

Sets INV47B_LINK_US (``latency_at_concurrency.py``'s own option; its own cache and output per value) and cuts INV-47's grid to one size, one seed and one scenario.
Run under ``systemd-run --user --scope -p MemoryMax=6G nice -n 15``; at most 2 workers.
"""
import os
import sys

us = sys.argv[1]
os.environ["INV47B_LINK_US"] = us
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import latency_at_concurrency as L  # noqa: E402

L.SCEN = {"AGS-1I": L.SCEN["AGS-1I"]}
L.PROGRESS = type(L.PROGRESS)("/home/brendan/Claude_sandbox/_handoff/rigpa_demo/progress/inv49_knees.log")
DES = ["capacity", "speed", "b200"]
if "--report" in sys.argv:
    L.report()
else:
    workers = 1 if "--one" in sys.argv else 2
    if "--light" in sys.argv:                      # one session alone only (the light-load run of each design): the per-user speed at this latency
        L.main_run(workers, False, False, (), ("70b",), (1,), DES)
    else:
        L.main_run(workers, False, False, L.COUNTS, ("70b",), (1,), DES)
        L.run_adaptive(workers, False, ("70b",), (1,), DES)
    L.report()
