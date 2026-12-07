"""INV-49: seeds 2 and 3 of the 70B coding cell (2% tool share) at the low and high link latency for capacity-first and speed-first (the hybrid is not run: one bracket is 10 minutes).
One worker; the same bracketing as ``inv49_link_default.py``."""
import sys

import inv49_link_default as m  # noqa: E402

h = m.h
cod = h.C70[h.CODING[0]]
for sd in (2, 3):
    for lv in ("high", "low"):
        for d in m.designs(lv)[:2]:
            t = (cod, sd, d)
            if h.cm.task_key(*t) in h.load_done(h.BRACKETS):
                continue
            r = h.run_task(t)
            h.say(f"{cod[0]} {d} seed {sd}: {r['status']} lo {r['lo']} hi {r['hi']}, ${r.get('usd_per_task') or 0:.4f} a task, {r['seconds']:.0f} s [seeds extra]")
