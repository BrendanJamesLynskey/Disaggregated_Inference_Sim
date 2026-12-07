"""INV-49: Llama-3-8B coding corner (2% tool share), seed 1, at the low and high link latency (one worker)."""
import inv49_link_default as m

h = m.h
e8 = h.C8[h.CELLS8[0]]
for lv in ("high", "low"):
    for d in m.designs(lv):
        t = (e8, 1, d)
        if h.cm.task_key(*t) in h.load_done(h.BRACKETS):
            continue
        r = h.run_task(t)
        h.say(f"{e8[0]} {d}: {r['status']} lo {r['lo']} hi {r['hi']}, ${r.get('usd_per_task') or 0:.4f} a task, {r['seconds']:.0f} s [8B extra]")
