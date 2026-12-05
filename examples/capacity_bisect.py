"""A bracketing capacity probe (brief INV-19): the largest session count that meets the latency target, found by bisection, with a
MEASURED run on each side of it. Opt-in; INV-08's probe (``memory_hierarchy.probe_jobs``, one run at 40 sessions, then 16, 8, 4 on a miss,
extrapolated by the utilisation law in ``memory_hierarchy.score``) stays the default and is not touched.

Why. At 40 sessions the old probe either meets the target (then its in-progress sessions times a utilisation-law factor, at most 30,
is the capacity) or misses it (then the next probe is 16 sessions, a 2.5x step down, and the capacity is 16's in-progress sessions
times a factor of about 0.9): a miss by 0.6 percentage points moved one cell's cost per task 2.75x (INV-19 report). The utilisation law
also does not scale with load on a batched device (busy time hardly rises from 12 to 40 sessions), so a probe far below saturation
gives a capacity far below the truth, and one far above gives a cap of 30x that no run supports.

Method. A probe is a burst: ``n`` sessions arriving at ``rate`` per second (3 up to 40 sessions, ``3 n / 40`` above, ``probe_rate``), run to completion; it "meets the target" when 90% of
model calls inside the steady window meet the preset's TTFT and TPOT SLOs (``memory_hierarchy.SLO_TARGET``) and some task succeeds.
``bisect_capacity`` starts at ``n0`` (40: the old probe's own run, so its cached record is reused), doubles while the probe meets the
target (up to ``n_max``) or halves while it misses (down to ``n_min``), then bisects on the integer ``n`` between the largest meeting
and the smallest missing count until they are within ``tol`` of each other. The capacity is the sessions in progress of the largest
count that met the target (a measured point, ``score(..., extrapolate=False)``, no utilisation-law factor); the smallest missing count
is the measured point on the other side. A run costs seconds to minutes; at most ``max_runs`` are made.

Limits (stated, not hidden). The target-meeting test is noisy near the threshold (a 0.8-point change flips it), so the bracket is a
bracket of the noise; the answer holds for the seed. Bursts are transients: sessions in progress is the average over the window where
at least 80% of the peak are in progress. If the largest tested count (``n_max``) still meets the target, the capacity is only a lower
bound (``status`` "unbracketed"). A run whose steady window is under 20 s falls back to the whole run (``window``), its in-progress
count is then an underestimate; such runs are counted in the record.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import memory_hierarchy as mh  # noqa: E402

N0, N_MIN, N_MAX, TOL, MAX_RUNS = 40, 4, 2560, 0.10, 16


def probe_rate(n: int, n0: int = N0) -> float:
    """3 sessions per second up to ``n0`` sessions (INV-08's probe), then in proportion to ``n``: the burst keeps its 13 s length, so
    a count above ``n0`` is still a burst of simultaneous sessions. At a fixed 3 per second a task of about 100 s caps the sessions in
    progress at about 300 however large ``n`` is (Little's law), and a design that holds more is never bracketed."""
    return mh.PROBE_RATE if n <= n0 else mh.PROBE_RATE * n / n0


def probe_job(base: dict, n: int, n0: int = N0) -> dict:
    """The probe run of ``n`` sessions for a configuration ``base`` (a job without rate, n and stage): INV-08's own job at ``n0`` (stage 4)
    and its low probes at 16, 8 and 4 (stage 5), so their cached records answer; any other count is a stage 5 job."""
    return dict(base, rate=probe_rate(n, n0), n=n, stage=4 if n == n0 else 5)


def meets(rec: dict) -> bool:
    return "error" not in rec and rec.get("slo_attainment") is not None and rec["slo_attainment"] >= mh.SLO_TARGET and rec.get("success_rate", 0) > 0


def bisect_capacity(run, base: dict, n0: int = N0, n_min: int = N_MIN, n_max: int = N_MAX, tol: float = TOL,
                    max_runs: int = MAX_RUNS) -> dict:
    """``run(job) -> record`` (cached or simulated). Returns ``{status, lo, hi, runs, record}``: ``lo`` the largest count met, ``hi`` the
    smallest count that missed (None if unbracketed), ``runs`` every (n, slo_attainment, sessions in progress, window), ``record`` the
    run at ``lo`` (None when no tested count meets the target)."""
    seen: dict[int, dict] = {}

    def at(n: int) -> bool:
        if n not in seen:
            seen[n] = run(probe_job(base, n, n0))
        return meets(seen[n])

    lo = hi = None
    n = n0
    if at(n):
        lo = n
        while lo < n_max:
            n = min(n_max, lo * 2)
            if at(n):
                lo = n
            else:
                hi = n
                break
    else:
        hi = n
        while hi > n_min:
            n = max(n_min, hi // 2)
            if at(n):
                lo = n
                break
            hi = n
    if lo is not None and hi is not None:
        while hi - lo > max(1, math.ceil(tol * lo)) and len(seen) < max_runs:
            mid = (lo + hi) // 2
            if at(mid):
                lo = mid
            else:
                hi = mid
    status = "no-pass" if lo is None else "unbracketed" if hi is None else "bracketed"
    runs = [dict(n=k, slo=v.get("slo_attainment"), in_progress=v.get("concurrent_sessions"), window=v.get("window"), meets=meets(v))
            for k, v in sorted(seen.items()) if "error" not in v]
    return dict(status=status, lo=lo, hi=hi, runs=runs, record=seen[lo] if lo is not None else None)


def measured_score(result: dict, **kw) -> dict | None:
    """The cost of the bracketed capacity: ``memory_hierarchy.score`` of the record at ``lo`` with no extrapolation (None if none met)."""
    return None if result["record"] is None else mh.score(result["record"], extrapolate=False, **kw)
