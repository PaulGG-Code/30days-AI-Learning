"""
Lesson 82, Exercise 4: How many workers does the peak need?

The lesson's capacity planning was arithmetic. Here you check it against a
simulation. At peak, 6 requests arrive per second; each needs 1.29 seconds of
work on average (some far more). The target: 95% of requests finished within
6 seconds. How many workers, each handling one request at a time and sharing
one queue, does that take? And what if the forecast of the peak is 20% too low?

The script runs as it is: the arithmetic is done and simulate() is complete,
but the table is filled with zeros. Complete the two TODOs.
"""
import heapq
import math
import numpy as np

PEAK_RATE, MEAN_WORK, TARGET_P95 = 6.0, 1.29, 6.0

def simulate(n_workers, rate=PEAK_RATE, n=6000, seed=0):
    """First come, first served, n_workers workers. Returns every request's latency in seconds."""
    rng = np.random.default_rng(seed)
    arrival = np.cumsum(rng.exponential(1 / rate, n))
    work = rng.exponential(MEAN_WORK, n)
    free_at = [0.0] * n_workers              # when each worker next becomes free (kept as a heap)
    latency = np.zeros(n)
    for i in range(n):
        start = max(arrival[i], heapq.heappop(free_at))      # the worker that frees up first
        heapq.heappush(free_at, start + work[i])
        latency[i] = start + work[i] - arrival[i]
    return latency

# --- Arithmetic first ----------------------------------------------------------------------------
offered = PEAK_RATE * MEAN_WORK                               # worker-seconds of work arriving per second
at_100 = math.ceil(offered)                                   # just enough to keep up, on average
at_70 = math.ceil(offered / 0.7)                              # planned to be 70% busy at peak
print(f"work arriving at peak: {offered:.2f} worker-seconds per second")
print(f"arithmetic: {at_100} workers at 100% utilisation, {at_70} workers at a 70% target")

# --- Then simulate: at the forecast peak, and at a peak 20% higher than forecast --------------------
print(f"\n                        forecast peak ({PEAK_RATE:.1f}/s)        peak 20% above forecast ({PEAK_RATE * 1.2:.1f}/s)")
print("workers   utilisation   mean    95th   target met?    mean    95th   target met?")
smallest, smallest_safe = None, None
for n_workers in range(at_100, at_70 + 2):
    # TODO 1: simulate this number of workers twice: at the forecast peak, simulate(n_workers),
    #         and at a peak 20% higher, simulate(n_workers, rate=PEAK_RATE * 1.2).
    latency = higher = np.zeros(1)                            # placeholder: no simulation yet
    p95, p95_higher = np.percentile(latency, 95), np.percentile(higher, 95)
    # TODO 2: remember the first n_workers whose p95 meets TARGET_P95 in `smallest`, and the
    #         first that meets it at BOTH traffic levels in `smallest_safe`.
    print(f"{n_workers:7d}   {offered / n_workers:11.0%}   {latency.mean():4.1f}   {p95:5.1f}   "
          f"{'yes' if p95 <= TARGET_P95 else 'no':<11}   {higher.mean():5.1f}   {p95_higher:5.1f}   "
          f"{'yes' if p95_higher <= TARGET_P95 else 'no'}")
print(f"\nsmallest number of workers that meets the {TARGET_P95:.0f} s target at the forecast peak: {smallest}")
print(f"smallest number that still meets it if the peak is 20% higher: {smallest_safe}")
