"""
Lesson 82 Example: A model server under load, simulated

Requests arrive at random moments, each wanting a random number of tokens.
One or more workers generate them. A worker may run several requests at once
(the continuous batching of lesson 79). We watch what users feel: the time to
the first token and the time to the full answer, as an average AND as a tail.

  1. One worker, one request at a time: latency against load
  2. Pooling: one worker against four, at the same utilisation
  3. Batching: the same worker allowed 1, 4 or 16 requests at once
  4. Capacity planning as arithmetic

The cost model is lesson 79's and is invented: a step for k sequences takes
0.020 + 0.0015 * k seconds. Tokens are treated as divisible, which is accurate
enough here. Nothing in this file touches a real network.
"""
from collections import deque
import math
import numpy as np
import matplotlib.pyplot as plt

FIXED, PER_SEQ = 0.020, 0.0015           # seconds per generation step: shared part, part per sequence
MEAN_TOKENS = 60

def step_time(k):
    return FIXED + PER_SEQ * k

def make_requests(rate, n, seed):
    """n requests arriving at random, `rate` per second on average (a Poisson process)."""
    rng = np.random.default_rng(seed)
    arrival = np.cumsum(rng.exponential(1 / rate, n))         # random gaps between arrivals
    tokens = rng.geometric(1 / MEAN_TOKENS, n)                # most answers short, a few long
    return arrival, tokens

def simulate(arrival, tokens, n_workers=1, max_batch=1):
    """Discrete-event simulation. Jump from event to event (an arrival, or a request finishing).
    A worker with k active requests gives each of them one token every step_time(k) seconds.
    Returns (time to first token, time to full answer) for every request."""
    n = len(arrival)
    remaining = [float(t) for t in tokens]                    # tokens still to generate
    ttft, latency = np.zeros(n), np.zeros(n)
    active = [[] for _ in range(n_workers)]                   # request numbers on each worker
    waiting = deque()                                         # the queue, first come first served
    clock, nxt, finished = 0.0, 0, 0
    while finished < n:
        # When is the next event?
        next_time = arrival[nxt] if nxt < n else math.inf
        for a in active:
            if a:
                next_time = min(next_time, clock + min(remaining[r] for r in a) * step_time(len(a)))
        elapsed, clock = next_time - clock, next_time
        # Every active request has made progress since the last event.
        for a in active:
            if a:
                made = elapsed / step_time(len(a))
                for r in a:
                    remaining[r] -= made
                for r in [r for r in a if remaining[r] < 1e-6]:
                    a.remove(r)
                    latency[r] = clock - arrival[r]
                    finished += 1
        # New arrivals join the queue; the queue feeds any worker with a free slot.
        while nxt < n and arrival[nxt] <= clock:
            waiting.append(nxt)
            nxt += 1
        while waiting:
            w = min(range(n_workers), key=lambda i: len(active[i]))    # the least busy worker
            if len(active[w]) >= max_batch:
                break
            r = waiting.popleft()
            active[w].append(r)
            ttft[r] = clock - arrival[r] + step_time(len(active[w]))  # its wait, plus one step
    return ttft, latency

def summary(values):
    return (f"{values.mean():8.1f} {np.percentile(values, 50):8.1f} "
            f"{np.percentile(values, 95):8.1f} {np.percentile(values, 99):8.1f}")

# --- 1. Latency against load ---------------------------------------------------------------------
service = MEAN_TOKENS * step_time(1)                          # average seconds of work per request
print(f"1. One worker, one request at a time. An average request needs {service:.2f} s of work,")
print(f"   so the worker can serve at most {1 / service:.2f} requests per second.")
print("   utilisation   requests/s   seconds to full answer:  mean   median    95th     99th   formula")
loads, curves = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95], []
for load in loads:
    arrival, tokens = make_requests(load / service, 4000, seed=1)
    _, latency = simulate(arrival, tokens)
    curves.append([latency.mean(), np.percentile(latency, 95), np.percentile(latency, 99)])
    print(f"   {load:11.0%}   {load / service:10.2f}                       {summary(latency)}"
          f"   {service / (1 - load):7.1f}")
print("   formula = work / (1 - utilisation), the textbook result for the mean in this simplest queue")

# --- 2. Pooling ---------------------------------------------------------------------------------------
print("\n2. Pooling at 80% utilisation: one worker, or four workers sharing one queue (4x the traffic)")
print("   workers   requests/s   seconds to full answer:  mean   median    95th     99th")
for n_workers in (1, 4):
    arrival, tokens = make_requests(n_workers * 0.8 / service, 4000, seed=1)
    _, latency = simulate(arrival, tokens, n_workers=n_workers)
    print(f"   {n_workers:7d}   {n_workers * 0.8 / service:10.2f}                       {summary(latency)}")

# --- 3. Batching in a serving setting -------------------------------------------------------------
print("\n3. One worker allowed to run several requests at once (continuous batching)")
print("   requests/s   batch limit   first token: mean  99th    full answer: mean  99th    tokens/s per request")
for rate in (0.5, 2.0, 5.0):
    for max_batch in (1, 4, 16):
        capacity = max_batch / (MEAN_TOKENS * step_time(max_batch))   # requests per second when full
        if rate >= capacity:
            print(f"   {rate:10.1f}   {max_batch:11d}   overloaded: can serve at most {capacity:.2f} requests/s, "
                  "the queue grows without limit")
            continue
        arrival, tokens = make_requests(rate, 2000, seed=3)
        ttft, latency = simulate(arrival, tokens, max_batch=max_batch)
        speed = (tokens.sum() - len(tokens)) / (latency - ttft).sum()  # after its first token
        print(f"   {rate:10.1f}   {max_batch:11d}   {ttft.mean():17.2f} {np.percentile(ttft, 99):5.2f}   "
              f"{latency.mean():17.1f} {np.percentile(latency, 99):5.1f}   {speed:12.1f}")

# --- 4. Capacity planning: arithmetic first, simulation second -------------------------------------
average_rate, peak_factor, target_utilisation, batch = 12.0, 2.5, 0.7, 16
machine_tokens_per_s = batch / step_time(batch)               # one machine with a full batch
peak_tokens_per_s = average_rate * peak_factor * MEAN_TOKENS
usable = machine_tokens_per_s * target_utilisation            # what we plan to ask of one machine
machines = math.ceil(peak_tokens_per_s / usable)
machines_for_average = math.ceil(average_rate * MEAN_TOKENS / usable)
print("\n4. Capacity planning")
print(f"   average load {average_rate:.0f} requests/s, peak {peak_factor} times that, {MEAN_TOKENS} tokens per answer")
print(f"   -> at peak {peak_tokens_per_s:,.0f} tokens/s must be generated")
print(f"   one machine at batch {batch}: {machine_tokens_per_s:.0f} tokens/s flat out, "
      f"{usable:.0f} at the target utilisation of {target_utilisation:.0%}")
print(f"   -> {machines} machines for the peak ({machines_for_average} would cover the average load)")

curves = np.array(curves)
plt.figure(figsize=(7, 4))
for column, label in enumerate(["mean", "95th percentile", "99th percentile"]):
    plt.plot([f"{load:.0%}" for load in loads], curves[:, column], "o-", label=label)
plt.xlabel("utilisation of the worker")
plt.ylabel("seconds to full answer")
plt.title("Latency does not rise steadily with load. It takes off.")
plt.legend()
plt.tight_layout()
plt.show()
