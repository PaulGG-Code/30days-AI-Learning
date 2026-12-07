"""
Lesson 69 Example: Training on many machines, simulated on one

Nothing here is distributed: the "workers" are entries in a Python list. That is
enough to check the arithmetic of data parallelism and to explore, with simple
models, the three things that limit it.

  1. Data parallelism: N workers, one shard of the batch each, gradients
     averaged, the same update applied to every copy. Equal to one machine?
  2. Splitting one large matrix across two devices.
  3. Communication: a simple model of step time, speed-up and efficiency.
  4. Stragglers: a synchronous step waits for its slowest worker.
  5. Failures: how often a big job is interrupted, and how often to checkpoint.

EVERY TIME AND FAILURE RATE BELOW IS INVENTED for illustration. The shapes of
the curves are the lesson; the numbers are not measurements of any real system.
"""
import numpy as np
import matplotlib.pyplot as plt

# --- A small model and its gradient (a two-layer network, lesson 35) ------------------
data_rng = np.random.default_rng(0)
X_all = data_rng.normal(size=(4096, 10))
y_all = np.sin(X_all[:, 0]) + 0.5 * X_all[:, 1] * X_all[:, 2]


def new_weights(seed=1):
    r = np.random.default_rng(seed)
    return {"W1": r.normal(0, 0.3, (10, 32)), "b1": np.zeros(32), "W2": r.normal(0, 0.3, (32, 1))}


def gradient(w, X, y):
    """Gradient of the mean squared error over the examples in X, y."""
    h = np.tanh(X @ w["W1"] + w["b1"])
    d_pred = 2 * ((h @ w["W2"])[:, 0] - y)[:, None] / len(y)
    d_h = (d_pred @ w["W2"].T) * (1 - h ** 2)
    return {"W1": X.T @ d_h, "b1": d_h.sum(axis=0), "W2": h.T @ d_pred}


def loss(w, X, y):
    return float(np.mean(((np.tanh(X @ w["W1"] + w["b1"]) @ w["W2"])[:, 0] - y) ** 2))


# --- 1. Data parallelism ------------------------------------------------------------
N_WORKERS, BATCH, STEPS, LR = 4, 64, 200, 0.05
order = np.random.default_rng(2).permutation(len(y_all))

single = new_weights()                                    # one machine, the whole batch
for step in range(STEPS):
    rows = order[BATCH * (step % 64):BATCH * (step % 64) + BATCH]
    g = gradient(single, X_all[rows], y_all[rows])
    for k in single:
        single[k] -= LR * g[k]

replicas = [new_weights() for _ in range(N_WORKERS)]      # every worker starts with the same copy
numbers_sent = 0
for step in range(STEPS):
    rows = order[BATCH * (step % 64):BATCH * (step % 64) + BATCH]
    shards = np.array_split(rows, N_WORKERS)              # each worker gets its own 16 examples
    # Each worker computes a gradient on ITS shard with ITS copy of the weights.
    local = [gradient(replicas[i], X_all[shards[i]], y_all[shards[i]]) for i in range(N_WORKERS)]
    # Communication: the gradients are averaged, and every worker receives the average.
    average = {k: sum(g[k] for g in local) / N_WORKERS for k in local[0]}
    numbers_sent += N_WORKERS * sum(a.size for a in average.values())
    for w in replicas:                                    # every copy applies the same update
        for k in w:
            w[k] -= LR * average[k]

n_weights = sum(a.size for a in single.values())
print("1. Data parallelism: 4 workers x 16 examples against 1 machine x 64 examples, 200 steps")
print(f"   loss on all data: single machine {loss(single, X_all, y_all):.6f}, "
      f"worker 0's copy {loss(replicas[0], X_all, y_all):.6f}")
print(f"   largest weight difference, worker 0 against the single machine: "
      f"{max(np.abs(replicas[0][k] - single[k]).max() for k in single):.1e}")
print(f"   largest weight difference between any two workers:              "
      f"{max(np.abs(replicas[0][k] - w[k]).max() for w in replicas for k in single):.1e}")
print(f"   the model has {n_weights} weights; each step every worker sent {n_weights} numbers "
      f"({numbers_sent:,} in total over the run)")

# --- 2. Splitting one large matrix across two devices -------------------------------
x = data_rng.normal(size=(8, 10))
W = single["W1"]
left, right = W[:, :16], W[:, 16:]                        # device A holds 16 columns, device B the rest
joined = np.concatenate([x @ left, x @ right], axis=1)    # each computes its part; the parts are joined
print("\n2. One 10x32 matrix held as two halves on two devices")
print(f"   largest difference from the undivided product: {np.abs(joined - x @ W).max():.1e}")


# --- 3. A simple model of communication overhead -------------------------------------
def step_time(n_workers, compute=1.0, fixed_sync=0.02, sync_per_worker=0.001):
    """Seconds per step when ONE batch is shared between n workers (invented numbers).
    compute: seconds for one worker to process the whole batch alone.
    The exchange of gradients costs a fixed amount plus a little per worker."""
    if n_workers == 1:
        return compute
    return compute / n_workers + fixed_sync + sync_per_worker * n_workers


TOKENS = 65_536                                           # tokens one worker handles in `compute` seconds
print("\n3. A model of step time with communication (invented numbers, not measurements)")
print("            ONE BATCH SHARED BETWEEN THE WORKERS      BATCH GROWS WITH THE WORKERS")
print(f"   {'workers':>7}{'step time':>11}{'speed-up':>10}{'efficiency':>12}"
      f"{'step time':>16}{'tokens/s':>12}{'efficiency':>12}")
worker_counts = [1, 2, 4, 8, 16, 32, 64, 128]
speedups = []
for n in worker_counts:
    shared = step_time(n)                                 # the same batch, cut into n shards
    speedups.append(step_time(1) / shared)
    grown = step_time(n, compute=1.0 * n)                 # n times the batch: a full shard each
    throughput = n * TOKENS / grown
    print(f"   {n:>7}{shared:>10.3f}s{speedups[-1]:>10.1f}{speedups[-1] / n:>12.0%}"
          f"{grown:>15.3f}s{throughput:>12,.0f}{throughput / (n * TOKENS):>12.0%}")

# --- 4. Stragglers ------------------------------------------------------------------
print("\n4. Each worker is normally done in 1.0 s, but 1 time in 100 it takes 5 s")
sim_rng = np.random.default_rng(3)
for n in [1, 16, 128, 1024]:
    times = np.where(sim_rng.random((2000, n)) < 0.01, 5.0, 1.0)     # 2000 simulated steps
    print(f"   {n:>5} workers: average step {times.max(axis=1).mean():.2f} s   "
          f"(steps with at least one slow worker: {(times.max(axis=1) > 1).mean():.0%})")

# --- 5. Failures and the checkpoint interval ----------------------------------------
DEVICE_HOURS_BETWEEN_FAILURES = 50_000                    # one device: a failure every ~6 years
print("\n5. If one device fails on average once in 50,000 hours, a job using")
for n in [1, 100, 2000, 20_000]:
    print(f"   {n:>6} devices is interrupted every {DEVICE_HOURS_BETWEEN_FAILURES / n:>8,.1f} hours on average")

WORK, MTBF, SAVE, RESTART = 500.0, 25.0, 0.1, 0.25        # hours; MTBF = 50,000 / 2000 devices


def hours_to_finish(interval, trials=400, seed=4):
    """Average wall-clock hours for 500 hours of work, checkpointing every `interval` hours."""
    r = np.random.default_rng(seed)
    total = np.zeros(trials)
    for _ in range(int(np.ceil(WORK / interval))):        # one segment = work + writing a checkpoint
        unfinished = np.arange(trials)
        while len(unfinished):
            until_failure = r.exponential(MTBF, len(unfinished))
            done = until_failure >= interval + SAVE
            # Success: the segment's time. Failure: the time lost, plus a restart; try again.
            total[unfinished] += np.where(done, interval + SAVE, until_failure + RESTART)
            unfinished = unfinished[~done]
    return total.mean()


print(f"\n   500 hours of work on 2,000 devices (an interruption every {MTBF:.0f} hours on average):")
print(f"   chance of 500 hours with no failure at all: {np.exp(-WORK / MTBF):.0e}")
for interval in [0.25, 0.5, 1, 2, 4, 8, 16]:
    hours = hours_to_finish(interval)
    print(f"   checkpoint every {interval:>5} h: finishes in {hours:6.1f} h   ({hours / WORK - 1:.1%} overhead)")
print(f"   rule of thumb, sqrt(2 x save time x time between failures) = {np.sqrt(2 * SAVE * MTBF):.1f} h")

# --- Figure: ideal against modelled speed-up ----------------------------------------
plt.figure(figsize=(6, 4))
plt.plot(worker_counts, worker_counts, "--", label="ideal")
plt.plot(worker_counts, speedups, "o-", label="with communication cost")
plt.xscale("log", base=2)
plt.yscale("log", base=2)
plt.xlabel("workers")
plt.ylabel("speed-up")
plt.title("One batch shared between more workers")
plt.legend()
plt.tight_layout()
plt.show()
