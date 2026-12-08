These exercises practise thinking about a training job as a system: telling a scaling effect from a bug, planning for failure with numbers, and building two published remedies (backup workers and sharded optimiser state) in simulation.

## Exercise 1: Faster, and worse

A team trains a language model with data parallelism on 8 workers, each processing 32 sequences per step. They move to 64 workers, still 32 sequences each, and change nothing else. Throughput in tokens per second rises 7.6 times. But when they compare the two runs after the same number of training tokens, the 64-worker run has a clearly worse validation loss. Someone concludes that the distributed code must have a bug. Give the more likely explanation, say what the team should change, and describe two quick checks that would find a real bug if there were one.

<details>
<summary>Show answer</summary>

**The likely explanation is the batch, not a bug.** With 8 workers the batch was 8 x 32 = 256 sequences. With 64 workers it is 2,048. "The same number of training tokens" therefore means one eighth as many updates. The learning rate, warmup and schedule were tuned for a batch of 256 and for eight times as many steps. Lesson 68's exercise 4 showed exactly this picture: at an unchanged learning rate, a larger batch with fewer steps looks far worse, and most of the gap closes once the rate is re-tuned for the new batch.

The throughput figure is healthy: 7.6 times faster on 8 times the workers is 95% efficiency. The system is doing what it should. The recipe was not adapted to it.

**What to change.** Treat the batch of 2,048 as a new recipe: raise the peak learning rate (searching upward from the old value; with Adam expect it to grow more slowly than the batch), reconsider the warmup, and define the schedule over the new, smaller number of steps. Then compare runs at equal tokens again. If the loss still lags after tuning, the batch has passed the point where bigger pays, and some of the workers would be better used to make the run shorter with a smaller batch, or to run a second experiment.

**Two checks for a real bug.**

*   **The equality test at small scale.** Run 4 workers with shards of 16 and one worker with a batch of 64 on the same data in the same order. The weights must agree to rounding error. This catches wrong averaging, summing instead of averaging, and workers applying different updates.
*   **Are the workers reading different data?** Log the identifiers of the first few examples on each worker. If every worker shuffles with the same seed, all 64 read the same 32 sequences, and the real batch is 32, not 2,048. A cheap companion check is to compare a checksum of the weights across workers now and then: the copies must be identical.

</details>

## Exercise 2: Planning for failure with numbers

A training job uses 4,000 accelerators. Assume each one fails, independently, on average once in 40,000 hours. Writing a checkpoint takes 3 minutes. The team checkpoints every 12 hours, "because that was fine on the old 200-device cluster". Work out (a) how often the job is interrupted on average, (b) roughly what share of 12-hour stretches finish without an interruption, given that the chance of surviving `t` hours is `exp(-t / average time between interruptions)`, (c) the interval suggested by the lesson's rule of thumb, and roughly what overhead to expect at that interval. Then say why 12 hours was reasonable on the old cluster, and name one assumption in these sums that real hardware breaks.

<details>
<summary>Show answer</summary>

**(a)** 40,000 hours divided by 4,000 devices: the job is interrupted about every **10 hours**.

**(b)** The chance that 12 hours pass with no failure is `exp(-12 / 10) = exp(-1.2)`, about **0.30**. Seven stretches in ten are interrupted before they reach their checkpoint, and everything since the last one is lost. The job spends most of its time redoing work; it will take several times longer than planned.

**(c)** The rule of thumb is `sqrt(2 x save time x time between interruptions)`. The save time is 3 minutes, 0.05 hours: `sqrt(2 x 0.05 x 10) = sqrt(1) = 1 hour`. At that interval, saving costs 3 minutes in every 63, about 5%. A failure loses on average half an interval of work, about half an hour every 10 hours, another 5%, plus the restart itself. Expect an overhead of **roughly 10%**, which is the same order as the lesson's simulation found at its best setting.

**Why 12 hours was fine before.** On 200 devices the same sums give an interruption every 200 hours. The chance of a clean 12 hours was `exp(-12 / 200)`, about 94%, and the rule of thumb gives `sqrt(2 x 0.05 x 200)`, about 4.5 hours, so 12 hours was a little long but cost little. The interval that was sensible on one machine size is badly wrong on another, because the failure rate of the job grew twenty-fold while the habit stayed the same.

**An assumption that breaks.** Independence. Devices share power supplies, cooling, network switches and software, so failures arrive in clusters: one fault can remove many devices at once, and a bad software update can remove all of them. Two others worth naming: failure rates are not constant over a device's life, and a checkpoint can itself be unusable, which is why more than one is kept.

</details>

## Exercise 3: Backup workers against stragglers

Open the "Run it" tab and pick `exercise_3_backup_workers.py` from the file list. A synchronous step needs 256 gradients; each worker normally takes 1.0 s but 1 time in 100 takes 5 s. The starter still waits for every worker, so adding spare workers only makes things worse. Complete the three TODOs: make a step end when the 256th gradient arrives, compute the share of gradients thrown away, and compute useful examples per second per worker. You are done when the table shows the average step time falling as spare workers are added, and you can say how many spares are worth having.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 69, Exercise 3: Backup workers against stragglers

A synchronous step needs gradients from 256 workers. Each worker normally
finishes in 1.0 s, but 1 time in 100 it takes 5 s. Waiting for all 256 means
that almost every step waits for somebody.

A published remedy is to start a few EXTRA workers and take the first 256
gradients that arrive, ignoring the rest of that step.

This is the completed version.
"""
import numpy as np

NEEDED = 256                                     # gradients needed for one step
STEPS = 4000                                     # simulated steps
rng = np.random.default_rng(0)


def worker_times(n_workers):
    """Seconds each worker takes, for every simulated step: shape (STEPS, n_workers)."""
    return np.where(rng.random((STEPS, n_workers)) < 0.01, 5.0, 1.0)


def time_until_enough(times, needed):
    """For each step, the moment at which `needed` workers have finished."""
    return np.sort(times, axis=1)[:, needed - 1]         # the needed-th fastest worker


print(f"{'extra workers':>13}{'average step':>14}{'steps delayed':>15}"
      f"{'gradients wasted':>18}{'examples/s per worker':>23}")
for extra in [0, 1, 2, 4, 8, 16]:
    times = worker_times(NEEDED + extra)
    step = time_until_enough(times, NEEDED)
    wasted = extra / (NEEDED + extra)
    per_worker = NEEDED * 16 / step.mean() / (NEEDED + extra)
    print(f"{extra:>13}{step.mean():>13.2f}s{(step > 1.0).mean():>15.0%}{wasted:>18.1%}{per_worker:>23.1f}")
```

```text
extra workers  average step  steps delayed  gradients wasted  examples/s per worker
            0         4.68s            92%              0.0%                    3.4
            1         3.88s            72%              0.4%                    4.1
            2         2.92s            48%              0.8%                    5.4
            4         1.45s            11%              1.5%                   10.8
            8         1.01s             0%              3.0%                   15.4
           16         1.00s             0%              5.9%                   15.1
```

With no spares, 92% of steps wait for a slow worker and the average step takes 4.68 s. With 8 spare workers, 3% more hardware, the average step takes 1.01 s: each worker now does four and a half times as much useful work per second (15.4 against 3.4). With 256 workers and a 1% chance each, a typical step has two or three slow workers and rarely more than eight, so eight spares cover almost every step.

Sixteen spares are worse than eight per worker (15.1 against 15.4). Once nearly every step is already covered, further spares only add to the gradients computed and thrown away. The right number of spares is "a little more than the usual number of stragglers", and no more.

Two cautions for a real system. The discarded gradients belong to particular examples, so the scheme must make sure that data is used later and not lost. And if slowness is related to the data (a shard of unusually long documents is slow every time), always dropping the slowest workers means always dropping the same kind of example, which biases training. The simulation assumes slowness is pure bad luck.

</details>

## Exercise 4: Sharding the optimiser state

Open the "Run it" tab and pick `exercise_4_sharded_optimiser_state.py` from the file list. It extends the lesson's data-parallel loop to Adam, with the model's weights held in one flat vector. In `train_replicated` each of the 4 workers keeps Adam's two averages for all 384 weights: 3,072 numbers of optimiser state in total, four identical copies. `train_sharded` is a placeholder. Complete it so that worker `i` keeps the averages for only its quarter of the weights, updates only that quarter, and the updated quarters are gathered into the full vector that every worker then holds. You are done when the sharded run stores 768 numbers of state and its weights differ from the replicated run by exactly 0.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 69, Exercise 4: Sharding the optimiser state

The lesson's data-parallel loop, now with Adam. In plain data parallelism every
worker keeps a full copy of everything, including Adam's two running averages
(lesson 67: twice the size of the model). With 4 workers that is 4 identical
copies of the same optimiser state.

A published way to remove the redundancy: worker i keeps the optimiser state
for only ITS slice of the weights, updates that slice, and the updated slices
are gathered so that every worker again holds the full, identical weights.

This is the completed version.
"""
import numpy as np

# --- A two-layer network whose weights live in ONE flat vector -----------------------
data_rng = np.random.default_rng(0)
X_all = data_rng.normal(size=(4096, 10))
y_all = np.sin(X_all[:, 0]) + 0.5 * X_all[:, 1] * X_all[:, 2]
SHAPES = {"W1": (10, 32), "b1": (32,), "W2": (32, 1)}
P = sum(int(np.prod(shape)) for shape in SHAPES.values())      # number of weights


def unpack(theta):
    """Cut the flat vector into the model's arrays."""
    out, start = {}, 0
    for name, shape in SHAPES.items():
        size = int(np.prod(shape))
        out[name] = theta[start:start + size].reshape(shape)
        start += size
    return out


def gradient(theta, X, y):
    """Gradient of the mean squared error, as one flat vector of length P."""
    w = unpack(theta)
    h = np.tanh(X @ w["W1"] + w["b1"])
    d_pred = 2 * ((h @ w["W2"])[:, 0] - y)[:, None] / len(y)
    d_h = (d_pred @ w["W2"].T) * (1 - h ** 2)
    return np.concatenate([(X.T @ d_h).ravel(), d_h.sum(axis=0), (h.T @ d_pred).ravel()])


def adam_update(theta, g, m, v, t, lr=0.01, b1=0.9, b2=0.99, eps=1e-8):
    """One Adam step on the arrays given (they may be a slice). Changes m and v in place."""
    m[:] = b1 * m + (1 - b1) * g
    v[:] = b2 * v + (1 - b2) * g ** 2
    return theta - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)


N_WORKERS, BATCH, STEPS = 4, 64, 150
order = np.random.default_rng(2).permutation(len(y_all))
theta_start = np.random.default_rng(1).normal(0, 0.3, P)


def averaged_gradient(replicas, step):
    """Each worker computes a gradient on its shard of the batch; return the average."""
    rows = order[BATCH * (step % 64):BATCH * (step % 64) + BATCH]
    shards = np.array_split(rows, N_WORKERS)
    return sum(gradient(replicas[i], X_all[shards[i]], y_all[shards[i]])
               for i in range(N_WORKERS)) / N_WORKERS


def train_replicated():
    """Every worker keeps the FULL optimiser state. Returns (weights of worker 0, numbers of state)."""
    replicas = [theta_start.copy() for _ in range(N_WORKERS)]
    m = [np.zeros(P) for _ in range(N_WORKERS)]
    v = [np.zeros(P) for _ in range(N_WORKERS)]
    for step in range(STEPS):
        g = averaged_gradient(replicas, step)
        for i in range(N_WORKERS):               # every worker updates all P weights itself
            replicas[i] = adam_update(replicas[i], g, m[i], v[i], step + 1)
    return replicas[0], sum(a.size for a in m + v)


def train_sharded():
    """Worker i keeps optimiser state only for its slice. Returns (weights of worker 0, numbers of state)."""
    replicas = [theta_start.copy() for _ in range(N_WORKERS)]
    slices = np.array_split(np.arange(P), N_WORKERS)             # who owns which weights
    m = [np.zeros(len(s)) for s in slices]
    v = [np.zeros(len(s)) for s in slices]
    for step in range(STEPS):
        g = averaged_gradient(replicas, step)
        # Each worker updates only the slice it owns, with its own small m and v.
        updated = [adam_update(replicas[i][slices[i]], g[slices[i]], m[i], v[i], step + 1)
                   for i in range(N_WORKERS)]
        new_theta = np.concatenate(updated)                      # gather the slices
        replicas = [new_theta.copy() for _ in range(N_WORKERS)]  # everyone holds the full weights again
    return replicas[0], sum(a.size for a in m + v)


full, full_state = train_replicated()
sharded, sharded_state = train_sharded()
print(f"The model has {P} weights; {N_WORKERS} workers.")
print(f"replicated state: {full_state:>5} numbers of optimiser state across all workers")
print(f"sharded state   : {sharded_state:>5} numbers of optimiser state across all workers")
print(f"largest weight difference between the two runs: {np.abs(full - sharded).max():.1e}")
print(f"each step a worker now also sends its updated slice: about {P // N_WORKERS} more numbers per worker")
```

```text
The model has 384 weights; 4 workers.
replicated state:  3072 numbers of optimiser state across all workers
sharded state   :   768 numbers of optimiser state across all workers
largest weight difference between the two runs: 0.0e+00
each step a worker now also sends its updated slice: about 96 more numbers per worker
```

The weights are identical, to the last bit. Adam treats every weight separately: the update of weight number 17 uses only the gradient and the two averages of weight number 17. So it makes no difference which worker performs it, as long as exactly one does and everyone hears the result.

The saving is the whole redundancy: 768 numbers of state in place of 3,072, a factor equal to the number of workers. For a real model, where lesson 67 counted Adam's state at twice the size of the weights, that is a large share of each device's memory handed back. The published methods go further in the same direction and shard the gradients and then the weights themselves.

The cost is on the last line: an extra exchange. After the update each worker must send out its slice and receive the others before the next forward pass. Memory was bought with communication, which is the trade behind most of this lesson.

</details>
