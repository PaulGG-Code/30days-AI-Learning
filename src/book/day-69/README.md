
# Lesson 69: Training on many machines: data parallelism, sharding and failure

## More than one party can carry

Some loads are too large for one party, however strong. Our explorer has seen how a big expedition handles it: several teams leave by different paths, each carrying part of the supplies, and meet every evening to compare notes and agree on tomorrow's direction. It works, on three conditions. Everyone must end the evening with the same plan. The evening meeting must not eat the day. And when one team is late or lost, the expedition needs a rule for what happens next.

Training a large model on many machines has exactly those three problems. This lesson takes the loop of lesson 68 and runs it on many **workers** (a worker is one accelerator, or one machine, taking part in a training job). Nothing here is truly distributed: the workers are entries in a Python list, and every time and failure rate is invented for illustration. That is enough to check the arithmetic and to see the shape of each limit. The worked example is a small two-layer network trained by four workers.

## Why one machine is not enough

Two limits from earlier lessons meet here. Lesson 67 showed the memory wall: beyond a certain size, a model with its gradients, optimiser state and activations does not fit on one accelerator at all. Lesson 66 counted the compute: the total arithmetic needed for a large model on a large dataset, divided by what one accelerator can do in a second, comes to years. Neither limit can be engineered away on a single device. The only remaining direction is sideways: more devices, working together.

## Data parallelism: one batch, many workers

The simplest scheme, and the workhorse, is **data parallelism**. Every worker holds a complete copy of the model. For each step:

1.  the batch is cut into pieces, one **shard** per worker;
2.  each worker runs the forward and backward pass on its shard and gets a gradient;
3.  the gradients are averaged, and every worker receives the average;
4.  every worker applies the same update to its own copy.

It is lesson 68's gradient accumulation turned sideways. There, micro-batches were processed one after another on one machine. Here they are processed at the same moment on different machines. The reason it works is the same: the gradient of a mean is the mean of the gradients.

```python
    shards = np.array_split(rows, N_WORKERS)              # each worker gets its own 16 examples
    # Each worker computes a gradient on ITS shard with ITS copy of the weights.
    local = [gradient(replicas[i], X_all[shards[i]], y_all[shards[i]]) for i in range(N_WORKERS)]
    # Communication: the gradients are averaged, and every worker receives the average.
    average = {k: sum(g[k] for g in local) / N_WORKERS for k in local[0]}
    numbers_sent += N_WORKERS * sum(a.size for a in average.values())
    for w in replicas:                                    # every copy applies the same update
        for k in w:
            w[k] -= LR * average[k]
```

The example trains this way for 200 steps and, separately, trains one copy on the whole batch of 64 on a single machine.

```text
1. Data parallelism: 4 workers x 16 examples against 1 machine x 64 examples, 200 steps
   loss on all data: single machine 0.279373, worker 0's copy 0.279373
   largest weight difference, worker 0 against the single machine: 3.9e-16
   largest weight difference between any two workers:              0.0e+00
   the model has 384 weights; each step every worker sent 384 numbers (307,200 in total over the run)
```

Two things are confirmed. Four workers on 16 examples each are the same training run as one machine on 64, up to the rounding that comes from adding numbers in a different order. And the copies never drift apart: they start identical and apply identical updates, so they stay identical. That second property is what makes the scheme simple, and it is worth checking in a real system, because a job whose copies have quietly diverged is no longer training one model.

This scheme is **synchronous**: nobody moves on until everyone's gradient is in. Remember that, because two of the three problems below come from it.

## The price: communication

Look at the last line of that output. Every worker sends a message the size of the whole model at every step, whatever the batch size. For the toy that is 384 numbers. For a model with billions of weights it is billions of numbers, every step, between every worker. The operation in which everyone contributes a value and everyone receives the combined result has a name, **all-reduce**, and its cost is the first limit on scaling.

To see how it limits, the example uses a deliberately simple model of the time one step takes:

```python
def step_time(n_workers, compute=1.0, fixed_sync=0.02, sync_per_worker=0.001):
    """Seconds per step when ONE batch is shared between n workers (invented numbers).
    compute: seconds for one worker to process the whole batch alone.
    The exchange of gradients costs a fixed amount plus a little per worker."""
    if n_workers == 1:
        return compute
    return compute / n_workers + fixed_sync + sync_per_worker * n_workers
```

The computation divides between the workers. The exchange does not. Three measures describe the result. **Throughput** is the amount of data processed per second, for a language model in tokens per second. **Speed-up** is how many times faster the job runs than on one worker. **Efficiency** is the speed-up divided by the number of workers: the share of the ideal that was achieved. In this model it is also the share of each step the workers spend computing instead of waiting, which is called **utilisation**.

```text
3. A model of step time with communication (invented numbers, not measurements)
            ONE BATCH SHARED BETWEEN THE WORKERS      BATCH GROWS WITH THE WORKERS
   workers  step time  speed-up  efficiency       step time    tokens/s  efficiency
         1     1.000s       1.0        100%          1.000s      65,536        100%
         2     0.522s       1.9         96%          1.022s     128,250         98%
         4     0.274s       3.6         91%          1.024s     256,000         98%
         8     0.153s       6.5         82%          1.028s     510,008         97%
        16     0.099s      10.2         63%          1.036s   1,012,139         97%
        32     0.083s      12.0         38%          1.052s   1,993,490         95%
        64     0.100s      10.0         16%          1.084s   3,869,284         92%
       128     0.156s       6.4          5%          1.148s   7,307,150         87%
```

Read the left half first. One fixed batch is cut into ever smaller shards. Each worker's share of computing shrinks, the exchange does not, and soon the workers spend most of each step waiting. Past 32 workers the job gets slower. Adding machines to a fixed amount of work per step always ends this way; only the point where it happens depends on the numbers.

The right half is what large runs do instead: every new worker brings a full-sized shard of its own, so the batch grows with the number of workers. The exchange is now a small tax on a full day's work, and efficiency stays high. This is the practical reason large runs use enormous batches. But lesson 68 showed the other side of that bargain: beyond some size a bigger batch stops buying better training. Scaling is squeezed between the two.

## When the model itself does not fit

Data parallelism assumes that one worker can hold the whole model. When it cannot (lesson 67), the model itself must be divided. There are two ways to cut it.

**By layers.** The first few layers live on one device, the next few on another, and so on. Activations flow forward from device to device and gradients flow back. The devices form a pipeline, and the difficulty is keeping every stage busy: while one stage works on a batch, the others are idle unless several micro-batches are sent through in a staggered sequence.

**By splitting the large matrices.** Each device holds a slice of every big weight matrix and computes its part of every matrix multiplication; the parts are then joined. Lesson 67 showed why this is legitimate: every cell of a matrix product is independent of the others.

```python
left, right = W[:, :16], W[:, 16:]                        # device A holds 16 columns, device B the rest
joined = np.concatenate([x @ left, x @ right], axis=1)    # each computes its part; the parts are joined
```

```text
2. One 10x32 matrix held as two halves on two devices
   largest difference from the undivided product: 0.0e+00
```

The price is communication inside every layer, not once per step, so this cut is usually reserved for devices joined by the fastest links, typically those inside one machine. Large published systems combine all three: a model split across a few devices, a pipeline of such groups, and many data-parallel copies of the whole arrangement.

Two more things are sharded. **Optimiser state**: in plain data parallelism every worker keeps its own identical copy of Adam's two averages, which lesson 67 counted as twice the model. Published methods give each worker only a slice of that state. Each worker updates its slice of the weights and the slices are gathered. Exercise 4 builds this and shows the result is unchanged. **Data**: the training set is stored as many files, also called shards, and each worker reads different ones. The rules are that no two workers read the same examples and that together they cover everything.

## Stragglers

A synchronous step is as slow as its slowest worker, and with enough workers somebody is always slow: a busy disk, an overheating device, a noisy neighbour on shared hardware. Such a worker is called a **straggler**.

```text
4. Each worker is normally done in 1.0 s, but 1 time in 100 it takes 5 s
       1 workers: average step 1.04 s   (steps with at least one slow worker: 1%)
      16 workers: average step 1.63 s   (steps with at least one slow worker: 16%)
     128 workers: average step 3.84 s   (steps with at least one slow worker: 71%)
    1024 workers: average step 5.00 s   (steps with at least one slow worker: 100%)
```

A hiccup that costs a single worker 4% of its time costs a thousand workers four fifths of theirs. A rare event per worker becomes a constant condition for the job. The published remedies are of two kinds. One keeps the step synchronous but stops waiting for everyone: start a few spare workers and use the first gradients to arrive (exercise 3). The other gives up synchrony and lets each worker send its gradient whenever it is ready, at the price of applying gradients computed from weights that are already slightly out of date.

## Failure as a normal event

The same multiplication applies to failures, with larger consequences.

```text
5. If one device fails on average once in 50,000 hours, a job using
        1 devices is interrupted every 50,000.0 hours on average
      100 devices is interrupted every    500.0 hours on average
     2000 devices is interrupted every     25.0 hours on average
    20000 devices is interrupted every      2.5 hours on average
```

A device that fails about once in six years sounds reliable, and it is. Two thousand of them, all needed at once, fail about once a day. If failures are independent, the time between interruptions is one device's figure divided by the number of devices. A job of weeks on thousands of devices will therefore be interrupted many times, and the complete checkpoint of lesson 68 stops being a precaution and becomes part of the design.

How often to checkpoint is a real trade. Saving costs time. Saving rarely loses more work at each failure. The example simulates 500 hours of work under random failures, with a checkpoint that takes six minutes to write and fifteen minutes to restart from:

```text
   500 hours of work on 2,000 devices (an interruption every 25 hours on average):
   chance of 500 hours with no failure at all: 2e-09
   checkpoint every  0.25 h: finishes in  711.6 h   (42.3% overhead)
   checkpoint every   0.5 h: finishes in  613.1 h   (22.6% overhead)
   checkpoint every     1 h: finishes in  567.8 h   (13.6% overhead)
   checkpoint every     2 h: finishes in  553.0 h   (10.6% overhead)
   checkpoint every     4 h: finishes in  562.5 h   (12.5% overhead)
   checkpoint every     8 h: finishes in  609.1 h   (21.8% overhead)
   checkpoint every    16 h: finishes in  734.5 h   (46.9% overhead)
   rule of thumb, sqrt(2 x save time x time between failures) = 2.2 h
```

Without checkpoints the job would, in effect, never finish. Checkpointing too often wastes 42% of the time on saving; too seldom wastes 47% on redoing lost work. The best interval sits near the value given by a classical rule of thumb from high-performance computing: the square root of twice the save time multiplied by the average time between failures. Even at the best setting about a tenth of the machine time goes to failure and its insurance. That is a normal cost of working at this scale.

## Common mistakes, and how to know it is working

*   **Every worker reading the same data.** If all workers shuffle with the same seed, they all draw the same examples. The job runs, the averaged gradient is that of a batch a fraction of the intended size, and nothing reports an error.
*   **Averaging unequal shards as if they were equal.** When shards differ in size, as at the end of a dataset, the gradients must be weighted by the number of examples in each.
*   **Forgetting that the batch changed.** Eight workers with 64 examples each are a batch of 512. A learning rate tuned on one worker is wrong for it (lesson 68).
*   **Reporting speed without efficiency.** "Twice as fast on four times the hardware" is a 50% efficiency. Quote throughput together with the number of devices.

The test of correctness is the one this lesson ran: at small scale, the parallel run must match a single-machine run on the combined batch, and all copies must hold identical weights. The test of performance is throughput measured against the ideal as workers are added. When not to distribute at all: if the job fits on one device and finishes in acceptable time. Every added machine brings communication, stragglers and failures with it, and for a small model the exchange of gradients can cost more than the computation it divides.

## What the simulation leaves out, and where this leads

Our workers share one memory, never wait, and never fail unless we roll a die for them. A real system has networks with their own limits, software to move the gradients, schedulers that hand out machines, and failures that are not independent: a power or cooling fault can take out many devices at once. Our timing model has three invented constants; a real team measures its own curve, and the measurement often surprises them. What carries over is the structure: identical copies kept in step, a cost of communication that does not shrink with the work, slowness and failure multiplied by the number of devices, and checkpoints as the answer.

The run is now large, long and expensive, and nobody can see inside it. Lesson 70 is about watching it: what to log, how to read the curves, what a loss spike looks like before it becomes a divergence, and how to judge the model that comes out.

---

*"Many teams reach the pass sooner than one, but only if they meet each evening, wait for no one for ever, and know where they last agreed."*

**End of Lesson 69**

---
