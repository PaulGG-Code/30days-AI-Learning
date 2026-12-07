
# Lesson 68: The large-scale training loop: big batches, gradient accumulation, clipping and checkpoints

## From a day walk to an expedition

A day walk forgives almost anything. If our explorer forgets the map, the car park is an hour behind. An expedition of several weeks is different in kind: every habit that did not matter on the day walk (logging the position, rationing, a plan for turning back) is now what decides whether the party arrives.

Lesson 41 trained a small GPT in a few minutes. The loop was six lines: get a batch, run the model, clear the gradients, backpropagate, clip, step. A run that lasts weeks on expensive hardware uses the same six lines, wrapped in habits that the short run could do without. Lesson 67 showed what fits in memory. This lesson builds the loop around that limit, piece by piece, on one small model: a next-character predictor of the kind lesson 39 built (three characters in, one out), trained on synthetic sentences. It is small enough to run in a second and still has every part of the large loop.

## Batch size and the learning rate

A **batch** is the set of examples used for one update. The gradient from a batch is an estimate of the gradient over all the data, and like any average of a sample it is noisy. The noise falls as the batch grows, roughly with the square root of the batch size: four times the examples, half the noise.

Large runs want big batches for a practical reason. An accelerator does its work in parallel, and many accelerators can share one batch (lesson 69), so a big batch is how a big machine is kept busy. But a fixed amount of data cut into bigger batches gives fewer updates. To cover the same ground in fewer steps, each step must be longer, and a less noisy gradient is what makes a longer step safe. So batch size and learning rate move together.

How much? A published rule of thumb for plain gradient descent, the **linear scaling rule**, says: multiply the batch by `k`, multiply the learning rate by `k`, and warm up gradually. It was reported for image models and holds only up to a point. With Adam the best rate usually grows more slowly than the batch. Exercise 4 measures this on our model: with the same 6,400 training windows, batches of 16, 64 and 256 did best at learning rates in the ratio 1 to 2 to 4, and the largest batch, left with only 25 steps, could not catch up at any rate we tried. Two lessons are safe to take away: a learning rate tuned for one batch size is wrong for another, and beyond some size a bigger batch stops paying.

## Gradient accumulation: a big batch in instalments

Suppose the recipe calls for a batch of 64 and memory holds 16. **Gradient accumulation** computes the gradient of four **micro-batches** of 16, one after another, adds them up, and only then updates the weights. Activations for only 16 examples are in memory at any time.

It works because the loss is a mean over examples, and the gradient of a mean is the mean of the gradients. The example checks it:

```text
1. One batch of 64 against four accumulated batches of 16
   gradient norm 0.523584 against 0.523584; largest difference in any entry: 2.8e-17
```

The two gradients agree to the last rounding error. Inside the loop it looks like this:

```python
        for _ in range(accumulate):              # gradient accumulation
            X, y = next_batch(run, micro_batch)
            loss, g = loss_and_gradient(w, X, y)
            if run["step"] == spike_at:          # simulate a fault: a gradient 100x too large
                g = {k: 100 * a for k, a in g.items()}
            loss_sum += loss / accumulate
            for k in g_sum:
                g_sum[k] += g[k] / accumulate    # average, do not sum
```

Accumulation buys memory, not time: four micro-batches take four times as long as one. From here on, a **step** means one update of the weights, however many micro-batches went into it. The schedule, the clipping and the logs all count steps in that sense. (Ignore the `spike_at` lines for a moment.)

## Clipping by global norm

Lesson 41 called gradient clipping a safety belt. Here is the belt itself. The **global norm** is the length of the whole gradient, with every array of every layer treated as one long list of numbers: square everything, add, take the square root. If that length is above a limit, the entire gradient is scaled down to the limit.

```python
def clip_by_global_norm(g, max_norm):
    norm = global_norm(g)
    scale = min(1.0, max_norm / (norm + 1e-12))  # shrink only if too long; keep the direction
    return {k: a * scale for k, a in g.items()}, norm
```

Every array is multiplied by the same number, so the direction of the step is unchanged. Clipping each layer separately would bend it.

To see what the belt is for, the example forces an accident. At step 200 one gradient is multiplied by 100, standing in for the rare unusual batch or numerical fault that produces an enormous gradient in a real run. One run clips at a norm of 1.0, the other does not clip at all.

```text
3. One gradient 100 times too large at step 200 (validation loss around it)
   step                195    200    205    220    260    300    400
   clipped at 1.0     0.66   0.65   0.63   0.61   0.55   0.50   0.47
   not clipped        0.66   0.65   0.72   0.85   0.71   0.64   0.60
   gradient norm at step 200: 53   (median of the logged steps: 0.61)
```

The clipped run does not notice. The unclipped run shows a **loss spike**: the loss climbs for twenty steps and has not recovered two hundred steps later. The shape is worth understanding, because it comes from the optimiser's memory. Adam's running average of gradients keeps pushing in the bad direction for a few tens of steps. Its running average of squared gradients stays inflated for hundreds, and since every step is divided by its square root, all later steps are too small. One bad gradient costs this run the rest of its training.

Two practical notes. Set the limit from the log, not from a tutorial: record the gradient norm at every step and put the limit a little above its usual value (here the median is about 0.6, so 1.0 is reasonable). And a limit that is hit at nearly every step is no longer a safety belt; it is quietly acting as a second, hidden learning rate.

## AdamW, with the decay in the right place

Lesson 41 introduced AdamW and its exercise 4 had you write the update. The detail that matters at scale is where the weight decay goes.

```python
        m_hat = opt["m"][k] / (1 - b1 ** opt["t"])
        v_hat = opt["v"][k] / (1 - b2 ** opt["t"])
        if w[k].ndim >= 2:                       # decay matrices only, and decay the WEIGHT:
            w[k] *= 1 - lr * weight_decay        # it never passes through m or v
        w[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
```

The tempting alternative is to add `weight_decay * w` to the gradient and let Adam handle it. Then the decay is divided by the square root of `v` like everything else, so weights with a history of large gradients are decayed less and weights with small gradients more. That is not what anyone intended. Applying the shrink directly to the weight, outside the averages, decays every weight at the same relative rate. That separation is the "W" in AdamW. By convention only the matrices are decayed, not biases or layer-norm parameters, which is what the `ndim >= 2` test does.

## Warmup, decay, and an average of the weights

The learning rate follows the schedule of lesson 41: a linear **warmup** from near zero to the peak, then a cosine **decay**. Warmup matters more as batches and learning rates grow, because the first steps are taken with random weights and with Adam's averages built from almost no history. Here is the complete loop running: four micro-batches of 16 per step, clipping, AdamW, the schedule, and an evaluation every 50 steps.

```text
2. The full loop: 400 steps of 4 x 16 windows, AdamW, warmup and cosine decay
   step  50  lr 0.0099  train loss 1.997  val loss 1.809  gradient norm 0.51
   step 100  lr 0.0092  train loss 1.345  val loss 1.129  gradient norm 0.71
   step 150  lr 0.0079  train loss 0.794  val loss 0.814  gradient norm 0.57
   step 200  lr 0.0061  train loss 0.529  val loss 0.646  gradient norm 0.53
   step 250  lr 0.0042  train loss 0.537  val loss 0.579  gradient norm 0.47
   step 300  lr 0.0026  train loss 0.490  val loss 0.500  gradient norm 0.60
   step 350  lr 0.0014  train loss 0.372  val loss 0.483  gradient norm 0.51
   step 400  lr 0.0010  train loss 0.329  val loss 0.466  gradient norm 0.40
```

The training loss shown is that of one step's 64 windows, so it jumps about; the validation loss is measured on all the held-out text and is the one to trust.

One more device belongs here. An **exponential moving average (EMA) of the weights** is a second copy of the model, updated after every step as `ema = decay * ema + (1 - decay) * weights` with a decay close to 1. The weights of a model in training jitter from batch to batch; their average is steadier and is sometimes the better model to evaluate and release. It is standard in some fields, such as training the diffusion models of lesson 46, and optional in others. It costs one more copy of the weights, and it is not free of risk: while the weights are still improving quickly, the average lags behind them. We tried it on this lesson's 400-step run: the averaged weights were at best level with the live ones and, with a slow average (a decay of 0.98), clearly behind them, for exactly that reason.

## Checkpoints: saving everything needed to resume

In lesson 41 a checkpoint was the weights, saved when the validation loss was at its best. For a long run a **checkpoint** has a second job: it is the place the run restarts from after a failure. On a job that lasts weeks, failures are expected, not exceptional. For that job the weights are not enough. To continue as if nothing had happened, a checkpoint needs:

*   the **weights**;
*   the **optimiser state**: Adam's two running averages and its step counter;
*   the **step number**, which places the run on the learning-rate schedule;
*   the **state of the random number generator**, so that shuffling (and dropout, in a model that has it) continues the same sequence;
*   the **data position**: which examples have been used and which come next.

In the example all of that lives in one dictionary, so a checkpoint is a deep copy of it:

```python
    return {"weights": w, "opt": {"m": zeros, "v": copy.deepcopy(zeros), "t": 0}, "step": 0,
            "rng": rng, "order": rng.permutation(len(y_train)), "position": 0}
```

The test of a checkpoint is simple and strict. Train one run without interruption. Train another, stop it, throw everything away, restore from the checkpoint, and continue. Compare the weights.

```text
4. Resuming from a checkpoint taken at step 150
                                     val loss at step 160   weights differ at step 400 by
   uninterrupted run                                0.760                         0.0e+00
   complete checkpoint                              0.760                         0.0e+00
   weights and step only                            0.795                         3.0e-01
```

With the complete checkpoint the resumed run is identical to the last bit. The third row is the common mistake: the weights and step were restored, the optimiser and the data order started afresh. Ten steps after resuming, that run is already behind, because Adam has lost its averages and takes its first steps blind, at a learning rate well past warmup. It trains on, but it is now a different run.

## Evaluating without disturbing the run

Evaluation during training must be a pure observation. In the example it reads the weights and nothing else:

```python
def validation_loss(run):
    """Evaluation reads the weights and nothing else: no gradient, no update, and no
    random numbers taken from the training stream."""
    return loss_and_gradient(run["weights"], X_val, y_val, want_gradient=False)[0]
```

That is why, in the table above, the uninterrupted run that was evaluated every 50 steps and the resumed run that was never evaluated end with identical weights. The rules that make this true carry over to any framework: compute no gradients, switch dropout off for the evaluation and back on afterwards, use the same fixed held-out examples every time so that the numbers are comparable, and never draw evaluation data from the random stream that orders the training data.

## The same loop in PyTorch

The second example file, `training_loop_pytorch.py`, is the same loop for a small GPT, with lesson 67's mixed precision added. It does not run in the browser. The core of it is the accumulation loop: each micro-batch's forward pass runs in low precision, `backward()` adds to the stored gradients, and only after the last micro-batch does the loop undo the loss scale, clip, update and clear the gradients. One CPU run printed:

| Step | Learning rate | Training loss | Validation loss | Gradient norm |
| :--- | :--- | :--- | :--- | :--- |
| 50 | 0.00297 | 1.558 | 1.550 | 0.28 |
| 100 | 0.00259 | 0.677 | 0.650 | 0.38 |
| 200 | 0.00113 | 0.258 | 0.242 | 0.25 |
| 300 | 0.00030 | 0.251 | 0.223 | 0.22 |

A second run was stopped at step 120, saved (model, optimiser, loss scaler, step and both random generators), reloaded into a fresh model, and continued. Its largest weight difference from the uninterrupted run was 0.0. The validation loss sits below the training loss here because dropout is on during training and off during evaluation.

## Common mistakes, and how to know it is working

*   **Summing instead of averaging accumulated gradients.** The gradient comes out `k` times too large. With Adam the loss curve can look almost normal, which is why this survives unnoticed; exercise 3 is a hunt for it.
*   **Counting micro-batches as steps.** The schedule then runs `k` times too fast, and the learning rate has decayed away when a fraction of the data has been seen.
*   **Clipping each micro-batch**, or clipping before the loss scale of mixed precision has been removed. Clip once, on the accumulated, unscaled gradient.
*   **A checkpoint that has never been restored.** The only proof that a checkpoint works is a resumed run that matches. Do the comparison above, on a short run, before the long one.

The loop is working when a run with accumulation matches a run with the full batch; when the gradient norm sits below the clipping limit except for rare peaks; when the logged learning rate traces the intended schedule; and when a resumed run cannot be told from an uninterrupted one. When not to reach for all this: on a job that takes minutes, restarting is cheaper than resuming, and accumulation is pointless if the batch you want already fits.

## What changes at scale, and where this leads

Our checkpoint is a copy in memory, because the browser cannot write files. A real one is a set of files that can be far larger than one disk, written under a temporary name and renamed only when complete, so that a crash in the middle of saving cannot destroy the previous good checkpoint. Several are kept, not only the latest. Exact, bit-for-bit resumption is achievable on a CPU; on accelerators some operations do not promise identical rounding from run to run, so the practical standard there is a resumed run whose curves continue smoothly. And the data position of a real run is not an index into one array but a place in a stream of files spread over many machines.

Those many machines are the next subject. Lesson 69 takes this loop and runs it on many workers at once: how a batch is divided between them, why the result is the same update, what the communication costs, and why failure becomes part of the design.

---

*"On a long road the pace matters less than the logbook: know where you are, and you can always start again from there."*

**End of Lesson 68**

---
