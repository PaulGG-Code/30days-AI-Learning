These exercises practise running the loop, not reciting it: adapting a published recipe to a smaller machine, diagnosing a resumed run from its log, hunting three real bugs in an accumulation loop, and measuring how batch size and learning rate depend on each other.

## Exercise 1: A recipe for a bigger machine

A published recipe trains a transformer with a batch of 512 sequences, AdamW, a peak learning rate of 0.0006, 2,000 warmup steps, 100,000 steps in total and clipping at a global norm of 1.0. Your accelerator runs out of memory above 64 sequences. A colleague suggests: "Use a batch of 64 and leave everything else alone." Say what is wrong with that, write down the plan you would use instead (what changes and what must not), and name one thing your plan costs.

<details>
<summary>Show answer</summary>

**What is wrong with "batch 64, everything else alone".** The run would take 100,000 steps of 64 sequences: one eighth of the data the recipe trains on. And every gradient would be noisier (about the square root of 8, nearly 3 times) than the ones the learning rate of 0.0006 was tuned for. It is a different and worse experiment, not a smaller copy of the same one. Running 800,000 steps of 64 instead restores the amount of data but still pairs a noisy gradient with a learning rate and schedule chosen for a quiet one; it might work, but it would need its own tuning.

**The plan: gradient accumulation with 8 micro-batches of 64.**

*   Each update still uses 512 sequences, so the gradient is the one the recipe expects.
*   Unchanged, and all counted in **updates**, not micro-batches: the peak learning rate 0.0006, 2,000 warmup steps, 100,000 total steps.
*   Divide each micro-batch's contribution by 8 (average, do not sum).
*   Clip once per update, at 1.0, on the accumulated gradient. With mixed precision, remove the loss scale first.
*   Log, evaluate and checkpoint on the update count as well. A checkpoint should be taken between updates, never in the middle of an accumulation.

**The cost.** Time. The run now needs 800,000 forward and backward passes, each on 64 sequences, so every update takes about eight times as long as it would on a machine that fits 512 at once. Accumulation trades memory for time and gives nothing back in speed.

One caveat: accumulation reproduces the big batch exactly only when each example's gradient does not depend on the other examples in its batch. That is true of a transformer with layer normalisation. It is not true of a network with batch normalisation, whose statistics would be computed over 64 examples instead of 512.

</details>

## Exercise 2: Three resumed runs

Three long training runs were each interrupted and resumed from a checkpoint. Each team saved "a checkpoint", but not the same things. From the log after the restart, say what each checkpoint most likely left out, and why that produces the symptom.

*   **Run A.** The logged learning rate, which had been falling gently, is almost zero just after the restart and then climbs steeply for a few thousand steps. The loss stalls and then lurches.
*   **Run B.** The logged learning rate continues exactly where it left off. The loss jumps up in the first steps after the restart and takes a few hundred steps to return to its old trend.
*   **Run C.** Learning rate and loss both continue smoothly. But for a while after the restart the training loss runs slightly below its previous trend, while the validation loss does not move with it.

<details>
<summary>Show answer</summary>

**Run A: the step number.** The schedule is a function of the step. A run that restarts with `step = 0` re-enters warmup: the learning rate drops to almost nothing (the stall) and then climbs back to the peak, which is far higher than the decayed value the half-trained model was using (the lurch). The weights were restored; the run's place on the schedule was not.

**Run B: the optimiser state.** The schedule is right, so the step was saved. But Adam's running averages restarted from zero. For the first steps the averages are built from one or two gradients, so the steps are large and poorly aimed, taken at a learning rate with no warmup to soften them. This is the "weights and step only" row of the lesson's table, where the resumed run was behind ten steps later. With a mixed-precision run, a loss scale that was not saved can add to the disturbance.

**Run C: the data position (or the random state that decides the data order).** Nothing is wrong with the optimisation, so weights, optimiser and step were all restored. The training loss is low because the run has gone back to the beginning of its data and is being shown examples it has already trained on, which it predicts a little better than new ones. The validation loss, measured on text it has never trained on, does not share the improvement. That gap is the sign. The damage is quiet: part of the data is used twice and the part that should have come next may never be used at all.

The lesson's test catches all three before they cost anything: on a short run, compare a resumed run with an uninterrupted one. If the weights are not identical, something that matters is missing from the checkpoint.

</details>

## Exercise 3: Three mistakes in an accumulation loop

Open the "Run it" tab and pick `exercise_3_accumulation_bugs.py` from the file list. `train_big_batch` trains the lesson's model with batches of 64. `train_accumulated` is meant to do exactly the same training with four micro-batches of 16, on the same windows in the same order, but it contains three of the lesson's common mistakes. As it stands the script reports that the weights of the two runs differ by about 0.3. Find and fix the three mistakes. You are done when the script prints "The runs match." (a difference below `1e-10`). Before you fix anything, look at the two validation losses the starter prints, and ask yourself whether you would have noticed the bugs from the loss alone.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 68, Exercise 3: Find the three mistakes in an accumulation loop

`train_big_batch` trains the lesson's small model with batches of 64 windows.
`train_accumulated` is meant to do EXACTLY the same training with four
micro-batches of 16, for a machine that cannot hold 64 at once. It sees the
same windows in the same order, so the two runs should end with the same
weights. They do not: the accumulation loop contains three common mistakes.

This is the corrected version.
"""
import numpy as np

# --- The lesson's data and model, in compact form ------------------------------------
word_rng = np.random.default_rng(0)
SUBJECTS = ["the explorer", "the guide", "a traveller", "the old mapmaker"]
VERBS = ["crossed", "followed", "mapped", "left", "found"]
OBJECTS = ["the river", "the high pass", "a quiet valley", "the ridge", "the long road"]
ENDINGS = ["at dawn", "before the rain", "in the morning", "without a word", "by night"]
text = " ".join(f"{word_rng.choice(SUBJECTS)} {word_rng.choice(VERBS)} {word_rng.choice(OBJECTS)} "
                f"{word_rng.choice(ENDINGS)}." for _ in range(160))
chars = sorted(set(text))
V, CONTEXT = len(chars), 3
ids = np.array([chars.index(c) for c in text])


def windows(token_ids):
    X = np.stack([token_ids[i:len(token_ids) - CONTEXT + i] for i in range(CONTEXT)], axis=1)
    return X, token_ids[CONTEXT:]


split = int(0.9 * len(ids))
X_train, y_train = windows(ids[:split])
X_val, y_val = windows(ids[split:])


def new_weights(seed=1, emb=8, hidden=48):
    r = np.random.default_rng(seed)
    return {"E": r.normal(0, 0.3, (V, emb)), "W1": r.normal(0, 0.2, (CONTEXT * emb, hidden)),
            "b1": np.zeros(hidden), "W2": r.normal(0, 0.2, (hidden, V)), "b2": np.zeros(V)}


def loss_and_gradient(w, X, y, want_gradient=True):
    n = len(y)
    x = w["E"][X].reshape(n, -1)
    h = np.tanh(x @ w["W1"] + w["b1"])
    logits = h @ w["W2"] + w["b2"]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    loss = -np.log(p[np.arange(n), y]).mean()
    if not want_gradient:
        return loss, None
    d_logits = p.copy()
    d_logits[np.arange(n), y] -= 1
    d_logits /= n
    d_h = (d_logits @ w["W2"].T) * (1 - h ** 2)
    g = {"W2": h.T @ d_logits, "b2": d_logits.sum(axis=0), "W1": x.T @ d_h, "b1": d_h.sum(axis=0)}
    g["E"] = np.zeros_like(w["E"])
    np.add.at(g["E"], X, (d_h @ w["W1"].T).reshape(n, CONTEXT, -1))
    return loss, g


def clip_by_global_norm(g, max_norm):
    norm = float(np.sqrt(sum((a ** 2).sum() for a in g.values())))
    scale = min(1.0, max_norm / (norm + 1e-12))
    return {k: a * scale for k, a in g.items()}


def learning_rate_at(step, total_steps, max_lr, warmup_steps):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return 0.1 * max_lr + 0.5 * 0.9 * max_lr * (1 + np.cos(np.pi * progress))


def adamw_update(w, g, opt, lr, weight_decay=0.1, b1=0.9, b2=0.99, eps=1e-8):
    opt["t"] += 1
    for k in w:
        opt["m"][k] = b1 * opt["m"][k] + (1 - b1) * g[k]
        opt["v"][k] = b2 * opt["v"][k] + (1 - b2) * g[k] ** 2
        m_hat = opt["m"][k] / (1 - b1 ** opt["t"])
        v_hat = opt["v"][k] / (1 - b2 ** opt["t"])
        if w[k].ndim >= 2:
            w[k] *= 1 - lr * weight_decay
        w[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)


def new_optimiser(w):
    return {"m": {k: np.zeros_like(a) for k, a in w.items()},
            "v": {k: np.zeros_like(a) for k, a in w.items()}, "t": 0}


def validation_loss(w):
    return loss_and_gradient(w, X_val, y_val, want_gradient=False)[0]


STEPS, MAX_LR, WARMUP, MAX_NORM = 80, 0.02, 10, 0.5
order = np.random.default_rng(7).permutation(len(y_train))     # the same data order for both


def train_big_batch():
    w = new_weights()
    opt = new_optimiser(w)
    for step in range(STEPS):
        rows = order[64 * step:64 * step + 64]
        _, g = loss_and_gradient(w, X_train[rows], y_train[rows])
        g = clip_by_global_norm(g, MAX_NORM)
        adamw_update(w, g, opt, learning_rate_at(step, STEPS, MAX_LR, WARMUP))
    return w


def train_accumulated(accumulate=4, micro_batch=16):
    w = new_weights()
    opt = new_optimiser(w)
    for step in range(STEPS):
        g_sum = {k: np.zeros_like(a) for k, a in w.items()}
        for i in range(accumulate):
            start = 64 * step + micro_batch * i
            rows = order[start:start + micro_batch]
            _, g = loss_and_gradient(w, X_train[rows], y_train[rows])
            for k in g_sum:
                g_sum[k] += g[k] / accumulate            # fix 1: average, do not sum
        g_sum = clip_by_global_norm(g_sum, MAX_NORM)     # fix 2: clip the accumulated gradient
        # fix 3: the schedule counts optimiser updates, not micro-batches
        adamw_update(w, g_sum, opt, learning_rate_at(step, STEPS, MAX_LR, WARMUP))
    return w


big = train_big_batch()
accumulated = train_accumulated()
difference = max(float(np.abs(big[k] - accumulated[k]).max()) for k in big)
print(f"one batch of 64 per step       : validation loss {validation_loss(big):.4f}")
print(f"four accumulated batches of 16 : validation loss {validation_loss(accumulated):.4f}")
print(f"largest difference between the two sets of weights: {difference:.1e}")
print("The runs match." if difference < 1e-10 else "The runs do NOT match yet.")
```

```text
one batch of 64 per step       : validation loss 1.1433
four accumulated batches of 16 : validation loss 1.1433
largest difference between the two sets of weights: 4.4e-16
The runs match.
```

The three fixes: divide each micro-batch gradient by the number of micro-batches; clip once, after accumulating, instead of clipping each micro-batch; and give the schedule the number of updates, not the number of micro-batches. The remaining difference of `4.4e-16` is rounding: the same numbers were added in a different order.

Now the uncomfortable part. The broken loop finished with a validation loss of 1.1586 against 1.1433 for the correct one. A difference of one percent in a loss would not make anyone suspicious, although the learning-rate schedule was running four times too fast and the gradient was four times too large. Adam hides the second fault almost completely, because it divides each step by the typical size of the gradient. Bugs of this kind do not announce themselves in the curve. The way to find them is the way this exercise is built: compare against a run that is known to be right and demand that the weights agree.

</details>

## Exercise 4: The same data, three batch sizes

Open the "Run it" tab and pick `exercise_4_batch_size_and_learning_rate.py` from the file list. It extends the lesson's loop into an experiment: three batch sizes (16, 64 and 256), each given the same 6,400 training windows, so 400, 100 and 25 steps. The starter tries a single learning rate and one seed, and large batches look hopeless. Complete the TODOs: sweep seven learning rates, average over two seeds, and print each batch size's best learning rate. You are done when you have a table of 3 by 7 losses and can answer from it: does the best learning rate grow with the batch size, does it grow in proportion, and can the largest batch match the others?

<details>
<summary>Show answer</summary>

```python
"""
Lesson 68, Exercise 4: The same data, three batch sizes

The lesson said that batch size and learning rate are linked. Here you measure
it. Every run below sees the same amount of data, 6,400 training windows:

    batch 16  x 400 steps      batch 64  x 100 steps      batch 256 x 25 steps

A bigger batch gives a less noisy gradient but leaves fewer steps. The question
is what learning rate each batch size needs, and whether the bigger batches
can keep up.

This is the completed version.
"""
import numpy as np

# --- The lesson's data and model, in compact form ------------------------------------
word_rng = np.random.default_rng(0)
SUBJECTS = ["the explorer", "the guide", "a traveller", "the old mapmaker"]
VERBS = ["crossed", "followed", "mapped", "left", "found"]
OBJECTS = ["the river", "the high pass", "a quiet valley", "the ridge", "the long road"]
ENDINGS = ["at dawn", "before the rain", "in the morning", "without a word", "by night"]
text = " ".join(f"{word_rng.choice(SUBJECTS)} {word_rng.choice(VERBS)} {word_rng.choice(OBJECTS)} "
                f"{word_rng.choice(ENDINGS)}." for _ in range(160))
chars = sorted(set(text))
V, CONTEXT = len(chars), 3
ids = np.array([chars.index(c) for c in text])


def windows(token_ids):
    X = np.stack([token_ids[i:len(token_ids) - CONTEXT + i] for i in range(CONTEXT)], axis=1)
    return X, token_ids[CONTEXT:]


split = int(0.9 * len(ids))
X_train, y_train = windows(ids[:split])
X_val, y_val = windows(ids[split:])


def new_weights(seed=1, emb=8, hidden=48):
    r = np.random.default_rng(seed)
    return {"E": r.normal(0, 0.3, (V, emb)), "W1": r.normal(0, 0.2, (CONTEXT * emb, hidden)),
            "b1": np.zeros(hidden), "W2": r.normal(0, 0.2, (hidden, V)), "b2": np.zeros(V)}


def loss_and_gradient(w, X, y, want_gradient=True):
    n = len(y)
    x = w["E"][X].reshape(n, -1)
    h = np.tanh(x @ w["W1"] + w["b1"])
    logits = h @ w["W2"] + w["b2"]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    loss = -np.log(p[np.arange(n), y]).mean()
    if not want_gradient:
        return loss, None
    d_logits = p.copy()
    d_logits[np.arange(n), y] -= 1
    d_logits /= n
    d_h = (d_logits @ w["W2"].T) * (1 - h ** 2)
    g = {"W2": h.T @ d_logits, "b2": d_logits.sum(axis=0), "W1": x.T @ d_h, "b1": d_h.sum(axis=0)}
    g["E"] = np.zeros_like(w["E"])
    np.add.at(g["E"], X, (d_h @ w["W1"].T).reshape(n, CONTEXT, -1))
    return loss, g


def clip_by_global_norm(g, max_norm):
    norm = float(np.sqrt(sum((a ** 2).sum() for a in g.values())))
    scale = min(1.0, max_norm / (norm + 1e-12))
    return {k: a * scale for k, a in g.items()}


def learning_rate_at(step, total_steps, max_lr, warmup_steps):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return 0.1 * max_lr + 0.5 * 0.9 * max_lr * (1 + np.cos(np.pi * progress))


def adamw_update(w, g, opt, lr, weight_decay=0.1, b1=0.9, b2=0.99, eps=1e-8):
    opt["t"] += 1
    for k in w:
        opt["m"][k] = b1 * opt["m"][k] + (1 - b1) * g[k]
        opt["v"][k] = b2 * opt["v"][k] + (1 - b2) * g[k] ** 2
        m_hat = opt["m"][k] / (1 - b1 ** opt["t"])
        v_hat = opt["v"][k] / (1 - b2 ** opt["t"])
        if w[k].ndim >= 2:
            w[k] *= 1 - lr * weight_decay
        w[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)


def new_optimiser(w):
    return {"m": {k: np.zeros_like(a) for k, a in w.items()},
            "v": {k: np.zeros_like(a) for k, a in w.items()}, "t": 0}


def validation_loss(w):
    return loss_and_gradient(w, X_val, y_val, want_gradient=False)[0]


WINDOWS_PER_RUN = 6400


def train(batch, max_lr, seed):
    """Train on 6,400 windows in batches of `batch`; return the final validation loss."""
    steps = WINDOWS_PER_RUN // batch
    w = new_weights(seed)
    opt = new_optimiser(w)
    rng = np.random.default_rng(seed + 100)
    for step in range(steps):
        rows = rng.integers(0, len(y_train), batch)
        _, g = loss_and_gradient(w, X_train[rows], y_train[rows])
        g = clip_by_global_norm(g, 1.0)
        adamw_update(w, g, opt, learning_rate_at(step, steps, max_lr, max(2, steps // 13)))
    return validation_loss(w)


BATCHES = [16, 64, 256]
LEARNING_RATES = [0.006, 0.012, 0.024, 0.048, 0.096, 0.192, 0.384]
SEEDS = [1, 2]

results = np.zeros((len(BATCHES), len(LEARNING_RATES)))
for i, batch in enumerate(BATCHES):
    for j, lr in enumerate(LEARNING_RATES):
        results[i, j] = np.mean([train(batch, lr, seed) for seed in SEEDS])

print("Final validation loss (lower is better)")
print(f"{'learning rate':<22}" + "".join(f"{lr:>8}" for lr in LEARNING_RATES))
for i, batch in enumerate(BATCHES):
    print(f"batch {batch:<4} x {WINDOWS_PER_RUN // batch:<4} steps" + "".join(f"{v:>8.3f}" for v in results[i]))

print()
best = results.argmin(axis=1)
for i, batch in enumerate(BATCHES):
    print(f"batch {batch:<4} best learning rate {LEARNING_RATES[best[i]]:<6} loss {results[i, best[i]]:.3f}   "
          f"({LEARNING_RATES[best[i]] / LEARNING_RATES[best[0]]:.0f}x the best rate for batch 16)")
```

```text
Final validation loss (lower is better)
learning rate            0.006   0.012   0.024   0.048   0.096   0.192   0.384
batch 16   x 400  steps   1.147   0.763   0.534   0.446   0.445   0.523   0.782
batch 64   x 100  steps   1.760   1.253   0.821   0.540   0.412   0.383   0.410
batch 256  x 25   steps   2.455   2.037   1.573   1.082   0.737   0.620   0.606

batch 16   best learning rate 0.096  loss 0.445   (1x the best rate for batch 16)
batch 64   best learning rate 0.192  loss 0.383   (2x the best rate for batch 16)
batch 256  best learning rate 0.384  loss 0.606   (4x the best rate for batch 16)
```

Read down any single column on the left and large batches look terrible: at a learning rate of 0.012 the losses are 0.763, 1.253 and 2.037. That comparison is unfair, because the large batches are taking far fewer steps at a rate chosen for many small ones.

Read along the rows instead and the link appears. Each batch size has its own best rate, and it moves to the right as the batch grows: about 0.05 to 0.1 for batch 16 (the two cells are level), 0.192 for batch 64, and 0.384 or more for batch 256, whose best cell is at the edge of the table. The best rate grows with the batch, but here by about 2 times for every 4 times in batch size, more slowly than the linear rule would predict. Do not carry that exact ratio to another model; carry the habit of re-tuning the rate whenever the batch changes.

The last question has two answers. Batch 64 at its best rate (0.383) beats batch 16 at its best (0.445): quieter gradients let it take much longer steps, and 100 of them were enough. Batch 256 does not keep up (0.606): with 25 steps there is not enough room to warm up, travel and settle, whatever the rate. A bigger batch helps until the number of steps becomes the limit. On real hardware the trade is the same, with one more term: a large batch spread over many devices finishes its 25 steps much sooner than a small batch finishes its 400, which is why large runs sit as far towards big batches as the loss allows.

</details>
