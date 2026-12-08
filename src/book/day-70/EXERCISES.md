These exercises practise the two skills of this lesson: reading a log to find out what kind of trouble a run is in, and deciding how much an evaluation result really tells you. The two coding exercises have you diagnose faulty runs with instruments you build yourself.

## Exercise 1: A slow drift at step 80,000

A large run has been healthy for 80,000 steps. Its schedule holds the learning rate flat at its peak for a long stretch, and it is in that stretch now. Over the next 2,000 steps the log shows this. The training loss and the validation loss both creep upward, together, by a small amount. The gradient norm (logged before clipping) has doubled, and the clipping limit, which used to be hit on about one step in fifty, is now hit on most steps. The update-to-weight ratio is rising steadily. The learning rate column is flat, as planned. Tokens per second are unchanged. Is this a data fault, an optimisation instability or a systems problem? What would you do now, and what would you not do?

<details>
<summary>Show answer</summary>

**It is an optimisation instability in its early stage.** Go through the signals as the lesson did.

*   Not a systems problem: throughput is unchanged, and a systems problem does not move the loss.
*   Not a data fault: a data fault makes the training loss jump at once on particular batches, with the validation loss following late. Here nothing jumped. Both losses are drifting together over thousands of steps, and the gradient norm and update-to-weight ratio have been moving for longer than the loss has. The diagnostics lead and the loss follows.
*   The clipping statistic is the strongest evidence. A limit that is hit on most steps is no longer a safety belt (lesson 68): the run now depends on clipping to hold every step back, which means the unclipped steps would be too large for where the model currently is. The learning rate is as planned, but the plan has become too aggressive for this region of training.

**What to do.** The loss has risen only slightly, so there is time to act before a spike or a divergence, and acting now is cheap.

1.  Find a checkpoint from before the gradient norm began to climb, not merely before the loss did.
2.  Restart from it with a gentler setting: a lower learning rate, or the decay brought forward. Record what was changed and why, so that the run remains an experiment someone else can understand.
3.  Look at the gradient norm and update-to-weight ratio per layer in the unhealthy stretch. An instability usually starts in one place, and knowing where tells you whether the fix should be general or specific.
4.  Keep watching the same signals after the restart. Success means the gradient norm returns to its old level and clipping becomes rare again, not just that the loss falls.

**What not to do.** Do not skip batches: there is no bad batch to skip, and skipping would only delay the same drift. Do not carry on and hope: lesson 68 showed how long one oversized step can damage a run with Adam, and a diverged run costs far more than a rewind of a few thousand steps. And do not tighten the clipping limit as the only response: it would hide the symptom in the log while leaving the cause in place.

</details>

## Exercise 2: "Clearly better"

A team presents its new base model: "Perplexity on our held-out set fell from 12.4 to 9.1, and on a well-known public benchmark we score 96% against the old model's 95%. The new model is clearly better." You then learn three further facts. The new model uses a different tokeniser, with a larger vocabulary, whose tokens are longer on average. The benchmark has about 1,000 questions, has been public for several years, and the best models all score between 94% and 97% on it. The held-out set was drawn at random from the same web crawl as the training data. For each of the two claims, say what is wrong with it as evidence. Then say what evidence would convince you.

<details>
<summary>Show answer</summary>

**The perplexity claim.** Two problems.

*   *The numbers are not comparable.* Perplexity here is per token, and the two models do not use the same tokens. A model with longer tokens makes fewer, harder predictions over the same text, so its per-token perplexity is on a different scale. The lesson's rule was that perplexities can be compared only on the same text split into tokens the same way. The repair is to remove the tokeniser from the measurement: add up the total loss over the text and divide by the number of characters (or bytes), which is the same for both models.
*   *The held-out set may not be held out.* A random sample of the same crawl shares near-duplicates with the training data: the same article on two sites, boilerplate, quoted passages. A model can score well on those from memory. This flatters both models, and it flatters more the one that has memorised more. A set that has been deduplicated against the training data, or text written after the crawl, is a fairer test.

**The benchmark claim.** Also two problems.

*   *Saturation.* All strong models sit between 94% and 97%, so the benchmark has stopped separating them. One point on 1,000 questions is ten questions. The uncertainty of a score near 95% on 1,000 questions is about `sqrt(0.95 x 0.05 / 1000)`, roughly 0.7 points, for each model, so a gap of one point between two models is well within what chance produces.
*   *Contamination.* A benchmark that has been public for years is discussed, quoted and copied all over the web, and the new model's training data is a web crawl. Some of its 96% may be recall (lesson 61). The old model, trained on an older crawl, may have seen less of it, which could by itself explain a one-point gain.

**What would convince me.** No single number, but several kinds of evidence pointing the same way: loss per character on the same, deduplicated, recent text for both models; several benchmarks, including at least one that is new or private, with the uncertainty reported; few-shot probes written fresh for the purpose, so that they cannot have been in any training set; and samples from both models on the same fixed prompts, read side by side by people who do not know which is which. If the new model is better on all of these, it is better. If it is better only on the two numbers in the announcement, the announcement was measuring the tokeniser and the crawl.

</details>

## Exercise 3: Three runs, one healthy

Open the "Run it" tab and pick `exercise_3_three_runs.py` from the file list. It trains the lesson's model three times: run A is healthy and runs B and C each have a fault in the run itself, not in the data. The starter logs only the training loss, which shows that B and C are worse but not why. Complete the three TODOs so that the log also holds the gradient norm before clipping, the update-to-weight ratio and the learning rate actually used. You are done when four tables are printed and you have named the fault in each run from the tables alone; only then read `fault_in_run` to check. One thing to look for: at which step does each column first show that run B is in trouble?

<details>
<summary>Show answer</summary>

```python
"""
Lesson 70, Exercise 3: Three runs, one healthy

Three training runs of the lesson's small model. One is healthy. In the other
two something is wrong with the run (not with the data). From the training
loss alone, which is all this script logs so far, you can see THAT two runs
are worse. You cannot see WHY.

Your job is to add the lesson's diagnostics to the log and name the fault in
each run before you read the code of `fault_in_run`.

This is the completed version.
"""
import numpy as np

# --- The lesson's data stream and model, in compact form ----------------------------
SUBJECTS = ["the explorer", "the guide", "a traveller", "the old mapmaker"]
VERBS = ["crossed", "followed", "mapped", "left", "found"]
OBJECTS = ["the river", "the high pass", "a quiet valley", "the ridge", "the long road"]
ENDINGS = ["at dawn", "before the rain", "in the morning", "without a word", "by night"]


def make_text(n_sentences, seed):
    r = np.random.default_rng(seed)
    return " ".join(f"{r.choice(SUBJECTS)} {r.choice(VERBS)} {r.choice(OBJECTS)} {r.choice(ENDINGS)}."
                    for _ in range(n_sentences))


train_text, val_text = make_text(700, seed=0), make_text(16, seed=1)
chars = sorted(set(train_text))
V, CONTEXT, BATCH, STEPS = len(chars), 3, 64, 400


def windows(text):
    ids = np.array([chars.index(c) for c in text])
    X = np.stack([ids[i:len(ids) - CONTEXT + i] for i in range(CONTEXT)], axis=1)
    return X, ids[CONTEXT:]


X_train, y_train = windows(train_text)
X_val, y_val = windows(val_text)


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


def norm(arrays):
    """Length of several arrays taken together as one long vector."""
    return float(np.sqrt(sum((a ** 2).sum() for a in arrays.values())))


def scheduled_learning_rate(step, max_lr=0.01, min_lr=0.001, warmup=30):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + np.cos(np.pi * (step - warmup) / (STEPS - warmup)))


def new_weights(seed=1):
    r = np.random.default_rng(seed)
    return {"E": r.normal(0, 0.3, (V, 8)), "W1": r.normal(0, 0.2, (CONTEXT * 8, 48)),
            "b1": np.zeros(48), "W2": r.normal(0, 0.2, (48, V)), "b2": np.zeros(V)}


def adamw_update(w, g, m, v, t, lr):
    for k in w:
        m[k] = 0.9 * m[k] + 0.1 * g[k]
        v[k] = 0.99 * v[k] + 0.01 * g[k] ** 2
        if w[k].ndim >= 2:
            w[k] *= 1 - lr * 0.1
        w[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.99 ** t)) + 1e-8)


def fault_in_run(name, step, lr):
    """Returns the learning rate actually used. Read this only after your diagnosis."""
    if name == "B" and step >= 150:
        return 1.0
    if name == "C":
        return lr / 50
    return lr


def train(name):
    """Train one run; return its log, one tuple per step."""
    w = new_weights()
    m = {k: np.zeros_like(a) for k, a in w.items()}
    v = {k: np.zeros_like(a) for k, a in w.items()}
    log = []
    for step in range(STEPS):
        rows = np.arange(BATCH * step, BATCH * step + BATCH)
        loss, g = loss_and_gradient(w, X_train[rows], y_train[rows])
        grad_norm = norm(g)                              # before clipping
        scale = min(1.0, 1.0 / grad_norm)                # clip at a global norm of 1.0
        g = {k: a * scale for k, a in g.items()}
        lr = fault_in_run(name, step, scheduled_learning_rate(step))
        before = {k: a.copy() for k, a in w.items()}
        adamw_update(w, g, m, v, step + 1, lr)
        update_ratio = norm({k: w[k] - before[k] for k in w}) / norm(before)
        log.append((step + 1, loss, grad_norm, update_ratio, lr))
    return log


logs = {name: train(name) for name in ["A", "B", "C"]}
shown = [1, 50, 100, 149, 151, 155, 200, 300, 400]
titles = ["training loss", "gradient norm (before clipping)", "update-to-weight ratio", "learning rate used"]
for column, title in enumerate(titles, start=1):
    print(f"\n{title}")
    print(f"   {'step':<6}" + "".join(f"{s:>9}" for s in shown))
    for name, log in logs.items():
        print(f"   run {name} " + "".join(f"{log[s - 1][column]:>9.4f}" for s in shown))
```

```text

training loss
   step          1       50      100      149      151      155      200      300      400
   run A    3.3014   1.8610   1.0103   0.8183   0.8206   0.7992   0.6064   0.4813   0.3652
   run B    3.3014   1.8610   1.0103   0.8183   0.8206   5.4377   7.9065   3.1903   5.9362
   run C    3.3014   3.1809   3.1168   3.1108   2.9338   3.0881   2.8923   2.9801   2.9056

gradient norm (before clipping)
   step          1       50      100      149      151      155      200      300      400
   run A    0.5236   0.5688   0.6118   0.5303   0.6714   0.5957   0.6702   0.6405   0.4418
   run B    0.5236   0.5688   0.6118   0.5303   0.6714   1.7275   2.7217   2.0493   2.4154
   run C    0.5236   0.5368   0.5695   0.4756   0.5910   0.4989   0.6014   0.5179   0.5033

update-to-weight ratio
   step          1       50      100      149      151      155      200      300      400
   run A    0.0016   0.0145   0.0079   0.0057   0.0050   0.0058   0.0033   0.0013   0.0006
   run B    0.0016   0.0145   0.0079   0.0057   0.6355   0.3039   0.1025   0.0949   0.0767
   run C    0.0000   0.0006   0.0005   0.0005   0.0005   0.0004   0.0004   0.0001   0.0001

learning rate used
   step          1       50      100      149      151      155      200      300      400
   run A    0.0003   0.0099   0.0092   0.0079   0.0079   0.0077   0.0061   0.0026   0.0010
   run B    0.0003   0.0099   0.0092   0.0079   1.0000   1.0000   1.0000   1.0000   1.0000
   run C    0.0000   0.0002   0.0002   0.0002   0.0002   0.0002   0.0001   0.0001   0.0000
```

**Run B: the learning rate jumped, and the run diverged.** From step 151 the learning rate actually used is 1.0, more than a hundred times the scheduled value. The loss jumps above 5 and then swings between about 3 and 8, around or above the `log(26) = 3.26` that uniform guessing would score. That is divergence, not a spike. (The exact values after the jump may differ on your machine: once a run has diverged, the smallest rounding difference is amplified.) Now the order of events. At step 151 the training loss is still 0.8206, identical to run A, because the loss is computed before the update. The update-to-weight ratio at that same step is 0.64: one step changed the weights by nearly two thirds of their own length, where a healthy step changes them by half a percent. The ratio showed the fault one step before the loss could. The gradient norm reacts a few steps later still. In a real run the cause would be something like a schedule restarted at the wrong step after a resume (lesson 68), and the learning-rate column is the first place to look.

**Run C: the learning rate is fifty times too small, and the run is on a plateau.** Its loss falls from 3.30 to about 2.9 in 400 steps and looks smooth and calm. The gradient norm is ordinary, about 0.5, so the model is being told clearly where to go. The update-to-weight ratio says it is not going: it is never above 0.0006 in the table, where run A shows 0.0145. A plateau with normal gradients and a tiny update ratio is a model that is barely moving.

The two faults look nothing alike in the loss, and each is settled by one column of the diagnostics. Notice also that run C is the more dangerous in practice. Run B announces itself. Run C would simply be reported as "a model that did not learn much", and weeks of compute would be spent on it.

</details>

## Exercise 4: The layer that is not learning

Open the "Run it" tab and pick `exercise_4_layer_not_learning.py` from the file list. It extends exercise 3. Run D trains, its loss falls, and its run-wide gradient norm and update-to-weight ratio look ordinary, yet it finishes far behind the healthy run. The fault is in one part of the model, and a run-wide number averages it away. Complete the two TODOs: record the gradient norm and update-to-weight ratio separately for each of the five arrays (`E`, `W1`, `b1`, `W2`, `b2`), and print their averages over steps 100 to 200 for both runs. You are done when your table makes one array stand out, and you can say what has happened to it before reading `hidden_fault`.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 70, Exercise 4: The layer that is not learning

Exercise 3 found faults that show in the run-wide diagnostics. This one does
not. Run D trains, its loss falls, its gradient norm and update-to-weight
ratio look ordinary. It simply ends up worse than the healthy run.

The fault is in ONE part of the model, and a run-wide number averages it away.
Your job is to compute the diagnostics per array (E, W1, b1, W2, b2) and find it.

This is the completed version.
"""
import numpy as np

# --- The lesson's data stream and model, in compact form ----------------------------
SUBJECTS = ["the explorer", "the guide", "a traveller", "the old mapmaker"]
VERBS = ["crossed", "followed", "mapped", "left", "found"]
OBJECTS = ["the river", "the high pass", "a quiet valley", "the ridge", "the long road"]
ENDINGS = ["at dawn", "before the rain", "in the morning", "without a word", "by night"]


def make_text(n_sentences, seed):
    r = np.random.default_rng(seed)
    return " ".join(f"{r.choice(SUBJECTS)} {r.choice(VERBS)} {r.choice(OBJECTS)} {r.choice(ENDINGS)}."
                    for _ in range(n_sentences))


train_text, val_text = make_text(700, seed=0), make_text(16, seed=1)
chars = sorted(set(train_text))
V, CONTEXT, BATCH, STEPS = len(chars), 3, 64, 400


def windows(text):
    ids = np.array([chars.index(c) for c in text])
    X = np.stack([ids[i:len(ids) - CONTEXT + i] for i in range(CONTEXT)], axis=1)
    return X, ids[CONTEXT:]


X_train, y_train = windows(train_text)
X_val, y_val = windows(val_text)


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


def norm(arrays):
    """Length of several arrays taken together as one long vector."""
    return float(np.sqrt(sum((a ** 2).sum() for a in arrays.values())))


def scheduled_learning_rate(step, max_lr=0.01, min_lr=0.001, warmup=30):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + np.cos(np.pi * (step - warmup) / (STEPS - warmup)))


def new_weights(seed=1):
    r = np.random.default_rng(seed)
    return {"E": r.normal(0, 0.3, (V, 8)), "W1": r.normal(0, 0.2, (CONTEXT * 8, 48)),
            "b1": np.zeros(48), "W2": r.normal(0, 0.2, (48, V)), "b2": np.zeros(V)}


def adamw_update(w, g, m, v, t, lr):
    for k in w:
        m[k] = 0.9 * m[k] + 0.1 * g[k]
        v[k] = 0.99 * v[k] + 0.01 * g[k] ** 2
        if w[k].ndim >= 2:
            w[k] *= 1 - lr * 0.1
        w[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.99 ** t)) + 1e-8)


def train(name):
    """Train one run. Returns (log of run-wide numbers, per-array numbers, final held-out loss)."""
    w = new_weights()
    m = {k: np.zeros_like(a) for k, a in w.items()}
    v = {k: np.zeros_like(a) for k, a in w.items()}
    log = []
    per_array = {k: [] for k in w}               # for each array: a list of (gradient norm, update ratio)
    for step in range(STEPS):
        rows = np.arange(BATCH * step, BATCH * step + BATCH)
        loss, g = loss_and_gradient(w, X_train[rows], y_train[rows])
        if name == "D":
            g = hidden_fault(g)
        grad_norm = norm(g)
        g = {k: a * min(1.0, 1.0 / grad_norm) for k, a in g.items()}
        before = {k: a.copy() for k, a in w.items()}
        adamw_update(w, g, m, v, step + 1, scheduled_learning_rate(step))
        log.append((step + 1, loss, grad_norm, norm({k: w[k] - before[k] for k in w}) / norm(before)))
        for k in w:
            per_array[k].append((np.linalg.norm(g[k]),
                                 np.linalg.norm(w[k] - before[k]) / (np.linalg.norm(before[k]) + 1e-12)))
    return log, per_array, loss_and_gradient(w, X_val, y_val, want_gradient=False)[0]


def hidden_fault(g):
    """Read this only after your diagnosis."""
    g["E"] = np.zeros_like(g["E"])
    return g


runs = {name: train(name) for name in ["healthy", "D"]}
shown = [50, 100, 200, 300, 400]
for column, title in [(1, "training loss"), (2, "gradient norm"), (3, "update-to-weight ratio")]:
    print(f"\n{title} (whole model)")
    print(f"   {'step':<10}" + "".join(f"{s:>9}" for s in shown))
    for name, (log, _, _) in runs.items():
        print(f"   {name:<10}" + "".join(f"{log[s - 1][column]:>9.4f}" for s in shown))
print("\nfinal loss on held-out text: " + ", ".join(f"{name} {final:.3f}" for name, (_, _, final) in runs.items()))

print("\nper array, averaged over steps 100 to 200")
print(f"   {'':<8}{'gradient norm':>24}{'update-to-weight ratio':>30}")
print(f"   {'array':<8}{'healthy':>12}{'D':>12}{'healthy':>18}{'D':>12}")
for k in ["E", "W1", "b1", "W2", "b2"]:
    healthy = np.array(runs["healthy"][1][k][100:200]).mean(axis=0)
    faulty = np.array(runs["D"][1][k][100:200]).mean(axis=0)
    print(f"   {k:<8}{healthy[0]:>12.4f}{faulty[0]:>12.4f}{healthy[1]:>18.5f}{faulty[1]:>12.5f}")
```

```text

training loss (whole model)
   step             50      100      200      300      400
   healthy      1.8610   1.0103   0.6064   0.4813   0.3652
   D            2.0019   1.4430   1.0963   1.2276   1.0045

gradient norm (whole model)
   step             50      100      200      300      400
   healthy      0.5688   0.6118   0.6702   0.6405   0.4418
   D            0.3847   0.4037   0.4304   0.5103   0.3592

update-to-weight ratio (whole model)
   step             50      100      200      300      400
   healthy      0.0145   0.0079   0.0033   0.0013   0.0006
   D            0.0144   0.0072   0.0034   0.0013   0.0006

final loss on held-out text: healthy 0.419, D 1.179

per array, averaged over steps 100 to 200
                      gradient norm        update-to-weight ratio
   array        healthy           D           healthy           D
   E             0.3521      0.0000           0.00449     0.00078
   W1            0.2804      0.2136           0.00589     0.00542
   b1            0.1170      0.1802           0.00753     0.00855
   W2            0.2786      0.2285           0.00535     0.00516
   b2            0.0660      0.0784           0.00639     0.00649
```

Look first at what the run-wide numbers could not show. The update-to-weight ratio of run D is almost identical to the healthy run at every step shown (0.0144 against 0.0145, 0.0072 against 0.0079, then the same). Its gradient norm is a little lower, not alarmingly. Nothing in those two rows would make anyone stop the run. Yet its final loss is 1.179 against 0.419.

The per-array table finds it at once. The gradient reaching the embedding table `E` is exactly zero, and its update-to-weight ratio is 0.00078 where the healthy run has 0.00449. The embeddings are receiving no learning signal at all. They are not even standing still: the small remaining movement is weight decay, which shrinks them a little at every step. The four other arrays are learning normally, and doing what they can with random, slowly fading embeddings, which is why the loss falls at all.

In a real model this is what a part left frozen by mistake looks like, or a part cut off from the gradient by a coding error. The model still trains, the loss still goes down, and the result is quietly much worse than it should be. A gradient norm of exactly zero for any trainable array is never normal. Large runs log these numbers for every layer for this reason.

</details>
