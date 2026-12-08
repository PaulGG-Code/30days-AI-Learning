"""
Lesson 70 Example: Watching a training run, and judging the model it produces

The small next-character model of lesson 68 is trained on a STREAM of fresh
synthetic text (every window is seen once, as in a large run). At every step we
log what a real run logs:

    training loss, validation loss, gradient norm, learning rate,
    update-to-weight ratio, tokens per second

Then the same run is repeated with one injected fault: for eight steps the data
stream delivers garbage (a corrupted shard). We look at how the fault appears
in each diagnostic, flag it automatically, and repair it the way large runs
do: go back to a checkpoint and skip the bad batches.

Finally the trained model is evaluated as a "base model": held-out perplexity
against simple baselines, probes with known answers, and a sample to read.
"""
import copy
import time
import numpy as np
import matplotlib.pyplot as plt

# --- Data: a sentence generator, so that fresh text never runs out ------------------
SUBJECTS = ["the explorer", "the guide", "a traveller", "the old mapmaker"]
VERBS = ["crossed", "followed", "mapped", "left", "found"]
OBJECTS = ["the river", "the high pass", "a quiet valley", "the ridge", "the long road"]
ENDINGS = ["at dawn", "before the rain", "in the morning", "without a word", "by night"]


def make_text(n_sentences, seed):
    r = np.random.default_rng(seed)
    return " ".join(f"{r.choice(SUBJECTS)} {r.choice(VERBS)} {r.choice(OBJECTS)} {r.choice(ENDINGS)}."
                    for _ in range(n_sentences))


train_text, val_text = make_text(700, seed=0), make_text(40, seed=1)
chars = sorted(set(train_text))
V, CONTEXT, BATCH, STEPS = len(chars), 3, 64, 400


def windows(text):
    ids = np.array([chars.index(c) for c in text])
    X = np.stack([ids[i:len(ids) - CONTEXT + i] for i in range(CONTEXT)], axis=1)
    return X, ids[CONTEXT:]


X_train, y_train = windows(train_text)
X_val, y_val = windows(val_text)                 # all held-out text: for the final evaluation
X_watch, y_watch = X_val[:600], y_val[:600]      # a small fixed part: cheap enough to check often


# --- Model and optimiser (lesson 68), in compact form -------------------------------
def loss_and_gradient(w, X, y, want_gradient=True):
    n = len(y)
    x = w["E"][X].reshape(n, -1)
    h = np.tanh(x @ w["W1"] + w["b1"])
    logits = h @ w["W2"] + w["b2"]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    loss = -np.log(p[np.arange(n), y]).mean()
    if not want_gradient:
        return loss, p
    d_logits = p.copy()
    d_logits[np.arange(n), y] -= 1
    d_logits /= n
    d_h = (d_logits @ w["W2"].T) * (1 - h ** 2)
    g = {"W2": h.T @ d_logits, "b2": d_logits.sum(axis=0), "W1": x.T @ d_h, "b1": d_h.sum(axis=0)}
    g["E"] = np.zeros_like(w["E"])
    np.add.at(g["E"], X, (d_h @ w["W1"].T).reshape(n, CONTEXT, -1))
    return loss, g


def norm(arrays):
    return float(np.sqrt(sum((a ** 2).sum() for a in arrays.values())))


def learning_rate_at(step, max_lr=0.01, min_lr=0.001, warmup=30):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + np.cos(np.pi * (step - warmup) / (STEPS - warmup)))


def new_run(seed=1):
    r = np.random.default_rng(seed)
    w = {"E": r.normal(0, 0.3, (V, 8)), "W1": r.normal(0, 0.2, (CONTEXT * 8, 48)),
         "b1": np.zeros(48), "W2": r.normal(0, 0.2, (48, V)), "b2": np.zeros(V)}
    zeros = {k: np.zeros_like(a) for k, a in w.items()}
    return {"w": w, "m": zeros, "v": copy.deepcopy(zeros), "step": 0, "log": []}


def train(run, until_step, bad_steps=(), skip_steps=()):
    """Advance the run, logging every step. Steps in bad_steps get garbage data;
    steps in skip_steps are skipped altogether (their batch is never used)."""
    w, garbage = run["w"], np.random.default_rng(9)
    while run["step"] < until_step:
        step = run["step"]
        run["step"] += 1
        if step in skip_steps:
            continue
        rows = np.arange(BATCH * step, BATCH * step + BATCH)        # the next unseen windows
        X, y = X_train[rows], y_train[rows]
        if step in bad_steps:                                       # a corrupted shard
            X, y = garbage.integers(0, V, X.shape), garbage.integers(0, V, y.shape)
        loss, g = loss_and_gradient(w, X, y)
        grad_norm = norm(g)
        scale = min(1.0, 1.0 / grad_norm)                           # clip at a global norm of 1.0
        lr, before = learning_rate_at(step), {k: a.copy() for k, a in w.items()}
        for k in w:                                                 # AdamW
            run["m"][k] = 0.9 * run["m"][k] + 0.1 * g[k] * scale
            run["v"][k] = 0.99 * run["v"][k] + 0.01 * (g[k] * scale) ** 2
            if w[k].ndim >= 2:
                w[k] *= 1 - lr * 0.1
            w[k] -= lr * (run["m"][k] / (1 - 0.9 ** (step + 1))) / (
                np.sqrt(run["v"][k] / (1 - 0.99 ** (step + 1))) + 1e-8)
        update_ratio = norm({k: w[k] - before[k] for k in w}) / norm(before)
        val_loss = loss_and_gradient(w, X_watch, y_watch, want_gradient=False)[0]
        run["log"].append((step + 1, lr, loss, val_loss, grad_norm, update_ratio))
    return run


def show(log, steps):
    print(f"   {'step':>4}{'lr':>8}{'train':>8}{'val':>8}{'grad norm':>11}{'update/weight':>15}")
    for entry in log:
        if entry[0] in steps:
            print(f"   {entry[0]:>4}{entry[1]:>8.4f}{entry[2]:>8.3f}{entry[3]:>8.3f}{entry[4]:>11.2f}{entry[5]:>15.4f}")


# --- 1. A healthy run ---------------------------------------------------------------
started = time.perf_counter()
healthy = train(new_run(), STEPS)
elapsed = time.perf_counter() - started
print(f"A stream of {len(y_train):,} training windows, each used at most once. {V} distinct characters.")
print("\n1. A healthy run")
show(healthy["log"], [1, 25, 50, 100, 150, 200, 250, 300, 350, 400])
print(f"   throughput: about {STEPS * BATCH / elapsed:,.0f} tokens per second on this machine "
      f"(your number will differ)")

# --- 2. The same run with a corrupted shard at steps 201-208 ------------------------
BAD = range(200, 208)
faulty = train(new_run(), 150)
checkpoint = copy.deepcopy(faulty)                # a checkpoint from before the fault
faulty = train(faulty, STEPS, bad_steps=BAD)
print("\n2. The same run, but steps 201-208 are fed garbage")
show(faulty["log"], [198, 200, 201, 202, 204, 208, 209, 212, 220, 240, 280])

# --- 3. Flag it automatically -------------------------------------------------------
train_loss = np.array([e[2] for e in faulty["log"]])
flagged = [i + 1 for i in range(20, STEPS) if train_loss[i] > 1.5 * np.median(train_loss[i - 20:i])]
print(f"\n3. Steps whose training loss is more than 1.5 x the median of the previous 20: {flagged}")

# --- 4. Repair: back to the checkpoint, skip the bad batches -------------------------
repaired = train(copy.deepcopy(checkpoint), STEPS, skip_steps=BAD)
print("\n4. Final loss on all the held-out text")
for label, run in [("healthy run", healthy), ("fault, carried on regardless", faulty),
                   ("fault, restarted from step 150, bad batches skipped", repaired)]:
    final = loss_and_gradient(run["w"], X_val, y_val, want_gradient=False)[0]
    print(f"   {label:<54}{final:.3f}")

# --- 5. Evaluating the base model ---------------------------------------------------
w = healthy["w"]
val_loss, p_val = loss_and_gradient(w, X_val, y_val, want_gradient=False)
counts = np.bincount(y_train, minlength=V) / len(y_train)          # how common each character is
other_text = "the river left the valley. a guide found the explorer by the road at night."
X_other, y_other = windows(other_text)
other_loss = loss_and_gradient(w, X_other, y_other, want_gradient=False)[0]
print("\n5. Perplexity = exp(loss): how many characters the model is, in effect, choosing between")
print(f"   guessing uniformly among {V} characters      {V:6.2f}")
print(f"   guessing by character frequency             {np.exp(-np.log(counts[y_val]).mean()):6.2f}")
print(f"   the model, held-out text from the generator {np.exp(val_loss):6.2f}")
print(f"   the model, familiar words in a new order    {np.exp(other_loss):6.2f}")


def complete(prompt, n):
    """Greedy decoding: append the most probable next character, n times."""
    out = prompt
    for _ in range(n):
        context = np.array([[chars.index(c) for c in out[-CONTEXT:]]])
        out += chars[int(np.argmax(loss_and_gradient(w, context, np.array([0]), False)[1]))]
    return out[len(prompt):]


probes = [("local", "the old map", "maker"), ("local", "in the mor", "ning"),
          ("local", "without a w", "ord"), ("local", "the high p", "ass"),
          ("long-range", "the expl", "orer"), ("long-range", "before the r", "ain"),
          ("long-range", "a quiet val", "ley"), ("unseen word", "the gla", "cier")]
print("\n6. Probes: prompts with a known continuation (greedy decoding)")
correct = 0
for kind, prompt, expected in probes:
    answer = complete(prompt, len(expected))
    correct += answer == expected
    print(f"   {kind:<12} {prompt + '...':<16} expected {expected!r:<8} got {answer!r:<8}"
          f"{'ok' if answer == expected else 'WRONG'}")
print(f"   {correct} of {len(probes)} correct")

sample_rng, out = np.random.default_rng(5), "the"
for _ in range(110):                                               # sampling at temperature 0.8
    context = np.array([[chars.index(c) for c in out[-CONTEXT:]]])
    p = loss_and_gradient(w, context, np.array([0]), False)[1][0] ** (1 / 0.8)
    out += chars[sample_rng.choice(V, p=p / p.sum())]
print(f"\n7. A sample to read:\n   {out}")

# --- Figure: the faulty run against the healthy one ---------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for run, label in [(healthy, "healthy"), (faulty, "with fault")]:
    axes[0].plot([e[0] for e in run["log"]], [e[3] for e in run["log"]], label=label)
    axes[1].plot([e[0] for e in run["log"]], [e[5] for e in run["log"]], label=label)
axes[0].set_title("validation loss")
axes[1].set_title("update-to-weight ratio")
for ax in axes:
    ax.set_xlabel("step")
    ax.legend()
plt.tight_layout()
plt.show()
