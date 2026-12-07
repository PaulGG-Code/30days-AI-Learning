"""
Lesson 68 Example: The large-scale training loop, at toy scale

A small next-character model (lesson 39's kind: three characters in, one out)
trained with every part of the loop that a large run uses:

  1. gradient accumulation   k small batches give the same update as one big one
  2. gradient clipping       by global norm, tested on one enormous gradient
  3. AdamW                   weight decay applied to the weights, not the gradient
  4. warmup + cosine decay   the schedule of lesson 41
  5. checkpoints             everything needed to resume, and a proof that a
                             resumed run equals an uninterrupted one
  6. evaluation              on held-out text, without disturbing training

The model is tiny and the text is synthetic (made by a small sentence
generator below), so the whole file runs in about a second.
"""
import copy
import numpy as np
import matplotlib.pyplot as plt

# --- Data: synthetic sentences, split into training and validation text --------------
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
    """Every run of 3 characters (input) and the character that follows (target)."""
    X = np.stack([token_ids[i:len(token_ids) - CONTEXT + i] for i in range(CONTEXT)], axis=1)
    return X, token_ids[CONTEXT:]


split = int(0.9 * len(ids))                      # split the TEXT first, then make windows
X_train, y_train = windows(ids[:split])
X_val, y_val = windows(ids[split:])


# --- Model: embedding -> tanh layer -> logits, with its gradient by hand ----------------
def new_weights(seed=1, emb=8, hidden=48):
    r = np.random.default_rng(seed)
    return {"E": r.normal(0, 0.3, (V, emb)), "W1": r.normal(0, 0.2, (CONTEXT * emb, hidden)),
            "b1": np.zeros(hidden), "W2": r.normal(0, 0.2, (hidden, V)), "b2": np.zeros(V)}


def loss_and_gradient(w, X, y, want_gradient=True):
    n = len(y)
    x = w["E"][X].reshape(n, -1)
    h = np.tanh(x @ w["W1"] + w["b1"])
    logits = h @ w["W2"] + w["b2"]
    logits = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    loss = -np.log(p[np.arange(n), y]).mean()
    if not want_gradient:
        return loss, None
    d_logits = p.copy()
    d_logits[np.arange(n), y] -= 1
    d_logits /= n                                # the loss is a MEAN over the batch
    d_h = (d_logits @ w["W2"].T) * (1 - h ** 2)
    g = {"W2": h.T @ d_logits, "b2": d_logits.sum(axis=0), "W1": x.T @ d_h, "b1": d_h.sum(axis=0)}
    g["E"] = np.zeros_like(w["E"])
    np.add.at(g["E"], X, (d_h @ w["W1"].T).reshape(n, CONTEXT, -1))
    return loss, g


# --- The parts of the loop ----------------------------------------------------------
def global_norm(g):
    """Length of the whole gradient, all arrays taken together as one long vector."""
    return float(np.sqrt(sum((a ** 2).sum() for a in g.values())))


def clip_by_global_norm(g, max_norm):
    norm = global_norm(g)
    scale = min(1.0, max_norm / (norm + 1e-12))  # shrink only if too long; keep the direction
    return {k: a * scale for k, a in g.items()}, norm


def learning_rate_at(step, total_steps, max_lr=0.01, min_lr=0.001, warmup_steps=30):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + np.cos(np.pi * progress))


def adamw_update(w, g, opt, lr, weight_decay=0.1, b1=0.9, b2=0.99, eps=1e-8):
    opt["t"] += 1
    for k in w:
        opt["m"][k] = b1 * opt["m"][k] + (1 - b1) * g[k]
        opt["v"][k] = b2 * opt["v"][k] + (1 - b2) * g[k] ** 2
        m_hat = opt["m"][k] / (1 - b1 ** opt["t"])
        v_hat = opt["v"][k] / (1 - b2 ** opt["t"])
        if w[k].ndim >= 2:                       # decay matrices only, and decay the WEIGHT:
            w[k] *= 1 - lr * weight_decay        # it never passes through m or v
        w[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)


def new_run(seed=1):
    """Everything a run consists of. This whole dictionary is what a checkpoint must hold."""
    w = new_weights(seed)
    zeros = {k: np.zeros_like(a) for k, a in w.items()}
    rng = np.random.default_rng(seed + 100)
    return {"weights": w, "opt": {"m": zeros, "v": copy.deepcopy(zeros), "t": 0}, "step": 0,
            "rng": rng, "order": rng.permutation(len(y_train)), "position": 0}


def next_batch(run, size):
    """Walk through the shuffled training windows; reshuffle when they run out."""
    if run["position"] + size > len(run["order"]):
        run["order"], run["position"] = run["rng"].permutation(len(y_train)), 0
    rows = run["order"][run["position"]:run["position"] + size]
    run["position"] += size
    return X_train[rows], y_train[rows]


def train(run, until_step, total_steps=400, micro_batch=16, accumulate=4, max_norm=1.0,
          spike_at=None, eval_every=None, log=None):
    """Advance `run` to `until_step`. One step = `accumulate` micro-batches, one update."""
    w = run["weights"]
    while run["step"] < until_step:
        g_sum, loss_sum = {k: np.zeros_like(a) for k, a in w.items()}, 0.0
        for _ in range(accumulate):              # gradient accumulation
            X, y = next_batch(run, micro_batch)
            loss, g = loss_and_gradient(w, X, y)
            if run["step"] == spike_at:          # simulate a fault: a gradient 100x too large
                g = {k: 100 * a for k, a in g.items()}
            loss_sum += loss / accumulate
            for k in g_sum:
                g_sum[k] += g[k] / accumulate    # average, do not sum
        if max_norm is not None:
            g_sum, norm = clip_by_global_norm(g_sum, max_norm)
        else:
            norm = global_norm(g_sum)
        lr = learning_rate_at(run["step"], total_steps)
        adamw_update(w, g_sum, run["opt"], lr)
        run["step"] += 1
        if log is not None and run["step"] % 5 == 0:
            log.append((run["step"], validation_loss(run), norm))
        if eval_every and run["step"] % eval_every == 0:
            print(f"   step {run['step']:>3}  lr {lr:.4f}  train loss {loss_sum:.3f}  "
                  f"val loss {validation_loss(run):.3f}  gradient norm {norm:.2f}")
    return run


def validation_loss(run):
    """Evaluation reads the weights and nothing else: no gradient, no update, and no
    random numbers taken from the training stream."""
    return loss_and_gradient(run["weights"], X_val, y_val, want_gradient=False)[0]


def largest_difference(a, b):
    return max(float(np.abs(a[k] - b[k]).max()) for k in a)


# --- 1. Gradient accumulation gives the same gradient --------------------------------
w0 = new_weights()
_, g_big = loss_and_gradient(w0, X_train[:64], y_train[:64])
g_acc = {k: np.zeros_like(a) for k, a in w0.items()}
for i in range(4):
    _, g = loss_and_gradient(w0, X_train[16 * i:16 * i + 16], y_train[16 * i:16 * i + 16])
    for k in g_acc:
        g_acc[k] += g[k] / 4
print(f"Text: {len(text)} characters, {V} distinct. {len(y_train)} training windows, {len(y_val)} validation.")
print("\n1. One batch of 64 against four accumulated batches of 16")
print(f"   gradient norm {global_norm(g_big):.6f} against {global_norm(g_acc):.6f}; "
      f"largest difference in any entry: {largest_difference(g_big, g_acc):.1e}")

# --- 2. The full loop, with evaluation ----------------------------------------------
print("\n2. The full loop: 400 steps of 4 x 16 windows, AdamW, warmup and cosine decay")
reference = train(new_run(), 400, eval_every=50)

# --- 3. One enormous gradient at step 200, with and without clipping ----------------
print("\n3. One gradient 100 times too large at step 200 (validation loss around it)")
logs = {}
for label, max_norm in [("clipped at 1.0", 1.0), ("not clipped", None)]:
    logs[label] = []
    train(new_run(), 400, max_norm=max_norm, spike_at=199, log=logs[label])
shown = [195, 200, 205, 220, 260, 300, 400]
print(f"   {'step':<16}" + "".join(f"{s:>7}" for s in shown))
for label, entries in logs.items():
    print(f"   {label:<16}" + "".join(f"{entries[s // 5 - 1][1]:>7.2f}" for s in shown))
print(f"   gradient norm at step 200: {logs['not clipped'][39][2]:.0f}   "
      f"(median of the logged steps: {np.median([e[2] for e in logs['not clipped']]):.2f})")

# --- 4. Stop at step 150, resume, and compare with the uninterrupted run ------------
print("\n4. Resuming from a checkpoint taken at step 150")
run = train(new_run(), 150)
checkpoint = copy.deepcopy(run)                  # on a real system: written to disk
del run                                          # the "crash"

partial = copy.deepcopy(checkpoint)              # the common mistake: weights and step only
fresh = new_run()
partial["opt"], partial["rng"] = fresh["opt"], fresh["rng"]
partial["order"], partial["position"] = fresh["order"], 0

print(f"   {'':<32}{'val loss at step 160':>22}{'weights differ at step 400 by':>32}")
candidates = [("uninterrupted run", new_run()), ("complete checkpoint", copy.deepcopy(checkpoint)),
              ("weights and step only", partial)]
for label, candidate in candidates:
    at_160 = validation_loss(train(candidate, 160))
    final = train(candidate, 400)
    print(f"   {label:<32}{at_160:>22.3f}"
          f"{largest_difference(final['weights'], reference['weights']):>32.1e}")

# --- Figure: the two runs of part 3 -------------------------------------------------
plt.figure(figsize=(8, 3.5))
for label, entries in logs.items():
    plt.plot([e[0] for e in entries], [e[1] for e in entries], label=label)
plt.xlabel("step")
plt.ylabel("validation loss")
plt.title("One gradient 100 times too large at step 200")
plt.legend()
plt.tight_layout()
plt.show()
