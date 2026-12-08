"""
Lesson 68, Exercise 4: The same data, three batch sizes

The lesson said that batch size and learning rate are linked. Here you measure
it. Every run below sees the same amount of data, 6,400 training windows:

    batch 16  x 400 steps      batch 64  x 100 steps      batch 256 x 25 steps

A bigger batch gives a less noisy gradient but leaves fewer steps. The question
is what learning rate each batch size needs, and whether the bigger batches
can keep up.

The script runs as it is, but it tries only one learning rate (0.012) and one
seed, which makes large batches look hopeless.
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
# TODO 1: try all of these learning rates, not only one:
#         [0.006, 0.012, 0.024, 0.048, 0.096, 0.192, 0.384]
LEARNING_RATES = [0.012]
# TODO 2: average each cell over seeds 1 and 2 instead of using seed 1 alone.
SEEDS = [1]

results = np.zeros((len(BATCHES), len(LEARNING_RATES)))
for i, batch in enumerate(BATCHES):
    for j, lr in enumerate(LEARNING_RATES):
        results[i, j] = np.mean([train(batch, lr, seed) for seed in SEEDS])

print("Final validation loss (lower is better)")
print(f"{'learning rate':<22}" + "".join(f"{lr:>8}" for lr in LEARNING_RATES))
for i, batch in enumerate(BATCHES):
    print(f"batch {batch:<4} x {WINDOWS_PER_RUN // batch:<4} steps" + "".join(f"{v:>8.3f}" for v in results[i]))

# TODO 3: for each batch size print its best learning rate and the loss it reached,
#         and the ratio of each best learning rate to the best one for batch 16.
