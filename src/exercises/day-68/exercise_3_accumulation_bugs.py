"""
Lesson 68, Exercise 3: Find the three mistakes in an accumulation loop

`train_big_batch` trains the lesson's small model with batches of 64 windows.
`train_accumulated` is meant to do EXACTLY the same training with four
micro-batches of 16, for a machine that cannot hold 64 at once. It sees the
same windows in the same order, so the two runs should end with the same
weights. They do not: the accumulation loop contains three common mistakes.

The script runs as it is and prints how far apart the two runs end up.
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
    # TODO: three things are wrong in this function. Look at
    #   1. how the micro-batch gradients are combined,
    #   2. where the clipping happens,
    #   3. what the schedule counts as a step.
    # Fix them so that this run matches train_big_batch.
    w = new_weights()
    opt = new_optimiser(w)
    micro_batches_seen = 0
    for step in range(STEPS):
        g_sum = {k: np.zeros_like(a) for k, a in w.items()}
        for i in range(accumulate):
            start = 64 * step + micro_batch * i
            rows = order[start:start + micro_batch]
            _, g = loss_and_gradient(w, X_train[rows], y_train[rows])
            g = clip_by_global_norm(g, MAX_NORM)
            for k in g_sum:
                g_sum[k] += g[k]
            micro_batches_seen += 1
        adamw_update(w, g_sum, opt, learning_rate_at(micro_batches_seen, STEPS, MAX_LR, WARMUP))
    return w


big = train_big_batch()
accumulated = train_accumulated()
difference = max(float(np.abs(big[k] - accumulated[k]).max()) for k in big)
print(f"one batch of 64 per step       : validation loss {validation_loss(big):.4f}")
print(f"four accumulated batches of 16 : validation loss {validation_loss(accumulated):.4f}")
print(f"largest difference between the two sets of weights: {difference:.1e}")
print("The runs match." if difference < 1e-10 else "The runs do NOT match yet.")
