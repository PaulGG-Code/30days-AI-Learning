"""
Lesson 70, Exercise 4: The layer that is not learning

Exercise 3 found faults that show in the run-wide diagnostics. This one does
not. Run D trains, its loss falls, its gradient norm and update-to-weight
ratio look ordinary. It simply ends up worse than the healthy run.

The fault is in ONE part of the model, and a run-wide number averages it away.
Your job is to compute the diagnostics per array (E, W1, b1, W2, b2) and find it.

The script runs as it is and prints the run-wide numbers for both runs.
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
        # TODO 1: for every array k, append to per_array[k] the pair
        #         (length of g[k], length of the change in w[k] / length of before[k]).
        #         np.linalg.norm gives the length of one array. b1 and b2 start at
        #         zero, so add 1e-12 to the denominator.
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

# TODO 2: for each run, print one row per array with the average gradient norm
#         and the average update ratio over steps 100 to 200. Which array stands out?
print("\n(per-array diagnostics: not computed yet)")
