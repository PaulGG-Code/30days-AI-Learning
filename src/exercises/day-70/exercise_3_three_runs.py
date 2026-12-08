"""
Lesson 70, Exercise 3: Three runs, one healthy

Three training runs of the lesson's small model. One is healthy. In the other
two something is wrong with the run (not with the data). From the training
loss alone, which is all this script logs so far, you can see THAT two runs
are worse. You cannot see WHY.

Your job is to add the lesson's diagnostics to the log and name the fault in
each run before you read the code of `fault_in_run`.

The script runs as it is and prints the training loss of the three runs.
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
        # TODO 1: measure the gradient norm here, BEFORE clipping, with norm(g).
        grad_norm = 0.0
        scale = min(1.0, 1.0 / norm(g))                  # clip at a global norm of 1.0
        g = {k: a * scale for k, a in g.items()}
        lr = fault_in_run(name, step, scheduled_learning_rate(step))
        # TODO 2: keep a copy of the weights before the update, and after it compute
        #         update_ratio = norm(of the change in each array) / norm(of the old weights).
        adamw_update(w, g, m, v, step + 1, lr)
        update_ratio = 0.0
        # TODO 3: log the learning rate that was actually used instead of 0.0.
        log.append((step + 1, loss, grad_norm, update_ratio, 0.0))
    return log


logs = {name: train(name) for name in ["A", "B", "C"]}
shown = [1, 50, 100, 149, 151, 155, 200, 300, 400]
titles = ["training loss", "gradient norm (before clipping)", "update-to-weight ratio", "learning rate used"]
for column, title in enumerate(titles, start=1):
    print(f"\n{title}")
    print(f"   {'step':<6}" + "".join(f"{s:>9}" for s in shown))
    for name, log in logs.items():
        print(f"   run {name} " + "".join(f"{log[s - 1][column]:>9.4f}" for s in shown))
