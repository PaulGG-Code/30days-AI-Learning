"""
Lesson 57, Exercise 4: Two runs stuck at the same loss, for different reasons

Extends the lesson's example. The lesson printed two monitors once per run: the
update/weight ratio and the share of dead units. Here you write both, print
them during training, and use them to tell apart two runs whose loss curves
look almost the same.

The script runs as it is, but both monitors return 0, so the three tables
differ only in their loss column.
"""
import numpy as np

N_CLASSES, HIDDEN = 3, 32

# --- The lesson's data: three noisy rings, one class per ring ---------------------------
def make_rings(n_per_class, rng):
    labels = np.repeat(np.arange(N_CLASSES), n_per_class)
    radius = 100.0 * (labels + 1) + rng.normal(0, 18, len(labels))
    angle = rng.uniform(0, 2 * np.pi, len(labels))
    points = np.column_stack([500 + radius * np.cos(angle), 300 + radius * np.sin(angle)])
    order = rng.permutation(len(labels))
    return points[order], labels[order]

data_rng = np.random.default_rng(0)
raw_train, y_train = make_rings(200, data_rng)
raw_val, y_val = make_rings(100, data_rng)
mean, std = raw_train.mean(axis=0), raw_train.std(axis=0)
x_train, x_val = (raw_train - mean) / std, (raw_val - mean) / std

def init_params(rng):
    return {"W1": rng.normal(0, np.sqrt(2 / 2), (2, HIDDEN)), "b1": np.zeros(HIDDEN),
            "W2": rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, HIDDEN)), "b2": np.zeros(HIDDEN),
            "W3": rng.normal(0, 0.01, (HIDDEN, N_CLASSES)), "b3": np.zeros(N_CLASSES)}

def forward_backward(p, x, y):
    h1 = np.maximum(x @ p["W1"] + p["b1"], 0)
    h2 = np.maximum(h1 @ p["W2"] + p["b2"], 0)
    logits = h2 @ p["W3"] + p["b3"]
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = float(-np.log(probs[rows, y] + 1e-300).mean())
    d3 = probs.copy()
    d3[rows, y] -= 1
    d3 /= len(y)
    d2 = (d3 @ p["W3"].T) * (h2 > 0)
    d1 = (d2 @ p["W2"].T) * (h1 > 0)
    grads = {"W3": h2.T @ d3, "b3": d3.sum(axis=0), "W2": h1.T @ d2, "b2": d2.sum(axis=0),
             "W1": x.T @ d1, "b1": d1.sum(axis=0)}
    return loss, grads, (h1, h2)

# --- Your part: two monitors ----------------------------------------------------------------
def update_ratio(p, grads, lr, name):
    """Size of the update to one weight matrix, relative to the size of the matrix."""
    # TODO 1: one update changes the matrix by lr * grads[name]. Return the size of
    #         that change divided by the size of p[name]. Use np.linalg.norm for "size".
    return 0.0                                       # placeholder

def dead_share(h):
    """Share of the units in one hidden layer that output 0 for EVERY example."""
    # TODO 2: h has one row per example and one column per unit. A unit is dead if
    #         its column is 0 (not above 0) in every row. Return the share of dead units.
    return 0.0                                       # placeholder

# --- Three runs. Two of them are stuck, for different reasons. ---------------------------
RUNS = {"healthy": dict(lr=0.3, first_bias=0.0),
        "run A": dict(lr=0.0003, first_bias=0.0),
        "run B": dict(lr=0.3, first_bias=-10.0)}

for run_name, setting in RUNS.items():
    p = init_params(np.random.default_rng(1))
    p["b1"] += setting["first_bias"]
    rng = np.random.default_rng(2)
    print(f"{run_name}")
    print(f"   {'step':>5}{'loss':>8}{'update/weight W1':>19}{'W2':>9}{'W3':>9}{'dead L1':>10}{'dead L2':>9}")
    for step in range(601):
        batch = rng.choice(len(x_train), size=64, replace=False)
        loss, grads, _ = forward_backward(p, x_train[batch], y_train[batch])
        if step % 200 == 0:
            full_loss, _, (h1, h2) = forward_backward(p, x_train, y_train)
            ratios = [update_ratio(p, grads, setting["lr"], name) for name in ("W1", "W2", "W3")]
            print(f"   {step:>5}{full_loss:>8.3f}{ratios[0]:>19.0e}{ratios[1]:>9.0e}{ratios[2]:>9.0e}"
                  f"{dead_share(h1):>10.0%}{dead_share(h2):>9.0%}")
        for name in p:
            p[name] -= setting["lr"] * grads[name]
    print()

# TODO 3: read the three tables. Runs A and B are both stuck near the starting loss.
#         Which one has a learning rate that is far too low, and which one has dead
#         units? What would you change in each? (Only then look at RUNS above.)
