"""
Lesson 58, part 2: a run log, an ablation, and two ways to search

Same small network as part 1. Three habits, at toy scale:

  * every run is recorded: its full configuration, its seed and its result;
  * an ablation: remove one ingredient at a time and see which ones mattered;
  * a hyperparameter search with a fixed budget of 9 runs, as a grid and as
    random draws, with the learning rate searched on a log scale.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits

digits = load_digits()
order = np.random.default_rng(0).permutation(len(digits.data))      # ONE fixed split
X_all, y_all = digits.data[order], digits.target[order]
X_train, y_train = X_all[:800], y_all[:800]
X_val, y_val = X_all[800:1300], y_all[800:1300]
X_test, y_test = X_all[1300:], y_all[1300:]

BASELINE = dict(hidden=32, learning_rate=0.05, momentum=0.9, weight_decay=1e-4,
                scale_inputs=True, steps=200)


def run(config, seed):
    """Train one small network. The seed decides the starting weights and the order
    of the batches, and nothing else. Returns validation and test accuracy."""
    c = {**BASELINE, **config}
    rng = np.random.default_rng(seed)
    scale = 16.0 if c["scale_inputs"] else 1.0
    W1 = rng.normal(0, np.sqrt(2 / 64), (64, c["hidden"]))
    W2 = rng.normal(0, 0.01, (c["hidden"], 10))
    b1, b2 = np.zeros(c["hidden"]), np.zeros(10)
    params = [W1, b1, W2, b2]
    velocity = [np.zeros_like(p) for p in params]
    for _ in range(c["steps"]):
        batch = rng.integers(0, len(X_train), 64)
        x, y = X_train[batch] / scale, y_train[batch]
        h = np.maximum(x @ W1 + b1, 0)
        logits = h @ W2 + b2
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        d2 = probs
        d2[np.arange(64), y] -= 1
        d2 /= 64
        d1 = (d2 @ W2.T) * (h > 0)
        grads = [x.T @ d1 + c["weight_decay"] * W1, d1.sum(axis=0),
                 h.T @ d2 + c["weight_decay"] * W2, d2.sum(axis=0)]
        for p, v, g in zip(params, velocity, grads):
            v *= c["momentum"]
            v -= c["learning_rate"] * g
            p += v

    def accuracy(X, y):
        scores = np.maximum(X / scale @ W1 + b1, 0) @ W2 + b2
        return float((scores.argmax(axis=1) == y).mean())
    return accuracy(X_val, y_val), accuracy(X_test, y_test)


# --- Habit 1: nothing is run without being written down --------------------------------
log = []


def record(experiment, name, config, seed):
    """Run once and append ONE row to the log: what was run, and what came out."""
    val, test = run(config, seed)
    log.append({"experiment": experiment, "name": name, **BASELINE, **config,
                "seed": seed, "val": 100 * val, "test": 100 * test})
    return val


# --- Habit 2: an ablation. Start from the full recipe, change ONE thing per row ---------
ABLATIONS = {"full recipe": {},
             "no momentum": dict(momentum=0.0),
             "no input scaling": dict(scale_inputs=False),
             "no weight decay": dict(weight_decay=0.0),
             "8 hidden units, not 32": dict(hidden=8),
             "100 steps, not 200": dict(steps=100)}
for name, change in ABLATIONS.items():
    for seed in range(5):
        record("ablation", name, change, seed)

table = pd.DataFrame(log)
print("1. The log is a table: one row per run (first three rows)")
print(table.head(3).to_string(index=False))

summary = table.groupby("name", sort=False)["val"].agg(["mean", "std", "min", "max"])
summary["change"] = summary["mean"] - summary.loc["full recipe", "mean"]
print("\n2. Ablation: validation accuracy (%) over 5 seeds, one ingredient removed per row")
print(summary.round(2).to_string())

# --- Habit 3: search with a budget. 9 runs, two hyperparameters -------------------------
print("\n3. Search for learning rate and weight decay with 9 runs")


def search(name, candidates):
    scores = [record("search", name, dict(learning_rate=lr, weight_decay=wd), seed=0)
              for lr, wd in candidates]
    best = int(np.argmax(scores))
    lr, wd = candidates[best]
    distinct = len({round(float(lr), 6) for lr, _ in candidates})
    print(f"   {name:<30} best {100 * scores[best]:.1f}  at lr {lr:.3f}, weight decay {wd:.0e}"
          f"   ({distinct} different learning rates tried)")


decays = [1e-6, 1e-4, 1e-2]
search("grid, lr in 0.001, 0.03, 1", [(lr, wd) for lr in (0.001, 0.0316, 1.0) for wd in decays])
search("grid, lr in 0.003, 0.03, 0.3", [(lr, wd) for lr in (0.003, 0.03, 0.3) for wd in decays])
for attempt in range(4):
    rng = np.random.default_rng(100 + attempt)
    draws = [(10 ** rng.uniform(-3, 0), 10 ** rng.uniform(-6, -2)) for _ in range(9)]
    search(f"random, log scale (draw {attempt + 1})", draws)

# Why a log scale: where do 1,000 draws between 0.001 and 1 land?
rng = np.random.default_rng(0)
linear = rng.uniform(0.001, 1.0, 1000)
logarithmic = 10 ** rng.uniform(-3, 0, 1000)
print(f"\n4. Share of 1,000 draws that fall below 0.1:  linear scale {np.mean(linear < 0.1):.0%},"
      f"  log scale {np.mean(logarithmic < 0.1):.0%}")

table = pd.DataFrame(log)
print(f"\n5. The log now holds {len(table)} runs. Any question can be asked of it later, e.g.")
by_decay = table[table["experiment"] == "search"].groupby("weight_decay")["val"].max()
print("   best validation accuracy in the grids, for each weight decay tried:")
print("   " + "   ".join(f"{wd:.0e}: {v:.1f}" for wd, v in by_decay.items() if wd in decays))
