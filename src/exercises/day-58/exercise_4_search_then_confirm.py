"""
Lesson 58, Exercise 4: Search, then confirm, then report

Extends exercise 3. A random search over three hyperparameters is already
written: 20 runs, one seed each, the best validation score wins. That winning
score is the highest of 20 noisy numbers, so it flatters the winner.

Your job: log every run, confirm the winner against the baseline on fresh
seeds, and only then look at the test set.

The script runs as it is: it prints the search result, logs nothing and
confirms nothing.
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

BASELINE = dict(hidden=32, learning_rate=0.1, momentum=0.9, weight_decay=1e-4,
                scale_inputs=True, steps=100)


def run(config, seed):
    """The lesson's small network, unchanged. Returns validation and test accuracy."""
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


# --- Your part ------------------------------------------------------------------------------
log = []                                             # one dictionary per run, always


def record(stage, config, seed):
    val, test = run(config, seed)
    # TODO 1: append ONE dictionary to `log` describing this run completely: the
    #         stage, every setting ({**BASELINE, **config} gives the full set), the
    #         seed, and the results as "val" and "test" in points (100 * accuracy).
    return 100 * val


# Stage 1: random search, 20 runs, one seed each. Learning rate on a log scale.
rng = np.random.default_rng(7)
candidates = []
for _ in range(20):
    config = dict(learning_rate=float(10 ** rng.uniform(-2, 0)),
                  hidden=int(rng.choice([16, 32, 48, 64])),
                  momentum=float(rng.choice([0.8, 0.9, 0.95])))
    candidates.append((record("search", config, seed=0), config))
search_score, winner = max(candidates, key=lambda pair: pair[0])
print(f"search: best of 20 runs scored {search_score:.1f} on validation with "
      f"lr {winner['learning_rate']:.3f}, hidden {winner['hidden']}, momentum {winner['momentum']}")

# Stage 2: confirm. Fresh seeds for the winner AND for the baseline.
fresh_seeds = range(1, 6)
# TODO 2: record the winner on the five fresh seeds (stage "confirm winner") and the
#         baseline, config {}, on the same five seeds (stage "confirm baseline").
#         Print both means beside search_score, then the difference, its standard
#         error (as in exercise 3) and their ratio.
print("confirm: not done yet")

# Stage 3: the test set, looked at once, for the two configurations we are reporting.
# TODO 3: turn the log into a table with pd.DataFrame(log). For the rows whose stage
#         is not "search", group by "stage" and print the mean of "val" and "test".
print(f"\nruns logged: {len(log)}")
