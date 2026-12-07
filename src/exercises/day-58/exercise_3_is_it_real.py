"""
Lesson 58, Exercise 3: Is it real, or is it the seed?

Four changes to the lesson's baseline have been proposed. Each one would look
like an improvement on some seed and like a setback on another. Your job is to
give each a verdict that does not depend on which seed you happened to run.

The lesson's network and its run(config, seed) function are included below,
unchanged. The script runs as it is, but compare() and verdict() are
placeholders, so every row reads "not decided yet".
"""
import numpy as np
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
N_SEEDS = 10
baseline = np.array([100 * run({}, seed)[0] for seed in range(N_SEEDS)])   # in points


def compare(change):
    """Train the changed configuration on the same seeds as the baseline.
    Returns (difference of mean validation accuracy, standard error of it), in points."""
    # TODO 1: run the changed configuration on seeds 0 .. N_SEEDS - 1, as the baseline
    #         was: changed = np.array([100 * run(change, seed)[0] for seed in ...])
    # TODO 2: difference = mean of changed - mean of baseline.
    # TODO 3: standard error of that difference:
    #         sqrt(variance of baseline / N_SEEDS + variance of changed / N_SEEDS),
    #         using the sample variance, array.var(ddof=1).
    return 0.0, 1.0                                  # placeholder


def verdict(difference, error):
    # TODO 4: a difference smaller than 2 standard errors is "inside the noise".
    #         Otherwise "probably real: better" or "probably real: worse".
    return "not decided yet"                         # placeholder


CANDIDATES = {"momentum 0.9 -> 0.95": dict(momentum=0.95),
              "weight decay 1e-4 -> 1e-3": dict(weight_decay=1e-3),
              "hidden units 32 -> 64": dict(hidden=64),
              "learning rate 0.1 -> 0.03": dict(learning_rate=0.03)}

print(f"baseline: mean {baseline.mean():.2f}, standard deviation {baseline.std(ddof=1):.2f} "
      f"over {N_SEEDS} seeds\n")
print(f"{'change':<28}{'difference':>11}{'std error':>11}{'ratio':>7}   verdict")
for name, change in CANDIDATES.items():
    difference, error = compare(change)
    print(f"{name:<28}{difference:>+11.2f}{error:>11.2f}{abs(difference) / error:>7.1f}   "
          f"{verdict(difference, error)}")
