"""
Lesson 58, part 1: how much does a random seed matter?

One small network (64 inputs -> 32 hidden units -> 10 digits), trained for 100
steps on 800 of the 8x8 digits. We train it again and again, changing nothing
but the random seed, to see how far apart identical experiments land. Then we
use that spread to judge two claimed improvements, to work out how many seeds
a comparison needs, and to show what happens when you pick a winner by its
validation score.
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


def percent(values):
    return "  ".join(f"{100 * v:5.1f}" for v in values)


print("1. Reproducibility: the same seed gives exactly the same result")
print(f"   seed 0: {run({}, 0)[0]:.4f}   seed 0 again: {run({}, 0)[0]:.4f}"
      f"   seed 1: {run({}, 1)[0]:.4f}")

print("\n2. Ten seeds, nothing else changed (validation accuracy, %)")
SEEDS = range(10)
baseline = np.array([run({}, seed)[0] for seed in SEEDS])
print(f"   {percent(baseline)}")
spread = baseline.std(ddof=1)                    # sample standard deviation
print(f"   mean {100 * baseline.mean():.2f}, standard deviation {100 * spread:.2f}, "
      f"lowest {100 * baseline.min():.1f}, highest {100 * baseline.max():.1f}")
ruler = np.sqrt(baseline.mean() * (1 - baseline.mean()) / len(X_val))
print(f"   for scale: measuring ANY fixed model on {len(X_val)} examples is uncertain by "
      f"about {100 * ruler:.2f} points")


def compare(name, config):
    """Run the changed configuration on the same ten seeds and compare the means."""
    changed = np.array([run(config, seed)[0] for seed in SEEDS])
    difference = changed.mean() - baseline.mean()
    # Standard error of a difference between two means of n runs each.
    error = np.sqrt(baseline.var(ddof=1) / len(baseline) + changed.var(ddof=1) / len(changed))
    print(f"   baseline   {percent(baseline)}")
    print(f"   {name:<10} {percent(changed)}")
    print(f"   difference {percent(changed - baseline)}")
    best, worst = int(np.argmax(changed - baseline)), int(np.argmin(changed - baseline))
    print(f"   one run each, seed {best}: {100 * (changed - baseline)[best]:+.1f} points."
          f"   One run each, seed {worst}: {100 * (changed - baseline)[worst]:+.1f} points.")
    print(f"   ten runs each: {100 * baseline.mean():.2f} -> {100 * changed.mean():.2f}, "
          f"a difference of {100 * difference:+.2f} with standard error {100 * error:.2f} "
          f"({abs(difference) / error:.1f} standard errors)")


print("\n3. A claimed improvement: raise the learning rate from 0.1 to 0.2")
compare("lr 0.2", dict(learning_rate=0.2))

print("\n4. Another claimed improvement: widen the hidden layer from 32 to 48 units")
compare("hidden 48", dict(hidden=48))

print("\n5. How many seeds? Smallest difference you can trust (2 standard errors),")
print(f"   if each side's runs spread by {100 * spread:.2f} points:")
for n in (2, 3, 5, 10, 20, 50):
    print(f"   {n:>3} seeds per side: {100 * 2 * spread * np.sqrt(2 / n):.2f} points")

print("\n6. Pick the best of 30 identical runs by validation accuracy, then check the test set")
many = np.array([run({}, seed) for seed in range(30)])        # columns: validation, test
winner = int(np.argmax(many[:, 0]))
print(f"   average run:     validation {100 * many[:, 0].mean():.2f}   test {100 * many[:, 1].mean():.2f}")
print(f"   winner (seed {winner}): validation {100 * many[winner, 0]:.2f}   test {100 * many[winner, 1]:.2f}")
print(f"   the winner's lead over the average: {100 * (many[winner, 0] - many[:, 0].mean()):+.2f} "
      f"on validation, {100 * (many[winner, 1] - many[:, 1].mean()):+.2f} on test")
