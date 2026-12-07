"""
Lesson 36, Exercise 4: Early stopping with patience

The lesson's "hard" situation: 400 training images, about one label in six wrong.
The loop below trains with Adam for 60 epochs and keeps whatever weights it has
at the end, by which time the network has memorised the wrong labels.

Your job: add early stopping. Keep a copy of the best weights (lowest validation
loss), stop when there has been no improvement for `patience` epochs, and report
the validation accuracy of the BEST weights instead of the last ones.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X_rest, X_test, y_rest, y_test = train_test_split(
    digits.data / 16, digits.target, test_size=0.2, random_state=0, stratify=digits.target)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.2, random_state=0, stratify=y_rest)

# The small noisy training set, built exactly as in the lesson's example.
noise_rng = np.random.default_rng(1)
X_small, y_small = X_train[:400], y_train[:400].copy()
wrong = noise_rng.random(400) < 0.2
y_small[wrong] = noise_rng.integers(0, 10, wrong.sum())


def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.maximum(z1, 0)
    z2 = a1 @ params["W2"] + params["b2"]
    z2 = z2 - z2.max(axis=1, keepdims=True)
    probs = np.exp(z2) / np.exp(z2).sum(axis=1, keepdims=True)
    return probs, (X, z1, a1)


def backward(params, probs, y, cache):
    X, z1, a1 = cache
    dz2 = probs.copy()
    dz2[np.arange(len(y)), y] -= 1
    dz2 /= len(y)
    dz1 = (dz2 @ params["W2"].T) * (z1 > 0)
    return {"W1": X.T @ dz1, "b1": dz1.sum(axis=0), "W2": a1.T @ dz2, "b2": dz2.sum(axis=0)}


def evaluate(params, X, y):
    probs, _ = forward(params, X)
    return -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12)), np.mean(probs.argmax(axis=1) == y)


def train(patience, max_epochs=60, seed=0):
    rng = np.random.default_rng(seed)
    params = {"W1": rng.normal(0, np.sqrt(2 / 64), (64, 64)), "b1": np.zeros(64),
              "W2": rng.normal(0, np.sqrt(2 / 64), (64, 10)), "b2": np.zeros(10)}
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    step = 0
    best_val_loss, best_epoch, best_params = np.inf, 0, None
    epochs_run = 0
    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(len(X_small))
        for start in range(0, len(order), 32):
            batch = order[start:start + 32]
            probs, cache = forward(params, X_small[batch])
            grads = backward(params, probs, y_small[batch], cache)
            step += 1
            for k in params:                   # Adam, as in the lesson
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                params[k] -= 0.01 * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
        epochs_run = epoch
        val_loss, _ = evaluate(params, X_val, y_val)

        # TODO 1: if val_loss is lower than best_val_loss, update best_val_loss and
        #         best_epoch, and store a COPY of the weights in best_params:
        #         {k: p.copy() for k, p in params.items()}

        # TODO 2: if `patience` epochs have passed since best_epoch, stop training (break).

    # TODO 3: return best_params instead of params once TODO 1 is done.
    return params, epochs_run, best_epoch


for patience in [8]:      # TODO 4 (after it works): try [2, 8, 20] and compare
    final_params, epochs_run, best_epoch = train(patience)
    val_loss, val_acc = evaluate(final_params, X_val, y_val)
    print(f"patience {patience:2d}: ran {epochs_run} epochs, best epoch {best_epoch}, "
          f"val loss {val_loss:.3f}, val accuracy {val_acc:.3f}")
