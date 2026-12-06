"""
Lesson 35, Exercise 3: Catch a bug with a gradient check

This is the lesson's network (64 -> 32 -> 10 on the 8x8 digits), but the backward
pass below contains ONE bug. The script runs and the network even learns something,
which is exactly why this kind of bug is dangerous.

Your job: write the gradient check, use it to find which gradients are wrong,
then fix the bug.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data / 16.0, digits.target, test_size=0.2, random_state=0, stratify=digits.target
)


def one_hot(labels, n_classes=10):
    out = np.zeros((len(labels), n_classes))
    out[np.arange(len(labels)), labels] = 1.0
    return out


def init_params(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(2 / 64), (64, 32)), "b1": np.zeros(32),
        "W2": rng.normal(0, np.sqrt(2 / 32), (32, 10)), "b2": np.zeros(10),
    }


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.maximum(z1, 0)
    z2 = a1 @ params["W2"] + params["b2"]
    return softmax(z2), (X, z1, a1)


def cross_entropy(probs, Y):
    return -np.mean(np.log((probs * Y).sum(axis=1) + 1e-12))


def backward(params, probs, Y, cache):
    X, z1, a1 = cache
    N = X.shape[0]
    dz2 = (probs - Y) / N
    dW2 = a1.T @ dz2
    db2 = dz2.sum(axis=0)
    da1 = dz2 @ params["W2"].T
    dz1 = da1                      # TODO 2: something is missing on this line. Fix it.
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def numeric_gradient(params, name, index, X, Y, eps=1e-5):
    """Estimate d(loss)/d(params[name][index]) without using backward().

    TODO 1: nudge params[name][index] up by eps and compute the loss, nudge it down
            by eps and compute the loss, put the original value back, and return
            (loss_plus - loss_minus) / (2 * eps).
    """
    return float("nan")            # placeholder


# --- Gradient check on 20 images ----------------------------------------------
params = init_params()
X_small, Y_small = X_train[:20], one_hot(y_train[:20])
probs, cache = forward(params, X_small)
grads = backward(params, probs, Y_small, cache)

print("Gradient check (backprop vs finite differences):")
for name, index in [("W1", (27, 3)), ("W1", (36, 20)), ("b1", (3,)), ("W2", (5, 7)), ("b2", (7,))]:
    numeric = numeric_gradient(params, name, index, X_small, Y_small)
    backprop = grads[name][index]
    agree = abs(backprop - numeric) < 1e-7
    print(f"  {name}{list(index)}: backprop {backprop:+.8f}   numeric {numeric:+.8f}   "
          f"{'OK' if agree else 'DIFFERENT'}")

# --- Train exactly as in the lesson --------------------------------------------
rng = np.random.default_rng(0)
Y_train = one_hot(y_train)
for epoch in range(30):
    order = rng.permutation(len(X_train))
    for start in range(0, len(order), 32):
        batch = order[start:start + 32]
        probs, cache = forward(params, X_train[batch])
        grads = backward(params, probs, Y_train[batch], cache)
        for name in params:
            params[name] -= 0.1 * grads[name]

train_loss = cross_entropy(forward(params, X_train)[0], Y_train)
test_accuracy = np.mean(forward(params, X_test)[0].argmax(axis=1) == y_test)
print(f"\nAfter 30 epochs: training loss {train_loss:.4f}, test accuracy {test_accuracy:.3f}")
