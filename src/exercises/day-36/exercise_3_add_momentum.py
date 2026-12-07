"""
Lesson 36, Exercise 3: Add momentum

A compact version of the lesson's network, trained on the scaled digits with
plain SGD and a learning rate of 0.01. That learning rate is too small for plain
SGD: after 15 epochs the validation accuracy is only about 0.79.

Your job: change the update rule to SGD with momentum, WITHOUT touching the
learning rate, and watch the same 15 epochs get much further.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X_rest, X_test, y_rest, y_test = train_test_split(
    digits.data / 16, digits.target, test_size=0.2, random_state=0, stratify=digits.target)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.2, random_state=0, stratify=y_rest)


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


learning_rate = 0.01     # do not change this
beta = 0.9               # how much of the old velocity survives each step

rng = np.random.default_rng(0)
params = {"W1": rng.normal(0, np.sqrt(2 / 64), (64, 32)), "b1": np.zeros(32),
          "W2": rng.normal(0, np.sqrt(2 / 32), (32, 10)), "b2": np.zeros(10)}

# One velocity array per parameter array, same shapes, all zeros to begin with.
velocity = {name: np.zeros_like(value) for name, value in params.items()}

for epoch in range(1, 16):
    order = rng.permutation(len(X_train))
    for start in range(0, len(order), 32):
        batch = order[start:start + 32]
        probs, cache = forward(params, X_train[batch])
        grads = backward(params, probs, y_train[batch], cache)
        for name in params:
            # TODO: replace this plain SGD step with momentum:
            #   1. velocity[name] = beta * velocity[name] + grads[name]
            #   2. move the parameter by learning_rate * velocity[name] (downhill)
            params[name] -= learning_rate * grads[name]
    if epoch in (1, 5, 10, 15):
        train_loss = evaluate(params, X_train, y_train)[0]
        val_loss, val_acc = evaluate(params, X_val, y_val)
        print(f"epoch {epoch:2d}   train loss {train_loss:.3f}   val loss {val_loss:.3f}   val accuracy {val_acc:.3f}")

biggest = max(np.abs(v).max() for v in velocity.values())
print(f"\nLargest entry in any velocity array: {biggest:.4f}  (0.0000 means momentum is not being used)")
