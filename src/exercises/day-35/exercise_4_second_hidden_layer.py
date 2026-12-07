"""
Lesson 35, Exercise 4: Add a second hidden layer

The network is now 64 -> 32 -> 16 -> 10: two hidden layers instead of one.
The forward pass is already written. The backward pass only computes the
gradients of the LAST layer (W3, b3); the others are left at zero, so the first
two layers never change and the network learns far less than it could.

Your job: finish backward() by applying the chain rule two more times.
The gradient check below tells you when every gradient is right.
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
        "W2": rng.normal(0, np.sqrt(2 / 32), (32, 16)), "b2": np.zeros(16),
        "W3": rng.normal(0, np.sqrt(2 / 16), (16, 10)), "b3": np.zeros(10),
    }


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]       # (N, 32)
    a1 = np.maximum(z1, 0)
    z2 = a1 @ params["W2"] + params["b2"]      # (N, 16)
    a2 = np.maximum(z2, 0)
    z3 = a2 @ params["W3"] + params["b3"]      # (N, 10)
    return softmax(z3), (X, z1, a1, z2, a2)


def cross_entropy(probs, Y):
    return -np.mean(np.log((probs * Y).sum(axis=1) + 1e-12))


def backward(params, probs, Y, cache):
    X, z1, a1, z2, a2 = cache
    N = X.shape[0]
    grads = {name: np.zeros_like(value) for name, value in params.items()}

    # Last layer: exactly as in the lesson, with a2 playing the part of a1.
    dz3 = (probs - Y) / N                      # (N, 10)
    grads["W3"] = a2.T @ dz3                   # (16, 10)
    grads["b3"] = dz3.sum(axis=0)              # (10,)

    # TODO 1: pass the gradient back through W3 and the second ReLU to get dz2 (N, 16),
    #         then fill in grads["W2"] (32, 16) and grads["b2"] (16,).

    # TODO 2: pass the gradient back through W2 and the first ReLU to get dz1 (N, 32),
    #         then fill in grads["W1"] (64, 32) and grads["b1"] (32,).

    return grads


def numeric_gradient(params, name, index, X, Y, eps=1e-5):
    original = params[name][index]
    params[name][index] = original + eps
    loss_plus = cross_entropy(forward(params, X)[0], Y)
    params[name][index] = original - eps
    loss_minus = cross_entropy(forward(params, X)[0], Y)
    params[name][index] = original
    return (loss_plus - loss_minus) / (2 * eps)


# --- Gradient check on 20 images ----------------------------------------------
params = init_params()
X_small, Y_small = X_train[:20], one_hot(y_train[:20])
probs, cache = forward(params, X_small)
grads = backward(params, probs, Y_small, cache)

print("Gradient check (backprop vs finite differences):")
checks = [("W1", (27, 3)), ("b1", (3,)), ("W2", (3, 5)), ("b2", (5,)), ("W3", (5, 7)), ("b3", (7,))]
for name, index in checks:
    numeric = numeric_gradient(params, name, index, X_small, Y_small)
    backprop = grads[name][index]
    agree = abs(backprop - numeric) < 1e-7
    print(f"  {name}{list(index)}: backprop {backprop:+.8f}   numeric {numeric:+.8f}   "
          f"{'OK' if agree else 'DIFFERENT'}")

# --- Train --------------------------------------------------------------------
rng = np.random.default_rng(0)
Y_train = one_hot(y_train)
for epoch in range(1, 31):
    order = rng.permutation(len(X_train))
    for start in range(0, len(order), 32):
        batch = order[start:start + 32]
        probs, cache = forward(params, X_train[batch])
        grads = backward(params, probs, Y_train[batch], cache)
        for name in params:
            params[name] -= 0.1 * grads[name]
    if epoch % 10 == 0:
        loss = cross_entropy(forward(params, X_train)[0], Y_train)
        test_accuracy = np.mean(forward(params, X_test)[0].argmax(axis=1) == y_test)
        print(f"epoch {epoch}: training loss {loss:.4f}, test accuracy {test_accuracy:.3f}")
