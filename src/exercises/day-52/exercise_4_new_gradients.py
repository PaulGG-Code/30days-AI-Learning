"""
Lesson 52, Exercise 4: Two new pieces, two new gradients

The lesson's network has been changed in two places (marked CHANGED):

  1. the hidden layer uses tanh instead of ReLU
  2. the loss has a penalty on large weights added to it:
         0.5 * lam * (sum of squares of W1 and W2)

The forward pass and the loss are already updated. The backward pass is NOT:
it still has the ReLU rule and knows nothing about the penalty, so the
gradient check at the bottom fails. Derive the two new rules and fix it.
"""
import numpy as np

rng = np.random.default_rng(0)
N, D, H, K = 6, 4, 5, 3
X = rng.normal(0, 1, (N, D))
Y = np.eye(K)[np.array([0, 2, 1, 2, 0, 1])]
start = {"W1": rng.normal(0, 0.7, (D, H)), "b1": rng.normal(0, 0.1, H),
         "W2": rng.normal(0, 0.7, (H, K)), "b2": rng.normal(0, 0.1, K)}

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.tanh(z1)                              # CHANGED: tanh instead of ReLU
    z2 = a1 @ params["W2"] + params["b2"]
    return softmax(z2), (X, z1, a1)

def loss_of(params, lam):
    probs = forward(params, X)[0]
    data_loss = -np.mean(np.sum(Y * np.log(probs), axis=1))
    penalty = 0.5 * lam * ((params["W1"] ** 2).sum() + (params["W2"] ** 2).sum())   # CHANGED: new term
    return data_loss + penalty

def backward(params, probs, Y, cache, lam):
    X, z1, a1 = cache
    dz2 = (probs - Y) / len(X)
    dW2 = a1.T @ dz2
    db2 = dz2.sum(axis=0)
    da1 = dz2 @ params["W2"].T
    # TODO 1: this is the ReLU rule. For a = tanh(z) the slope is 1 - a ** 2
    #         (Lesson 38 used it as `1 - t * t`). An elementwise function
    #         multiplies the incoming gradient by its own slope, entry by entry.
    dz1 = da1 * (z1 > 0)
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0)
    # TODO 2: the penalty adds 0.5 * lam * W[i, j] ** 2 to the loss for every
    #         weight. What is the slope of that with respect to W[i, j]? Add it
    #         to dW1 and dW2. (The biases are not penalised.)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

def gradient_check(params, lam, eps=1e-5):
    """Largest relative error between backward() and central differences, per array."""
    grads = backward(params, forward(params, X)[0], Y, forward(params, X)[1], lam)
    errors = {}
    for name, array in params.items():
        numeric = np.zeros_like(array)
        for index in np.ndindex(array.shape):
            original = array[index]
            array[index] = original + eps
            up = loss_of(params, lam)
            array[index] = original - eps
            down = loss_of(params, lam)
            array[index] = original
            numeric[index] = (up - down) / (2 * eps)
        errors[name] = np.abs(grads[name] - numeric).max() / (np.abs(grads[name]).max() + np.abs(numeric).max())
    return errors

print("gradient check with lam = 0.1 (below 1e-7 is a pass):")
for name, error in gradient_check({k: v.copy() for k, v in start.items()}, lam=0.1).items():
    print(f"   {name}: {error:.1e}   {'pass' if error < 1e-7 else 'FAIL'}")

# TODO 3: once all four pass, train for 500 steps of gradient descent
#         (learning rate 0.5) from `start`, once with lam = 0.0 and once with
#         lam = 0.01. Print for each: the data loss (call loss_of with lam=0
#         on the trained weights) and the L2 norm of W1 and W2 together.
#         Done: four passes above, and the penalised run has clearly smaller weights.
