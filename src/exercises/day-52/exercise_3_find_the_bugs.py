"""
Lesson 52, Exercise 3: Find the bugs with a gradient check

Below is the lesson's tiny network (4 inputs -> 5 ReLU units -> 3 classes)
with a backward pass written by a colleague. It runs without error and
training with it makes the loss fall. It contains TWO bugs.

Do not hunt for them by staring. Write the gradient check first, read which
arrays fail, and let that pattern tell you where to look.
"""
import numpy as np

rng = np.random.default_rng(0)
N, D, H, K = 6, 4, 5, 3                           # examples, inputs, hidden units, classes
X = rng.normal(0, 1, (N, D))
Y = np.eye(K)[np.array([0, 2, 1, 2, 0, 1])]       # one-hot labels, (6, 3)
params = {"W1": rng.normal(0, 0.7, (D, H)), "b1": rng.normal(0, 0.1, H),
          "W2": rng.normal(0, 0.7, (H, K)), "b2": rng.normal(0, 0.1, K)}

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.maximum(0, z1)                        # ReLU
    z2 = a1 @ params["W2"] + params["b2"]
    return softmax(z2), (X, z1, a1)

def loss_of(params):
    probs = forward(params, X)[0]
    return -np.mean(np.sum(Y * np.log(probs), axis=1))

def backward(params, probs, Y, cache):
    """A colleague's backward pass. It runs. Is it right?"""
    X, z1, a1 = cache
    dz2 = (probs - Y) / len(X)
    dW2 = a1.T @ dz2
    db2 = dz2.mean(axis=0)
    da1 = dz2 @ params["W2"].T
    dz1 = da1 * (a1 >= 0)
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

probs, cache = forward(params, X)
grads = backward(params, probs, Y, cache)
print(f"loss = {loss_of(params):.6f}")
for name in params:
    print(f"   backprop gradient for {name}: shape {grads[name].shape}, largest entry {np.abs(grads[name]).max():.4f}")

# TODO 1: write numeric_gradient(array, eps=1e-5). For every entry of `array`
#         (np.ndindex(array.shape) gives every index): add eps, call
#         loss_of(params); subtract eps, call it again; restore the entry;
#         store (up - down) / (2 * eps). `array` is one of the arrays inside
#         `params`, so changing it in place changes the model.

# TODO 2: write relative_error(a, b):
#         largest |a - b|, divided by (largest |a| + largest |b|).

# TODO 3: print the relative error for W1, b1, W2 and b2. Below 1e-7 is a
#         pass. Which arrays fail? What does that say about where each bug is?

# TODO 4: fix the two bugs in backward() and run the check again.
#         Done: all four relative errors are below 1e-7.
print("\ngradient check: not written yet (complete the TODOs)")
