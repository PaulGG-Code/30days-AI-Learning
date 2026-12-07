"""
Lesson 57, Exercise 3: Find the bug with a gradient check

The lesson's network on the lesson's three rings, with ONE wrong line in the
backward pass. It runs, the loss at the start is right, and it even learns
something, which is what makes this kind of bug dangerous.

Your job: write the gradient check, use it to see which layer's gradients are
wrong, and fix the line. The script runs as it is; the check prints "nan"
until you write it.
"""
import numpy as np

N_CLASSES, HIDDEN = 3, 32

# --- The lesson's data: three noisy rings, one class per ring ---------------------------
def make_rings(n_per_class, rng):
    labels = np.repeat(np.arange(N_CLASSES), n_per_class)
    radius = 100.0 * (labels + 1) + rng.normal(0, 18, len(labels))
    angle = rng.uniform(0, 2 * np.pi, len(labels))
    points = np.column_stack([500 + radius * np.cos(angle), 300 + radius * np.sin(angle)])
    order = rng.permutation(len(labels))
    return points[order], labels[order]

data_rng = np.random.default_rng(0)
raw_train, y_train = make_rings(200, data_rng)
raw_val, y_val = make_rings(100, data_rng)
mean, std = raw_train.mean(axis=0), raw_train.std(axis=0)
x_train, x_val = (raw_train - mean) / std, (raw_val - mean) / std

def init_params(rng):
    return {"W1": rng.normal(0, np.sqrt(2 / 2), (2, HIDDEN)), "b1": np.zeros(HIDDEN),
            "W2": rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, HIDDEN)), "b2": np.zeros(HIDDEN),
            "W3": rng.normal(0, 0.01, (HIDDEN, N_CLASSES)), "b3": np.zeros(N_CLASSES)}

# --- The network. One line of the backward pass is wrong. -------------------------------
def forward_backward(p, x, y):
    h1 = np.maximum(x @ p["W1"] + p["b1"], 0)
    h2 = np.maximum(h1 @ p["W2"] + p["b2"], 0)
    logits = h2 @ p["W3"] + p["b3"]
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = float(-np.log(probs[rows, y] + 1e-300).mean())
    accuracy = float((probs.argmax(axis=1) == y).mean())

    d3 = probs.copy()
    d3[rows, y] -= 1
    d3 /= len(y)
    d2 = (d3 @ p["W3"].T) * (h2 > 0)
    d1 = (d2 @ p["W2"].T) * (h2 > 0)
    grads = {"W3": h2.T @ d3, "b3": d3.sum(axis=0), "W2": h1.T @ d2, "b2": d2.sum(axis=0),
             "W1": x.T @ d1, "b1": d1.sum(axis=0)}
    return loss, accuracy, grads

def gradient_check(p, x, y, rng, eps=1e-5, n_entries=8):
    """Largest relative error between backprop and finite differences, per weight matrix."""
    # TODO 1: get the backprop gradients:  grads = forward_backward(p, x, y)[2]
    # TODO 2: for each of "W1", "W2", "W3", pick n_entries random positions (i, j).
    #         For each: add eps to p[name][i, j] and compute the loss; subtract eps
    #         and compute the loss; PUT THE OLD VALUE BACK; then
    #             numeric  = (loss_up - loss_down) / (2 * eps)
    #             analytic = grads[name][i, j]
    #             error    = abs(numeric - analytic) / (abs(numeric) + abs(analytic) + 1e-12)
    #         Store the largest error for each matrix in the dictionary `worst`.
    return {"W1": float("nan"), "W2": float("nan"), "W3": float("nan")}   # placeholder

# TODO 3: run the script. The check tells you which matrices have wrong gradients.
#         The backward pass runs from the output towards the input, so the bug is
#         just before the first matrix that fails. Find the line and fix it.

def train(p, lr=0.3, steps=600, batch_size=64, seed=2):
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        batch = rng.choice(len(x_train), size=batch_size, replace=False)
        grads = forward_backward(p, x_train[batch], y_train[batch])[2]
        for name in p:
            p[name] -= lr * grads[name]

p = init_params(np.random.default_rng(1))
print(f"loss at start: {forward_backward(p, x_train, y_train)[0]:.3f}   (log(3) = {np.log(3):.3f})")
check = gradient_check(p, x_train[:20], y_train[:20], np.random.default_rng(3))
print("gradient check, largest relative error:  "
      + "   ".join(f"{name} {err:.0e}" for name, err in check.items()))
train(p)
loss, train_acc, _ = forward_backward(p, x_train, y_train)
print(f"after 600 steps: training loss {loss:.3f}, training accuracy {train_acc:.2f}, "
      f"validation accuracy {forward_backward(p, x_val, y_val)[1]:.2f}")
