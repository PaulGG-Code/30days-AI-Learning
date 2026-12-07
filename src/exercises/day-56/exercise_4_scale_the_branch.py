"""
Lesson 56, Exercise 4: Tame a residual network without normalisation

In the lesson, skip connections alone (h = h + branch(h)) exploded with the
scaled initialisation: every layer roughly doubled the mean square. One
published remedy needs no normalisation at all: make each branch smaller,
h = h + alpha * branch(h), with alpha below 1.

The forward and backward passes below IGNORE alpha, so the script runs as it
is but every row of the table is the same exploding network. Put alpha into
the forward pass, then make the backward pass agree with it. The gradient
check at the top tells you when the two match.
"""
import numpy as np
from sklearn.datasets import load_digits

DEPTH, WIDTH = 32, 64
SCALED = float(np.sqrt(2.0 / WIDTH))
digits = load_digits()
X = digits.data / 16.0
X = (X - X.mean()) / X.std()
X_train, y_train = X[:1400], digits.target[:1400]
X_val, y_val = X[1400:], digits.target[1400:]

def make_weights(std, seed=0):
    rng = np.random.default_rng(seed)
    weights = [rng.normal(0, std, (WIDTH, WIDTH)) for _ in range(DEPTH)]
    return weights, rng.normal(0, np.sqrt(1.0 / WIDTH), (WIDTH, 10))

def forward_backward(weights, W_out, alpha, x, labels):
    """Residual network WITHOUT normalisation: h = h + alpha * relu(h) @ W."""
    h, cache = x, []
    for W in weights:
        mask = h > 0
        a = h * mask
        # TODO 1: scale the branch by alpha:  h = h + alpha * (a @ W)
        h = h + a @ W
        cache.append((a, mask))
    final_scale = float(np.sqrt(np.mean(h ** 2)))
    logits = h @ W_out
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    rows = np.arange(len(labels))
    loss = float(-np.log(probs[rows, labels] + 1e-300).mean())

    d_logits = probs.copy()
    d_logits[rows, labels] -= 1
    d_logits /= len(labels)
    W_out_grad = h.T @ d_logits
    g = d_logits @ W_out.T
    weight_grads = [None] * DEPTH
    for i in reversed(range(DEPTH)):
        a, mask = cache[i]
        # TODO 2: the backward pass must match the forward pass. alpha multiplies
        #         the branch, so it multiplies both the weight gradient and the
        #         gradient sent back through the branch (not the skip's copy of g).
        weight_grads[i] = a.T @ g
        g = g + (g @ weights[i].T) * mask
    return loss, weight_grads, W_out_grad, final_scale

def train(alpha, learning_rate, steps=60, batch_size=32):
    weights, W_out = make_weights(SCALED)
    rng = np.random.default_rng(1)
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(steps):
            batch = rng.integers(0, len(X_train), batch_size)
            loss, grads, W_out_grad, _ = forward_backward(
                weights, W_out, alpha, X_train[batch], y_train[batch])
            if not np.isfinite(loss):
                return None
            for W, grad in zip(weights, grads):
                W -= learning_rate * grad
            W_out -= learning_rate * W_out_grad
        return forward_backward(weights, W_out, alpha, X_val, y_val)[0]

def show(value):
    return "    failed" if value is None else f"{value:>10.2f}"

# A gradient check first: after changing a forward pass, prove the backward pass matches.
# The two numbers printed must agree to about six decimal places. They agree now
# (alpha is ignored everywhere); after TODO 1 alone they will not.
weights, W_out = make_weights(0.05)                   # small weights: nothing explodes
alpha, eps = 0.3, 1e-5
_, grads, _, _ = forward_backward(weights, W_out, alpha, X[:20], digits.target[:20])
weights[5][3, 7] += eps
up = forward_backward(weights, W_out, alpha, X[:20], digits.target[:20])[0]
weights[5][3, 7] -= 2 * eps
down = forward_backward(weights, W_out, alpha, X[:20], digits.target[:20])[0]
numeric = (up - down) / (2 * eps)
print(f"gradient check: backward pass {grads[5][3, 7]:.6f}, by nudging the weight {numeric:.6f}\n")

print("Residual network, scaled init, no normalisation: h = h + alpha * branch(h)")
print(f"{'alpha':>24}{'final scale':>14}{'lr 0.03':>10}{'lr 0.1':>10}")
for label, alpha in [("1 (the lesson's)", 1.0), ("0.5", 0.5),
                     ("1 / sqrt(32) = 0.177", 1 / np.sqrt(DEPTH)), ("0.05", 0.05)]:
    weights, W_out = make_weights(SCALED)
    scale = forward_backward(weights, W_out, alpha, X_val, y_val)[3]
    print(f"{label:>24}{scale:>14.1f}{show(train(alpha, 0.03))}{show(train(alpha, 0.1))}")
# TODO 3: once the table shows different rows, read it. Which alpha keeps the
#         final scale near the input's scale (about 1)? Which ones learn?
