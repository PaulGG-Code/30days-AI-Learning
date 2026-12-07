"""
Lesson 56, part 2: which 32-layer designs actually learn?

signal_through_deep_layers.py measured activation and gradient scales at
initialisation. A healthy scale is necessary; is it enough? Here we train the
same 32-layer, 64-wide network on the 8x8 digits with plain gradient descent,
for only 60 steps, and look at the validation loss. A model that has learned
nothing scores log(10) = 2.303.

Same five designs as part 1 (branch(u) = relu(u) @ W):
  plain      h = branch(h)                 residual   h = h + branch(h)
  norm       h = branch(norm(h))           pre-norm   h = h + branch(norm(h))
                                           post-norm  h = norm(h + branch(h))
"""
import numpy as np
from sklearn.datasets import load_digits

DEPTH, WIDTH = 32, 64
SKIP = ("residual", "pre-norm", "post-norm")
SMALL, SCALED = 0.05, float(np.sqrt(2.0 / WIDTH))

digits = load_digits()
X = digits.data / 16.0
X = (X - X.mean()) / X.std()
X_train, y_train = X[:1400], digits.target[:1400]
X_val, y_val = X[1400:], digits.target[1400:]


def layer_norm(x):
    centred = x - x.mean(axis=1, keepdims=True)
    std = np.sqrt((centred ** 2).mean(axis=1, keepdims=True)) + 1e-5
    return centred / std, std


def layer_norm_backward(grad, normed, std):
    grad = grad - grad.mean(axis=1, keepdims=True)
    return (grad - normed * (grad * normed).mean(axis=1, keepdims=True)) / std


def make_weights(std, seed=0):
    rng = np.random.default_rng(seed)
    weights = [rng.normal(0, std, (WIDTH, WIDTH)) for _ in range(DEPTH)]
    return weights, rng.normal(0, np.sqrt(1.0 / WIDTH), (WIDTH, 10))


def forward_backward(weights, W_out, design, x, labels):
    """The same passes as part 1, without the measuring. Returns the loss, the
    gradients, and every layer's output (used at the end of this file)."""
    h, cache, hidden = x, [], []
    for W in weights:
        u, normed, std = h, None, None
        if design in ("norm", "pre-norm"):
            u, std = layer_norm(h)
            normed = u
        mask = u > 0
        a = u * mask
        out = a @ W
        if design in SKIP:
            out = h + out
        if design == "post-norm":
            out, std = layer_norm(out)
            normed = out
        cache.append((a, mask, normed, std))
        h = out
        hidden.append(h)
    if design == "pre-norm":
        h, final_std = layer_norm(h)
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
    if design == "pre-norm":
        g = layer_norm_backward(g, h, final_std)
    weight_grads = [None] * DEPTH
    for i in reversed(range(DEPTH)):
        a, mask, normed, std = cache[i]
        if design == "post-norm":
            g = layer_norm_backward(g, normed, std)
        weight_grads[i] = a.T @ g
        back = (g @ weights[i].T) * mask
        if design in ("norm", "pre-norm"):
            back = layer_norm_backward(back, normed, std)
        g = g + back if design in SKIP else back
    return loss, weight_grads, W_out_grad, hidden


def train(design, std, learning_rate, steps=60, batch_size=32):
    """Plain gradient descent from a fixed seed. Returns the validation loss,
    or None if the loss stopped being a finite number on the way."""
    weights, W_out = make_weights(std)
    rng = np.random.default_rng(1)
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(steps):
            batch = rng.integers(0, len(X_train), batch_size)
            loss, grads, W_out_grad, _ = forward_backward(
                weights, W_out, design, X_train[batch], y_train[batch])
            if not np.isfinite(loss):
                return None
            for W, grad in zip(weights, grads):
                W -= learning_rate * grad
            W_out -= learning_rate * W_out_grad
        return forward_backward(weights, W_out, design, X_val, y_val)[0]


def show(value):
    return "   failed" if value is None else f"{value:>9.2f}"


print("Validation loss after 60 steps. Guessing scores 2.30; lower is better.\n")
print("1. The same recipe for every design: learning rate 0.03")
for label, design, std in [("plain, std 0.05", "plain", SMALL),
                           ("plain, scaled init", "plain", SCALED),
                           ("norm, scaled init", "norm", SCALED),
                           ("residual, std 0.05", "residual", SMALL),
                           ("pre-norm, std 0.05", "pre-norm", SMALL),
                           ("post-norm, std 0.05", "post-norm", SMALL)]:
    print(f"   {label:<23}{show(train(design, std, 0.03))}")

print("\n2. Change ONE thing about the recipe. Which wiring still learns?")
print("   " + " " * 23 + f"{'lr 0.3':>9}{'scaled init':>14}")
for design in ("residual", "pre-norm", "post-norm"):
    print(f"   {design:<23}{show(train(design, SMALL, 0.3))}"
          f"{show(train(design, SCALED, 0.03)):>14}")


def similarity(h):
    """Mean cosine similarity between the vectors of DIFFERENT examples."""
    unit = h / np.linalg.norm(h, axis=1, keepdims=True)
    cos = unit @ unit.T
    n = len(h)
    return float((cos.sum() - n) / (n * (n - 1)))


print("\n3. Can the network still tell two digits apart? Similarity of different")
print("   digits' vectors at initialisation (1.00 = identical, nothing left to learn from)")
print("   " + " " * 23 + f"{'input':>9}{'L8':>9}{'L16':>9}{'L32':>9}")
for label, design, std in [("plain, scaled init", "plain", SCALED),
                           ("norm, scaled init", "norm", SCALED),
                           ("residual, std 0.05", "residual", SMALL),
                           ("pre-norm, std 0.05", "pre-norm", SMALL),
                           ("post-norm, std 0.05", "post-norm", SMALL),
                           ("pre-norm, scaled init", "pre-norm", SCALED),
                           ("post-norm, scaled init", "post-norm", SCALED)]:
    weights, W_out = make_weights(std)
    hidden = forward_backward(weights, W_out, design, X_val[:100], y_val[:100])[3]
    print(f"   {label:<23}{similarity(X_val[:100]):>9.2f}"
          + "".join(f"{similarity(hidden[i]):>9.2f}" for i in (7, 15, 31)))
