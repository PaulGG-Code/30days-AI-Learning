"""
Lesson 83, Exercise 4: Fewer image tokens, by pooling

A language model pays for every image token. One common remedy is to merge
neighbouring patch vectors before they reach the language model. How much of the
image survives?

Here the lesson's trained model plays the vision encoder. For each image it gives
16 patch vectors of 24 numbers. A simple linear classifier stands in for whatever
reads those vectors next, and is given:

    16 tokens   all the patch vectors                          (16 x 24 numbers)
     4 tokens   each 2x2 block of NEIGHBOURING patches averaged ( 4 x 24 numbers)
     1 token    all 16 patch vectors averaged                   ( 1 x 24 numbers)

The script runs as it is. The 4-token line is a placeholder until you write
pool_2x2, and the 1-token line until you write pool_all.
"""
import numpy as np
from sklearn.datasets import load_digits

PATCH, D, HIDDEN = 2, 24, 64

# --- Data and patches, exactly as in the lesson -------------------------------------------
digits = load_digits()
images = digits.images / 16.0
labels = digits.target
order = np.random.default_rng(0).permutation(len(images))
train_idx, test_idx = order[:1400], order[1400:]


def patchify(imgs, patch):
    count, height, width = imgs.shape
    rows, cols = height // patch, width // patch
    grid = imgs.reshape(count, rows, patch, cols, patch).transpose(0, 1, 3, 2, 4)
    return grid.reshape(count, rows * cols, patch * patch)


patches = patchify(images, PATCH)                  # (1797, 16, 4)
N = patches.shape[1]


# --- The lesson's model: patch embedding + positions + one attention layer + ReLU + mean ----
def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def flat(a):
    return a.reshape(-1, a.shape[-1])


def init_params(rng):
    scale = D ** -0.5
    return {
        "E": rng.normal(0, 0.5, (PATCH * PATCH, D)), "pos": np.zeros((N, D)),
        "Wq": rng.normal(0, scale, (D, D)), "Wk": rng.normal(0, scale, (D, D)),
        "Wv": rng.normal(0, scale, (D, D)),
        "W1": rng.normal(0, scale, (D, HIDDEN)), "b1": np.zeros(HIDDEN),
        "W2": rng.normal(0, HIDDEN ** -0.5, (HIDDEN, 10)), "b2": np.zeros(10),
    }


def forward(p, x):
    tokens = x @ p["E"] + p["pos"]
    Q, K, V = tokens @ p["Wq"], tokens @ p["Wk"], tokens @ p["Wv"]
    weights = softmax(Q @ K.transpose(0, 2, 1) / np.sqrt(D))
    mixed = tokens + weights @ V
    hidden = np.maximum(mixed @ p["W1"] + p["b1"], 0)
    pooled = hidden.mean(axis=1)
    return pooled @ p["W2"] + p["b2"], (x, tokens, Q, K, V, weights, mixed, hidden, pooled)


def loss_and_grads(p, x, y):
    logits, (x, tokens, Q, K, V, weights, mixed, hidden, pooled) = forward(p, x)
    probs = softmax(logits)
    batch = len(y)
    loss = -np.log(probs[np.arange(batch), y]).mean()
    g = {}
    d_logits = probs.copy()
    d_logits[np.arange(batch), y] -= 1
    d_logits /= batch
    g["W2"], g["b2"] = pooled.T @ d_logits, d_logits.sum(axis=0)
    d_hidden = (d_logits @ p["W2"].T)[:, None, :] / N * (hidden > 0)
    g["W1"], g["b1"] = flat(mixed).T @ flat(d_hidden), d_hidden.sum(axis=(0, 1))
    d_mixed = d_hidden @ p["W1"].T
    d_weights = d_mixed @ V.transpose(0, 2, 1)
    d_V = weights.transpose(0, 2, 1) @ d_mixed
    d_scores = weights * (d_weights - (d_weights * weights).sum(axis=-1, keepdims=True)) / np.sqrt(D)
    d_Q, d_K = d_scores @ K, d_scores.transpose(0, 2, 1) @ Q
    for name, d in (("Wq", d_Q), ("Wk", d_K), ("Wv", d_V)):
        g[name] = flat(tokens).T @ flat(d)
    d_tokens = d_mixed + d_Q @ p["Wq"].T + d_K @ p["Wk"].T + d_V @ p["Wv"].T
    g["E"], g["pos"] = flat(x).T @ flat(d_tokens), d_tokens.sum(axis=0)
    return loss, g


def train(x_train, x_test, steps=400, lr=0.03, seed=0):
    """Train on x_train, return the parameters and the accuracy on x_test."""
    rng = np.random.default_rng(seed)
    p = init_params(rng)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    y_train, y_test = labels[train_idx], labels[test_idx]
    for step in range(1, steps + 1):
        rows = rng.integers(0, len(x_train), 32)
        loss, g = loss_and_grads(p, x_train[rows], y_train[rows])
        rate = lr * (1 - step / (steps + 1))
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
            p[k] -= rate * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
    return p, (forward(p, x_test)[0].argmax(axis=1) == y_test).mean()


x_train, x_test = patches[train_idx], patches[test_idx]
encoder, accuracy = train(x_train, x_test)
print(f"encoder trained: its own classifier scores {accuracy:.3f}")

# The encoder's output: one vector per patch, after attention ("mixed" in the lesson).
vectors = forward(encoder, patches)[1][6]            # (1797, 16, 24)


def pool_2x2(v):
    """(count, 16, 24) -> (count, 4, 24): average each 2x2 block of neighbouring patches.

    TODO 1: the 16 patches are a 4x4 grid read row by row, so patches 0, 1, 4 and 5
    are neighbours (NOT 0, 1, 2, 3). Reshape to (count, 2, 2, 2, 2, 24), which
    splits the rows and the columns of the grid in two, then take the mean over
    the two inner axes (axis 2 and axis 4) and reshape to (count, 4, 24).
    """
    return None


def pool_all(v):
    """(count, 16, 24) -> (count, 1, 24): TODO 2: average all 16 patch vectors."""
    return None


def reader_accuracy(tokens):
    """Fit a linear classifier on the tokens of the training images, score the test images.

    Least squares towards one-hot targets, with a small penalty (ridge): one solve, no loop.
    """
    features = tokens.reshape(len(tokens), -1)
    features = np.concatenate([features, np.ones((len(features), 1))], axis=1)    # a bias column
    targets = np.eye(10)[labels]
    a, b = features[train_idx], targets[train_idx]
    weights = np.linalg.solve(a.T @ a + 0.01 * np.eye(a.shape[1]), a.T @ b)
    return ((features[test_idx] @ weights).argmax(axis=1) == labels[test_idx]).mean()


print("\ntokens per image   numbers per image   reader accuracy")
for name, tokens in (("16", vectors), (" 4", pool_2x2(vectors)), (" 1", pool_all(vectors))):
    if tokens is None:
        print(f"      {name}            (not done yet: complete the TODO)")
    else:
        print(f"      {name} {tokens.shape[1] * tokens.shape[2]:>18} {reader_accuracy(tokens):>18.3f}")
