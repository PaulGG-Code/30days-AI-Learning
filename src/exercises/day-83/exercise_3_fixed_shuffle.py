"""
Lesson 83, Exercise 3: Scramble the patches the same way for every image

The lesson shuffled the patches DIFFERENTLY for each image, and accuracy fell from
0.940 to about 0.6. Here you shuffle them the SAME way for every image: each
patch always moves to the same new slot. To a person the images are now
unreadable. What happens to the model?

The script runs as it is and prints the two results from the lesson. The third
line is a placeholder until you complete the TODOs.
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


def shuffle_each_image(x, rng):
    return np.stack([row[rng.permutation(N)] for row in x])


shuffler = np.random.default_rng(4)
_, acc_ordered = train(x_train, x_test)
_, acc_each = train(shuffle_each_image(x_train, shuffler), shuffle_each_image(x_test, shuffler))

# TODO 1: make ONE fixed random order of the 16 patch slots:
#             fixed = np.random.default_rng(7).permutation(N)
#         and apply it to every image of both sets. x_train has shape (1400, 16, 4), so
#         x_train[:, fixed] reorders the patch axis the same way for all images.
# TODO 2: train on the reordered training set, test on the reordered test set, and put
#         the accuracy in acc_fixed.
# TODO 3: before you run it, write down your guess: closer to 0.94 or to 0.6?
acc_fixed = None

print("Accuracy on 397 held-out digits:")
print(f"   patches in their true order               {acc_ordered:.3f}")
print(f"   a different shuffle for every image       {acc_each:.3f}")
if acc_fixed is None:
    print("   the same shuffle for every image          (not done yet: complete the TODOs)")
else:
    print(f"   the same shuffle for every image          {acc_fixed:.3f}")
