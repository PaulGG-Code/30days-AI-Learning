"""
Lesson 83 Example: An image as a sequence of patches (a one-layer vision transformer in numpy)

A transformer reads a sequence of vectors. An image is a grid of numbers. This file
turns the grid into a sequence and trains a small model on it:

  1. cut each 8x8 digit into sixteen 2x2 patches and flatten each patch
  2. one linear layer turns a patch (4 numbers) into a vector of the model's width
  3. add a learned position vector, so the model knows where each patch came from
  4. ONE self-attention layer (lesson 40) relates every patch to every other
  5. a small ReLU layer, the average over the patches, and a linear classifier

Gradients are written by hand and verified with a numerical gradient check. Then one
measurement: the same model trained on patches in their true order, without its
position vectors, and on patches shuffled differently for every image. Last, the
shapes when a language model "sees" an image, and what a picture costs in tokens.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

PATCH = 2          # patch side in pixels
D = 24             # the model's width: every patch becomes a vector of D numbers
HIDDEN = 64        # size of the ReLU layer after attention

# --- 1. The image is a grid of numbers --------------------------------------------------
digits = load_digits()
images = digits.images / 16.0                     # (1797, 8, 8), brightness 0..1
labels = digits.target
order = np.random.default_rng(0).permutation(len(images))
train_idx, test_idx = order[:1400], order[1400:]

print("One image is a grid of numbers:", images[0].shape)
print((images[0] * 16).astype(int))


def patchify(imgs, patch):
    """(count, 8, 8) images -> (count, number of patches, patch*patch) flattened patches."""
    count, height, width = imgs.shape
    rows, cols = height // patch, width // patch
    grid = imgs.reshape(count, rows, patch, cols, patch)       # split both axes
    grid = grid.transpose(0, 1, 3, 2, 4)                       # (count, rows, cols, patch, patch)
    return grid.reshape(count, rows * cols, patch * patch)     # read patches left to right, top to bottom


patches = patchify(images, PATCH)
N = patches.shape[1]                              # number of patches = sequence length
print(f"\nCut into {PATCH}x{PATCH} patches: {images.shape} -> {patches.shape}"
      f"   ({N} patches of {PATCH * PATCH} pixels)")
print("patch 5 of image 0 (row 1, column 1 of the patch grid):", (patches[0, 5] * 16).astype(int))


# --- 2. The model ---------------------------------------------------------------------------
def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def flat(a):
    """(batch, N, size) -> (batch * N, size): every patch of every image as one row."""
    return a.reshape(-1, a.shape[-1])


def init_params(rng):
    scale = D ** -0.5
    return {
        "E": rng.normal(0, 0.5, (PATCH * PATCH, D)),     # patch embedding: one linear layer
        "pos": np.zeros((N, D)),                         # learned position vectors, one per patch slot
        "Wq": rng.normal(0, scale, (D, D)),              # attention: query, key, value
        "Wk": rng.normal(0, scale, (D, D)),
        "Wv": rng.normal(0, scale, (D, D)),
        "W1": rng.normal(0, scale, (D, HIDDEN)), "b1": np.zeros(HIDDEN),
        "W2": rng.normal(0, HIDDEN ** -0.5, (HIDDEN, 10)), "b2": np.zeros(10),
    }


def forward(p, x):
    """x: (batch, N, pixels per patch) -> logits (batch, 10) and the values backward() needs."""
    tokens = x @ p["E"] + p["pos"]                       # (batch, N, D): the image as a sequence
    Q, K, V = tokens @ p["Wq"], tokens @ p["Wk"], tokens @ p["Wv"]
    weights = softmax(Q @ K.transpose(0, 2, 1) / np.sqrt(D))   # (batch, N, N), no mask: every patch sees all
    mixed = tokens + weights @ V                         # residual connection
    hidden = np.maximum(mixed @ p["W1"] + p["b1"], 0)    # ReLU layer, applied to every patch
    pooled = hidden.mean(axis=1)                         # (batch, HIDDEN): average over the patches
    logits = pooled @ p["W2"] + p["b2"]
    return logits, (x, tokens, Q, K, V, weights, mixed, hidden, pooled)


def loss_and_grads(p, x, y, use_pos=True):
    logits, (x, tokens, Q, K, V, weights, mixed, hidden, pooled) = forward(p, x)
    probs = softmax(logits)
    batch = len(y)
    loss = -np.log(probs[np.arange(batch), y]).mean()    # cross-entropy (lesson 54)
    g = {}
    d_logits = probs.copy()
    d_logits[np.arange(batch), y] -= 1
    d_logits /= batch
    g["W2"], g["b2"] = pooled.T @ d_logits, d_logits.sum(axis=0)
    d_hidden = (d_logits @ p["W2"].T)[:, None, :] / N * (hidden > 0)   # un-pool, then back through ReLU
    g["W1"] = flat(mixed).T @ flat(d_hidden)
    g["b1"] = d_hidden.sum(axis=(0, 1))
    d_mixed = d_hidden @ p["W1"].T
    d_weights = d_mixed @ V.transpose(0, 2, 1)
    d_V = weights.transpose(0, 2, 1) @ d_mixed
    d_scores = weights * (d_weights - (d_weights * weights).sum(axis=-1, keepdims=True)) / np.sqrt(D)
    d_Q, d_K = d_scores @ K, d_scores.transpose(0, 2, 1) @ Q
    for name, d in (("Wq", d_Q), ("Wk", d_K), ("Wv", d_V)):
        g[name] = flat(tokens).T @ flat(d)
    d_tokens = d_mixed + d_Q @ p["Wq"].T + d_K @ p["Wk"].T + d_V @ p["Wv"].T
    g["E"] = flat(x).T @ flat(d_tokens)
    g["pos"] = d_tokens.sum(axis=0) if use_pos else np.zeros((N, D))
    return loss, g


# --- 3. Check the hand-written gradients against finite differences -------------------------
check = init_params(np.random.default_rng(1))
check["pos"] = np.random.default_rng(2).normal(0, 0.3, (N, D))
xb, yb = patches[train_idx[:8]], labels[train_idx[:8]]
_, grads = loss_and_grads(check, xb, yb)
worst = 0.0
for name in check:
    values = check[name].reshape(-1)                     # a view: changing it changes the parameter
    for i in np.random.default_rng(3).choice(values.size, min(5, values.size), replace=False):
        old = values[i]
        values[i] = old + 1e-6
        up = loss_and_grads(check, xb, yb)[0]
        values[i] = old - 1e-6
        down = loss_and_grads(check, xb, yb)[0]
        values[i] = old
        numeric = (up - down) / 2e-6
        worst = max(worst, abs(numeric - grads[name].reshape(-1)[i]) / (abs(numeric) + 1e-8))
print(f"\nGradient check: largest relative difference over {len(check)} parameter arrays = {worst:.1e}")


# --- 4. Train, and measure what position is worth -----------------------------------------
def shuffle_each_image(x, rng):
    """Give every image its own random patch order: the content stays, the layout is lost."""
    return np.stack([row[rng.permutation(N)] for row in x])


def train(x_train, x_test, use_pos=True, steps=600, lr=0.02, seed=0):
    rng = np.random.default_rng(seed)
    p = init_params(rng)
    m = {k: np.zeros_like(v) for k, v in p.items()}      # Adam (lesson 36)
    v = {k: np.zeros_like(v) for k, v in p.items()}
    y_train, y_test = labels[train_idx], labels[test_idx]
    for step in range(1, steps + 1):
        rows = rng.integers(0, len(x_train), 32)                  # a mini-batch of 32 images
        rate = lr * (1 - step / (steps + 1))                      # learning rate falls to zero
        loss, g = loss_and_grads(p, x_train[rows], y_train[rows], use_pos)
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
            p[k] -= rate * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
    accuracy = (forward(p, x_test)[0].argmax(axis=1) == y_test).mean()
    return p, accuracy


x_train, x_test = patches[train_idx], patches[test_idx]
shuffler = np.random.default_rng(4)
model, acc_ordered = train(x_train, x_test)
_, acc_no_pos = train(x_train, x_test, use_pos=False)
_, acc_shuffled = train(shuffle_each_image(x_train, shuffler), shuffle_each_image(x_test, shuffler))
n_params = sum(v.size for v in model.values())
print(f"\nModel: {n_params} parameters. Accuracy on {len(test_idx)} held-out digits:")
print(f"   patches in order, with position vectors      {acc_ordered:.3f}")
print(f"   patches in order, position vectors removed   {acc_no_pos:.3f}")
print(f"   patches shuffled per image                   {acc_shuffled:.3f}")
print("   (guessing would score 0.100)")

# An honest baseline: a linear classifier on the 64 raw pixels, no patches, no attention.
flat_pixels = images.reshape(len(images), -1)
baseline = LogisticRegression(max_iter=2000).fit(flat_pixels[train_idx], labels[train_idx])
print(f"   logistic regression on the raw pixels        {baseline.score(flat_pixels[test_idx], labels[test_idx]):.3f}")

# --- 5. How a language model "sees": encoder -> projector -> beside the text tokens --------
D_LM = 48                                                # width of a (pretend) language model
projector = np.random.default_rng(5).normal(0, 0.1, (D, D_LM))   # untrained: shapes only
patch_vectors = forward(model, x_test[:1])[1][6][0]      # (16, 24): one vector per patch, after attention
image_tokens = patch_vectors @ projector                 # (16, 48): now the language model's width
text_tokens = np.random.default_rng(6).normal(0, 1, (5, D_LM))   # stand-in for 5 embedded text tokens
sequence = np.concatenate([image_tokens, text_tokens])
print(f"\nencoder output {patch_vectors.shape} -> projector -> {image_tokens.shape};"
      f" with 5 text tokens the model reads {sequence.shape}")

# --- 6. What a picture costs in tokens -------------------------------------------------------
print("\nimage size   patch   tokens   after 2x2 pooling")
for side, patch in ((224, 16), (448, 16), (1024, 16), (2048, 16)):
    tokens = (side // patch) ** 2
    print(f"{side:>5} x {side:<5} {patch:>3} {tokens:>8} {tokens // 4:>12}")
