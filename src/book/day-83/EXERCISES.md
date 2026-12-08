These exercises practise the two calculations that image input forces on you, the token bill and the choice of architecture, and then run two experiments on the lesson's model: one about what position information really is, one about how many image tokens you can give up.

## Exercise 1: The contract that could not be read

A legal team sends scanned contract pages to an assistant that accepts images. Each scan is 2,480 by 3,508 pixels, and the lower-case letters of the body text are about 20 pixels tall. The assistant's vision encoder takes images of 448 by 448 pixels and cuts them into patches of 14 pixels. The team reports that the assistant "makes up clause numbers". Work out (a) how many image tokens one encoder-sized image costs, (b) how tall the letters are if the whole page is simply resized to fit, (c) what tiling the full-resolution page would cost, and (d) what you would recommend.

<details>
<summary>Show answer</summary>

**(a)** `448 / 14 = 32` patches a side, so `32 * 32 = 1,024` image tokens per encoder-sized image.

**(b)** To fit, the long side goes from 3,508 to 448 pixels: a factor of about 0.128. A 20-pixel letter becomes about 2.5 pixels tall. Nobody can read letters that small and neither can a model: the information is gone before the encoder runs. The model is then doing what a language model does with a blurred page that is obviously a contract: it produces plausible clause numbers. The fault is in the input, not in the reasoning.

**(c)** Tiles of 448 pixels: `2480 / 448 = 5.5`, so 6 across, and `3508 / 448 = 7.8`, so 8 down. That is 48 tiles, each costing 1,024 tokens: 49,152 tokens, plus 1,024 for a shrunken overview of the page: 50,176 tokens for one page. If the system merges each 2 by 2 block of patch vectors, a quarter of that: 12,544. Either way, one page costs as much as a long document of text.

**(d)** In order of preference:

*   **Do not send pixels when the text can be had exactly.** If the file has a text layer, or a text-recognition step can extract it, a page of body text is a few hundred to a thousand text tokens, and nothing is lost to resolution. Send the image as well only when layout, stamps or signatures matter.
*   **Otherwise, pick the lowest resolution at which a person can still read it.** Halving the scan to 1,240 by 1,754 leaves letters about 10 pixels tall, still legible. Tiling that needs 3 by 4 = 12 tiles: 12,288 tokens plus the overview, 13,312, or 3,328 with 2 by 2 pooling.
*   **Test the reading directly.** Ask the assistant to transcribe a paragraph and compare it with the page. If transcription fails, no prompt will fix the clause numbers.

The general habit: before judging what a model says about an image, look at the image at the size the model received it.

</details>

## Exercise 2: "Transformers are worse at images"

A factory team has 3,000 labelled photographs of circuit boards, each marked "defect" or "no defect". One engineer trains a vision transformer from random weights and reaches 71% accuracy on held-out boards. Another trains a small convolutional network on the same data and reaches 88%. The manager concludes that transformers are worse at images and proposes dropping them. Is that the right conclusion? Say what explains the gap, and name three things you would check or try before deciding.

<details>
<summary>Show answer</summary>

The conclusion goes further than the evidence. The result says that a vision transformer trained from scratch on 3,000 images is worse than a convolutional network trained from scratch on 3,000 images, which is what the lesson's own comparison showed on 1,400 digits.

The explanation is inductive bias. The convolutional network is built knowing that neighbouring pixels belong together and that a scratch or a missing solder joint looks the same wherever it is on the board. The transformer has to learn both from data: its position vectors start as unrelated numbers, and every relationship between patches is learned. Three thousand images are not enough for that, so it fits the training set and generalises poorly.

Before deciding:

1.  **Start from a pre-trained encoder.** This is the comparison that matters in practice. Take a vision transformer already trained on a very large collection of images, keep its weights, and train only a small classifier on its outputs, or fine-tune it gently (the transfer learning of lesson 37). Its patch embedding, positions and attention are already learned, and 3,000 images are plenty for the last step. Do the same for a pre-trained convolutional network, so that the comparison is fair.
2.  **Check that the transformer is using position at all.** Shuffle the patches of each test image. If the 71% barely moves, the position embeddings are missing, not being added, or not being trained. That bug gives a model that works a little, which is why it survives.
3.  **Check the input pipeline.** Is the image being resized so far that the defects, which may be a few pixels wide, disappear? Is the patchify correct (print a patch and find it in the image)? Are training images augmented with small shifts, flips and brightness changes, which matter far more for a model with no built-in assumptions?

Also ask whether 88% is good. If 85% of boards have no defect, a model that always says "no defect" scores 85% (Day 5). Measure recall on the defective boards before celebrating either model.

</details>

## Exercise 3: The same shuffle for every image

Open the "Run it" tab and pick `exercise_3_fixed_shuffle.py` from the file list. It contains the lesson's model and prints the two results you have seen: 0.940 with patches in order, and 0.612 when every image gets its own random patch order. Complete the TODOs to add a third case: one fixed random order, applied to every training and test image alike. A person could not recognise a single digit after that. Write down your guess for the accuracy before you run it. You are done when the third line shows a number, and you can explain it.

<details>
<summary>Show answer</summary>

```python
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

fixed = np.random.default_rng(7).permutation(N)          # one order, used for every image
print("slot i now holds the patch that used to be in slot:", fixed)
_, acc_fixed = train(x_train[:, fixed], x_test[:, fixed])

print("Accuracy on 397 held-out digits:")
print(f"   patches in their true order               {acc_ordered:.3f}")
print(f"   a different shuffle for every image       {acc_each:.3f}")
print(f"   the same shuffle for every image          {acc_fixed:.3f}")
```

```text
slot i now holds the patch that used to be in slot: [ 3 10  6  8  1 14  0  7  4 13 15  2 12  5  9 11]
Accuracy on 397 held-out digits:
   patches in their true order               0.940
   a different shuffle for every image       0.612
   the same shuffle for every image          0.940
```

The accuracy is unchanged: 0.940, the same as with the patches in their true order.

The reason is that the model never knew the true order. Its position table is 16 learned vectors that start at zero and have no relationship to each other. Nothing says that slot 5 is below slot 1. Attention treats all slots alike and the final average does not care about order. So when patch 3 is moved to slot 0 in every image, the model learns for slot 0 the position vector it would otherwise have learned for slot 3, and everything else is as before. It is the same training run with the rows of one table in a different order.

What the model needs is consistency, not geometry. A different shuffle for each image destroys consistency: slot 0 holds a different part of the picture every time, the position vector for slot 0 can mean nothing, and the model falls back to a bag of patches.

A convolutional network would behave quite differently. Its filters look at neighbouring pixels on the assumption that they belong together. After a fixed shuffle of the patches, the neighbours across every patch border are strangers, and that built-in assumption becomes a handicap. This is "fewer built-in assumptions" made concrete: the vision transformer loses nothing here because it assumed nothing. The price of assuming nothing is that all of it has to be learned from data.

</details>

## Exercise 4: Fewer image tokens, by pooling

Open the "Run it" tab and pick `exercise_4_pool_image_tokens.py` from the file list. It trains the lesson's model and then uses it as a vision encoder: for every image it produces 16 patch vectors of 24 numbers each. A simple linear classifier stands in for whatever reads those vectors next. As given, the script reports how well that reader does with all 16 tokens. Write `pool_2x2`, which averages each 2 by 2 block of neighbouring patches to leave 4 tokens, and `pool_all`, which averages all 16 to leave 1 token. You are done when the table has three rows. How much accuracy does a quarter of the tokens cost, and how much does a single token cost?

<details>
<summary>Show answer</summary>

```python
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
    """(count, 16, 24) -> (count, 4, 24): average each 2x2 block of neighbouring patches."""
    grid = v.reshape(len(v), 2, 2, 2, 2, v.shape[-1])    # (count, block row, row in block, block col, col in block, 24)
    return grid.mean(axis=(2, 4)).reshape(len(v), 4, v.shape[-1])


def pool_all(v):
    """(count, 16, 24) -> (count, 1, 24): average all 16 patch vectors."""
    return v.mean(axis=1, keepdims=True)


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
    print(f"      {name} {tokens.shape[1] * tokens.shape[2]:>18} {reader_accuracy(tokens):>18.3f}")
```

```text
encoder trained: its own classifier scores 0.940

tokens per image   numbers per image   reader accuracy
      16                384              0.980
       4                 96              0.924
       1                 24              0.758
```

Going from 16 tokens to 4 costs about six points of accuracy (0.980 to 0.924). Going to a single token costs twenty-two (0.758). The first cut is the cheaper one because neighbouring patches are similar and their average keeps most of what they said. The last cut is expensive because one averaged vector cannot say where anything was.

Two details are worth noticing.

The reader with all 16 tokens (0.980) does better than the encoder's own classifier (0.940). The encoder's classifier averages over the patches before it decides. The reader gets every patch vector in its own slot, so it also knows where each one came from. This is why a vision encoder hands a language model the whole grid of patch vectors and not a pooled summary.

In `pool_2x2`, the reshape is what makes the blocks 2 by 2 in the image. Patches 0, 1, 4 and 5 are neighbours. Patches 0, 1, 2 and 3 are the top row. Averaging those would also give 4 tokens of the right shape, but each would be a horizontal strip, not a square block.

Do not carry the numbers over to real images. A digit has no fine print. On a photograph of a street sign or a page of text, the detail that pooling averages away may be exactly what the question is about, which is why systems combine pooling with tiling instead of relying on either alone.

</details>
