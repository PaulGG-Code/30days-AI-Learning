"""
Lesson 86 Example: Turning images into token ids with a learned codebook (numpy only)

Lesson 83 gave a language model an image as continuous vectors. This file builds
the other route: DISCRETE image tokens, which a model can read and also write.

  1. cut each 8x8 digit into sixteen 2x2 patches (as in lesson 83)
  2. learn a codebook of K typical patches with k-means
  3. vector quantisation: replace every patch by the number of its nearest code.
     An image is now 16 token ids. Decoding is a table lookup.
  4. measure, for several K: the size in bits, the reconstruction error, and how
     well a small counting model can tell the digit from the ids alone
  5. place the ids in a language model's vocabulary, and "write" an image as ids

At full scale the patches are replaced by the outputs of a trained encoder network,
and a trained decoder network turns codes back into pixels. The codebook step in
the middle is the one built here.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

PATCH = 2

# --- 1. Images and patches ----------------------------------------------------------------
digits = load_digits()
images = digits.images                                  # (1797, 8, 8), integer brightness 0..16
labels = digits.target
order = np.random.default_rng(0).permutation(len(images))
train_idx, test_idx = order[:1400], order[1400:]


def patchify(imgs):
    """(count, 8, 8) -> (count, 16, 4): flattened 2x2 patches, read left to right, top to bottom."""
    count = len(imgs)
    grid = imgs.reshape(count, 4, PATCH, 4, PATCH).transpose(0, 1, 3, 2, 4)
    return grid.reshape(count, 16, PATCH * PATCH)


def unpatchify(patches):
    """(count, 16, 4) -> (count, 8, 8): the inverse of patchify."""
    count = len(patches)
    return patches.reshape(count, 4, 4, PATCH, PATCH).transpose(0, 1, 3, 2, 4).reshape(count, 8, 8)


patches = patchify(images)                              # (1797, 16, 4)
train_patches = patches[train_idx[:500]].reshape(-1, PATCH * PATCH)  # 8,000 patches to learn the codebook from


# --- 2. The codebook: k-means ---------------------------------------------------------------
def nearest_code(points, codebook):
    """Index of the closest codebook row for every point (squared distance)."""
    distances = (points ** 2).sum(axis=1, keepdims=True) - 2 * points @ codebook.T + (codebook ** 2).sum(axis=1)
    return distances.argmin(axis=1)


def learn_codebook(points, k, seed=0, rounds=10):
    """k-means: start from k different patches, then repeat: assign every point, move every code."""
    rng = np.random.default_rng(seed)
    distinct = np.unique(points, axis=0)
    codebook = distinct[rng.permutation(len(distinct))[:k]].astype(float)
    for _ in range(rounds):
        ids = nearest_code(points, codebook).astype(int)
        chosen = np.bincount(ids, minlength=k)          # how many points picked each code
        sums = np.stack([np.bincount(ids, weights=points[:, j], minlength=k)
                         for j in range(points.shape[1])], axis=1)
        means = sums / np.maximum(chosen, 1)[:, None]
        codebook = np.where(chosen[:, None] > 0, means, codebook)   # a code nobody chose stays put
    return codebook


# --- 3. Quantise and decode -------------------------------------------------------------------
def encode(imgs, codebook):
    """(count, 8, 8) images -> (count, 16) token ids."""
    p = patchify(imgs)
    return nearest_code(p.reshape(-1, PATCH * PATCH), codebook).reshape(len(imgs), 16)


def decode(ids, codebook):
    """(count, 16) token ids -> (count, 8, 8) images: look every id up in the codebook."""
    return unpatchify(codebook[ids])


codebook = learn_codebook(train_patches, 16)
tokens = encode(images, codebook)
print("A codebook of 16 patches (each COLUMN is one 2x2 patch: top-left, top-right, bottom-left, bottom-right):")
print(np.round(codebook).astype(int).T)
example = test_idx[0]
print(f"\nImage {example} (a {labels[example]}) and its reconstruction from 16 token ids:")
rebuilt = np.round(decode(tokens[example:example + 1], codebook)[0]).astype(int)
for row_original, row_rebuilt in zip(images[example].astype(int), rebuilt):
    print("  ", " ".join(f"{v:2d}" for v in row_original), "    ", " ".join(f"{v:2d}" for v in row_rebuilt))
print("its token ids, as the 4x4 grid of patches:")
print(tokens[example].reshape(4, 4))


# --- 4. Do the ids carry the content? A counting model over token ids ---------------------------
def fit_counts(ids, y, k):
    """log P(token | digit, position), from counts with add-one smoothing. Shape (10, 16, k)."""
    counts = np.ones((10, 16, k))
    np.add.at(counts, (y[:, None], np.arange(16)[None, :], ids), 1)
    return np.log(counts / counts.sum(axis=2, keepdims=True))


def classify(log_p, ids):
    """For each image, the digit under which its 16 tokens are most probable."""
    scores = log_p[:, np.arange(16)[None, :], ids].sum(axis=2)      # (10, count)
    return scores.argmax(axis=0)


original_bits = 64 * np.log2(17)                        # 64 pixels, 17 brightness levels each
print(f"\nOriginal image: 64 pixels x log2(17) bits = {original_bits:.0f} bits")
print("codebook   bits per   total   smaller   error per pixel   digit accuracy   codes")
print("  size K     token     bits      by       (0..16 scale)    from ids alone    used")
sizes, errors, accuracies, books = (2, 4, 8, 16, 32, 64, 128, 256), [], [], {}
for k in sizes:
    book = books[k] = learn_codebook(train_patches, k)
    ids = encode(images, book)
    error = np.sqrt(((decode(ids[test_idx], book) - images[test_idx]) ** 2).mean())
    log_p = fit_counts(ids[train_idx], labels[train_idx], k)
    accuracy = (classify(log_p, ids[test_idx]) == labels[test_idx]).mean()
    errors.append(error)
    accuracies.append(accuracy)
    bits = 16 * np.log2(k)
    print(f"{k:>7} {np.log2(k):>9.0f} {bits:>9.0f} {original_bits / bits:>8.1f}x {error:>13.2f}"
          f" {accuracy:>17.3f} {len(np.unique(ids[test_idx])):>10}")

# --- 5. Tokens a language model can read and write -----------------------------------------------
TEXT_VOCAB = 1000                                       # pretend the text tokeniser has ids 0..999
BEGIN_IMAGE, END_IMAGE = TEXT_VOCAB + 16, TEXT_VOCAB + 17           # two special tokens (lesson 59)
sequence = [BEGIN_IMAGE] + [TEXT_VOCAB + int(t) for t in tokens[example]] + [END_IMAGE]
print(f"\nIn a vocabulary of {TEXT_VOCAB} text tokens + 16 image tokens + 2 markers, image {example} is:")
print("  ", sequence)

# Writing an image: choose a token id for every position, then decode. Here the choice is
# the most frequent training token at each position for the digit 3. A real model would
# predict each token from all the tokens before it, with a transformer.
log_p = fit_counts(tokens[train_idx], labels[train_idx], 16)
written = log_p[3].argmax(axis=1)                       # 16 token ids
print("\nAn image 'written' as token ids for the digit 3:", written)
print(np.round(decode(written[None, :], codebook)[0]).astype(int))

fig, axes = plt.subplots(4, 6, figsize=(9, 6))
for column, i in enumerate(test_idx[:6]):
    axes[0, column].imshow(images[i], cmap="gray_r")
    axes[0, column].set_title("original" if column == 0 else "")
    for row, k in enumerate((4, 16, 64), start=1):
        book = books[k]
        axes[row, column].imshow(decode(encode(images[i:i + 1], book), book)[0], cmap="gray_r")
        axes[row, column].set_title(f"K = {k}: {16 * int(np.log2(k))} bits" if column == 0 else "")
for ax in axes.ravel():
    ax.axis("off")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 3.8))
plt.plot(sizes, errors, "o-", label="error per pixel")
plt.plot(sizes, [16 * (1 - a) for a in accuracies], "s-", label="16 x (1 - digit accuracy)")
plt.xscale("log", base=2)
plt.xlabel("codebook size K")
plt.legend()
plt.tight_layout()
plt.show()
