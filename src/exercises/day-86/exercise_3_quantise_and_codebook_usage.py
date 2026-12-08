"""
Lesson 86, Exercise 3: Write the quantiser, and check that the codebook is used

Vector quantisation has two halves: quantise (patch -> id of the nearest code) and
decode (id -> the code's values). You write both. Then you compare two codebooks
of 64 entries on patches the codebooks have never seen:

    learned   64 codes found by k-means on training patches
    random    64 codes filled with random brightness values

and report, for each: the reconstruction error, how many of the 64 codes are hardly
ever used, what share of all patches goes to the single most popular code, and the
"effective" number of codes (2 to the power of the entropy of the usage).

The script runs as it is, but quantise() sends every patch to code 0, so the
numbers are poor. Complete the three TODOs.
"""
import numpy as np
from sklearn.datasets import load_digits

# --- The lesson's data: 8x8 digits cut into sixteen 2x2 patches ------------------------------
digits = load_digits()
images = digits.images                                  # (1797, 8, 8), brightness 0..16
order = np.random.default_rng(0).permutation(len(images))
train_idx, test_idx = order[:1400], order[1400:]


def patchify(imgs):
    count = len(imgs)
    return imgs.reshape(count, 4, 2, 4, 2).transpose(0, 1, 3, 2, 4).reshape(count, 16, 4)


train_patches = patchify(images[train_idx[:500]]).reshape(-1, 4)    # 8,000 patches to learn from
test_patches = patchify(images[test_idx]).reshape(-1, 4)            # 6,352 patches to test on


def learn_codebook(points, k, seed=0, rounds=10):
    """k-means, as in the lesson: start from k different points, then assign and average."""
    rng = np.random.default_rng(seed)
    distinct = np.unique(points, axis=0)
    codebook = distinct[rng.permutation(len(distinct))[:k]].astype(float)
    for _ in range(rounds):
        distances = (points ** 2).sum(axis=1, keepdims=True) - 2 * points @ codebook.T + (codebook ** 2).sum(axis=1)
        ids = distances.argmin(axis=1).astype(int)
        chosen = np.bincount(ids, minlength=k)
        sums = np.stack([np.bincount(ids, weights=points[:, j], minlength=k) for j in range(points.shape[1])], axis=1)
        codebook = np.where(chosen[:, None] > 0, sums / np.maximum(chosen, 1)[:, None], codebook)
    return codebook


def quantise(points, codebook):
    """(count, 4) patches -> (count,) ids: the row of the codebook closest to each patch.

    TODO 1: compute the squared distance from every patch to every code, a (count, K)
    array, and return its argmin along axis 1. Broadcasting does it in one line:
    ((points[:, None, :] - codebook[None, :, :]) ** 2).sum(axis=2)
    """
    return np.zeros(len(points), dtype=int)           # placeholder: everything is code 0


def decode(ids, codebook):
    """(count,) ids -> (count, 4) patches.

    TODO 2: this is a table lookup: return the codebook rows named by ids.
    """
    return np.zeros((len(ids), codebook.shape[1]))    # placeholder: all black


K = 64
codebooks = {
    "learned": learn_codebook(train_patches, K),
    "random": np.random.default_rng(1).uniform(0, 16, (K, 4)),
}
print(f"{len(test_patches)} test patches, codebooks of {K} entries (6 bits per patch)")
print("codebook   error per pixel   codes used < 10 times   share of the top code   effective codes")
for name, codebook in codebooks.items():
    ids = quantise(test_patches, codebook)
    error = np.sqrt(((decode(ids, codebook) - test_patches) ** 2).mean())
    # TODO 3: count how often each code is chosen: np.bincount(ids.astype(int), minlength=K)
    usage = np.ones(K)                                # placeholder
    share = usage / usage.sum()
    entropy = -(share[share > 0] * np.log2(share[share > 0])).sum()      # bits (lesson 54)
    print(f"{name:<10} {error:>10.2f} {(usage < 10).sum():>18} {share.max():>24.2f} {2 ** entropy:>18.1f}")
