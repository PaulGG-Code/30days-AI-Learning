"""
Lesson 86, Exercise 4: Residual quantisation (two small codebooks instead of one big one)

One codebook of 16 entries reconstructs a patch only roughly. To do better you can
enlarge the codebook, or you can quantise AGAIN: take what the first codebook got
wrong (the residual = patch - its code), and learn a second codebook for that.
Each patch is then two token ids, and its reconstruction is code1 + code2.
Neural audio codecs (lesson 85) stack several codebooks in exactly this way.

The script runs as it is and prints the two single-codebook results. The
residual line is a placeholder until you complete the TODOs.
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
    distances = ((points[:, None, :] - codebook[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1)


def rms(a, b):
    return np.sqrt(((a - b) ** 2).mean())


print("method                          ids per patch   bits per patch   codebook rows   error per pixel")
for k in (16, 256):
    book = learn_codebook(train_patches, k)
    error = rms(book[quantise(test_patches, book)], test_patches)
    print(f"one codebook, K = {k:<13} {1:>13} {np.log2(k):>16.0f} {k:>15} {error:>17.2f}")

# Stage 1: an ordinary codebook of 16.
first = learn_codebook(train_patches, 16)

# TODO 1: compute the residuals of the TRAINING patches: each patch minus its stage-1 code,
#         train_patches - first[quantise(train_patches, first)]
# TODO 2: learn a second codebook of 16 entries on those residuals with learn_codebook.
# TODO 3: encode the test patches. ids1 comes from the first codebook. ids2 comes from
#         quantising (test_patches - first[ids1]) with the second codebook.
# TODO 4: decode: rebuilt = first[ids1] + second[ids2]. Then set done = True.
ids1 = quantise(test_patches, first)
rebuilt = first[ids1]
done = False

if done:
    print(f"two codebooks, K = 16 and 16    {2:>13} {8:>16} {32:>15} {rms(rebuilt, test_patches):>17.2f}")
else:
    print("two codebooks, K = 16 and 16    (not done yet: complete the TODOs)")
