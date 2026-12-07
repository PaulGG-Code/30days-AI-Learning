"""
Lesson 51 Example: Linear algebra for machine learning, in numpy

One small dataset carried all the way through: scikit-learn's 8 x 8 images of
handwritten digits. Each image is a list of 64 numbers, so it is a VECTOR, and
everything a network does to it is done with MATRICES.

  1. vectors: length, dot product, cosine similarity
  2. a matrix moves vectors (a 2-D picture you can check by hand)
  3. a matrix as a layer: scores = W @ x + b
  4. matrix multiplication as composition, and why shapes must match
  5. transpose, and the batch form X @ W.T
  6. rank, and what "low rank" buys you
  7. eigenvectors, as intuition
  8. the singular value decomposition (SVD): compress, measure the error
  9. norms
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(0)

digits = load_digits()
X = digits.data / 16.0                    # (1797, 64): one image per ROW, pixels scaled to 0..1
y = digits.target                         # (1797,): which digit each image shows

# --- 1. Vectors: length, dot product, cosine ------------------------------------------
print("1. Vectors")
three_a, three_b = X[y == 3][0], X[y == 3][1]     # two different handwritten 3s
zero = X[y == 0][0]                               # and one 0
print(f"   an image is a vector of shape {three_a.shape}")

def cosine(u, v):
    """Dot product divided by both lengths: 1 = same direction, 0 = unrelated, -1 = opposite."""
    return (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))

print(f"   length of the first 3:      {np.linalg.norm(three_a):.3f}   (square root of the sum of squares)")
print(f"   dot product, 3 with 3:      {three_a @ three_b:.3f}      3 with 0: {three_a @ zero:.3f}")
print(f"   cosine,      3 with 3:      {cosine(three_a, three_b):.3f}       3 with 0: {cosine(three_a, zero):.3f}")

# Every pixel is >= 0, so all images point into the same corner of the space and
# every cosine is high. Subtracting the average image removes what they share.
mean_image = X.mean(axis=0)
Xc = X - mean_image                               # "centred" images
print(f"   after subtracting the mean image:  3 with 3: {cosine(Xc[y == 3][0], Xc[y == 3][1]):.3f}"
      f"   3 with 0: {cosine(Xc[y == 3][0], Xc[y == 0][0]):.3f}")

unit = Xc[:400] / np.linalg.norm(Xc[:400], axis=1, keepdims=True)   # every row scaled to length 1
all_cosines = unit @ unit.T                       # (400, 400): every pair of images at once
same = y[:400, None] == y[None, :400]
off_diagonal = ~np.eye(400, dtype=bool)
print(f"   400 images, all pairs:  same digit {all_cosines[same & off_diagonal].mean():.3f}"
      f"   different digits {all_cosines[~same].mean():.3f}")

# --- 2. A matrix moves vectors ----------------------------------------------------------
print("\n2. A matrix moves vectors")
rotate = np.array([[0.0, -1.0],
                   [1.0,  0.0]])                  # quarter turn anticlockwise
stretch = np.array([[2.0, 0.0],
                    [0.0, 0.5]])                  # double x, halve y
v = np.array([1.0, 1.0])
print(f"   v = {v}   rotate @ v = {rotate @ v}   stretch @ v = {stretch @ v}")
print(f"   rotate then stretch: {stretch @ (rotate @ v)}   as ONE matrix (stretch @ rotate) @ v: {(stretch @ rotate) @ v}")
print(f"   stretch then rotate: {rotate @ (stretch @ v)}   order matters: A @ B is not B @ A")
P = np.array([[1, 2],
              [3, 4]])
Q = np.array([[0, 1],
              [1, 0]])
print(f"   P @ Q = {(P @ Q).tolist()}   matrix product: rows of P dotted with columns of Q")
print(f"   P * Q = {(P * Q).tolist()}   elementwise: a different operation with the same shapes")

# --- 3. A matrix as a layer: scores = W @ x + b -----------------------------------------
print("\n3. A matrix as a layer")
order = rng.permutation(len(X))
train, test = order[:1300], order[1300:]
# Row k of W is a "template": the average centred image of digit k in the training set.
W = np.stack([Xc[train][y[train] == k].mean(axis=0) for k in range(10)])   # (10, 64)
b = -0.5 * (W ** 2).sum(axis=1)                   # (10,) stops a template winning just by being large
x = Xc[test[0]]
scores = W @ x + b                                # (10, 64) @ (64,) -> (10,)
print(f"   W {W.shape} @ x {x.shape} -> scores {scores.shape}")
print(f"   scores = {scores}")
print(f"   score 4 by hand, W[4] @ x + b[4] = {W[4] @ x + b[4]:.3f}: each output is one dot product with one row")
print(f"   largest score: digit {scores.argmax()}   true digit: {y[test[0]]}")

# --- 4. Composition, and why shapes must match --------------------------------------------
print("\n4. Composition and shapes")
A = rng.normal(0, 1, (16, 64))                    # first layer:  64 numbers in, 16 out
B = rng.normal(0, 1, (10, 16))                    # second layer: 16 numbers in, 10 out
step_by_step = B @ (A @ x)
combined = (B @ A) @ x
print(f"   B {B.shape} @ A {A.shape} -> {(B @ A).shape}   (inner sizes 16 and 16 meet and vanish)")
print(f"   B @ (A @ x) equals (B @ A) @ x: {np.allclose(step_by_step, combined)}")
try:
    A @ B
except ValueError as error:
    print(f"   A @ B fails, 64 does not meet 10:\n     {error}")

# --- 5. Transpose, and a whole batch at once ----------------------------------------------
print("\n5. Transpose")
print(f"   W {W.shape}   W.T {W.T.shape}: rows become columns")
print(f"   (B @ A).T equals A.T @ B.T: {np.allclose((B @ A).T, A.T @ B.T)}   (the order reverses)")
batch_scores = Xc[test] @ W.T + b                 # (497, 64) @ (64, 10) -> (497, 10)
accuracy = (batch_scores.argmax(axis=1) == y[test]).mean()
print(f"   batch: X {Xc[test].shape} @ W.T {W.T.shape} -> {batch_scores.shape}")
print(f"   this one-matrix classifier gets {accuracy:.1%} of {len(test)} unseen digits right")
print(f"   1-D arrays have no orientation: x.shape {x.shape}, x.T.shape {x.T.shape},"
      f" x[:, None].shape {x[:, None].shape}")

# --- 6. Rank ---------------------------------------------------------------------------------
print("\n6. Rank")
outer = np.outer(three_a, three_b)                # (64, 64): every row is a multiple of three_b
thin_B, thin_A = rng.normal(0, 1, (64, 4)), rng.normal(0, 1, (4, 64))
low_rank = thin_B @ thin_A                        # (64, 64) built through a bottleneck of 4
full = rng.normal(0, 1, (64, 64))
print(f"   outer product of two vectors, {outer.shape}:  rank {np.linalg.matrix_rank(outer)}")
print(f"   (64, 4) @ (4, 64) -> {low_rank.shape}:        rank {np.linalg.matrix_rank(low_rank)}"
      f"   ({low_rank.size} entries described by {thin_B.size + thin_A.size} numbers)")
print(f"   random {full.shape} matrix:                 rank {np.linalg.matrix_rank(full)}")
print(f"   our layer W {W.shape}:                       rank {np.linalg.matrix_rank(W)}   (never more than the smaller side)")

# --- 7. Eigenvectors, as intuition ------------------------------------------------------------
print("\n7. Eigenvectors")
C = np.array([[2.0, 1.0],
              [1.0, 2.0]])
along, across, other = np.array([1.0, 1.0]), np.array([1.0, -1.0]), np.array([1.0, 0.0])
print(f"   C @ {along} = {C @ along}   same direction, 3 times as long")
print(f"   C @ {across} = {C @ across}   same direction, unchanged length")
print(f"   C @ {other} = {C @ other}   any other vector is turned")
values, vectors = np.linalg.eigh(C)               # eigh: for symmetric matrices
print(f"   np.linalg.eigh(C): eigenvalues {values}, eigenvectors in the columns of\n{vectors}")

# --- 8. The singular value decomposition ------------------------------------------------------
print("\n8. SVD")
image = digits.images[y == 3][0] / 16.0           # (8, 8): the first 3 again, as a grid
U, s, Vt = np.linalg.svd(image)                   # image = U @ diag(s) @ Vt
print(f"   one 8 x 8 image: U {U.shape}, s {s.shape}, Vt {Vt.shape}")
print(f"   singular values: {s}")
print(f"   U @ diag(s) @ Vt rebuilds it exactly: {np.allclose(U @ np.diag(s) @ Vt, image)}")

def truncate(U, s, Vt, k):
    """Keep only the k largest singular values: the best rank-k copy of the matrix."""
    return (U[:, :k] * s[:k]) @ Vt[:k]

def relative_error(original, approx):
    return np.linalg.norm(original - approx) / np.linalg.norm(original)

for k in (1, 2, 4, 8):
    print(f"     rank {k}: {k * (8 + 8 + 1):>3} numbers instead of 64, relative error"
          f" {relative_error(image, truncate(U, s, Vt, k)):.3f}")

# The whole dataset as one matrix, and a matrix of pure noise of the same shape.
noise = rng.normal(0, 1, Xc.shape)
Ud, sd, Vtd = np.linalg.svd(Xc, full_matrices=False)       # U (1797, 64), s (64,), Vt (64, 64)
Un, sn, Vtn = np.linalg.svd(noise, full_matrices=False)
print(f"   all {Xc.shape[0]} images, {Xc.shape}: relative error of the best rank-k copy")
print("     rank   numbers kept   share of original   digits   pure noise   accuracy")
for k in (1, 2, 4, 8, 16, 32, 64):
    kept = k * (Xc.shape[0] + Xc.shape[1] + 1)
    copy = truncate(Ud, sd, Vtd, k)
    still_right = ((copy[test] @ W.T + b).argmax(axis=1) == y[test]).mean()   # section 5's classifier
    print(f"     {k:>4}   {kept:>12,}   {kept / Xc.size:>17.1%}   {relative_error(Xc, copy):>6.3f}"
          f"   {relative_error(noise, truncate(Un, sn, Vtn, k)):>10.3f}   {still_right:>8.1%}")
predicted = np.sqrt((sd[8:] ** 2).sum() / (sd ** 2).sum())
print(f"   error at rank 8 predicted from the discarded singular values alone: {predicted:.3f}")
eigenvalues = np.linalg.eigh(Xc.T @ Xc)[0][::-1]           # largest first
print(f"   eigenvalues of Xc.T @ Xc equal the squared singular values: {np.allclose(eigenvalues, sd ** 2)}")

# --- 9. Norms ------------------------------------------------------------------------------------
print("\n9. Norms")
print(f"   vector x:  L2 {np.linalg.norm(x):.3f}   L1 {np.abs(x).sum():.3f}   max {np.abs(x).max():.3f}")
print(f"   matrix W:  Frobenius {np.linalg.norm(W):.3f} = sqrt(sum of squared singular values)"
      f" {np.sqrt((np.linalg.svd(W, compute_uv=False) ** 2).sum()):.3f}")
Uw, sw, Vtw = np.linalg.svd(W, full_matrices=False)
longest = max(np.linalg.norm(W @ u) for u in unit[:200])   # 200 different inputs of length 1
print(f"   largest singular value of W: {sw[0]:.3f}   the most W stretched 200 unit images: {longest:.3f}"
      f"   its favourite direction Vtw[0]: {np.linalg.norm(W @ Vtw[0]):.3f}")

# --- Figure: the image at increasing rank, and the singular values --------------------------------
fig, axes = plt.subplots(1, 6, figsize=(13, 2.6), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 2.2]})
for ax, k in zip(axes[:4], (1, 2, 4, 8)):
    ax.imshow(truncate(U, s, Vt, k), cmap="gray_r", vmin=0, vmax=1)
    ax.set_title(f"rank {k}")
axes[4].imshow(image, cmap="gray_r", vmin=0, vmax=1)
axes[4].set_title("original")
for ax in axes[:5]:
    ax.set_xticks([])
    ax.set_yticks([])
axes[5].plot(np.arange(1, 65), sd / sd[0], label="digits")
axes[5].plot(np.arange(1, 65), sn / sn[0], label="pure noise")
axes[5].set_xlabel("singular value number")
axes[5].set_ylabel("size relative to the largest")
axes[5].legend()
plt.tight_layout()
plt.show()
