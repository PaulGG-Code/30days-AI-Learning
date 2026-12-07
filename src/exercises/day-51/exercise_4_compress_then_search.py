"""
Lesson 51, Exercise 4: Compress, then search

Exercise 3 compared images using all 64 numbers. Here each image is first
squeezed down to k numbers by a matrix of shape (k, 64), and the search is
done on those. Which k numbers you keep makes all the difference.

The script runs as it is, with a weak compressor: keep the first k pixels.
Your job is to replace it with the top k directions from the SVD.
"""
import numpy as np
from sklearn.datasets import load_digits

digits = load_digits()
X = digits.data / 16.0
y = digits.target
order = np.random.default_rng(0).permutation(len(X))
train, test = order[:1300], order[1300:]
mean_image = X[train].mean(axis=0)
C_train, C_test = X[train] - mean_image, X[test] - mean_image     # centred, (1300, 64) and (497, 64)
y_train, y_test = y[train], y[test]

def search_accuracy(Z_train, Z_test):
    """Nearest neighbour by cosine (exercise 3) on whatever vectors it is given."""
    U_train = Z_train / (np.linalg.norm(Z_train, axis=1, keepdims=True) + 1e-12)
    U_test = Z_test / (np.linalg.norm(Z_test, axis=1, keepdims=True) + 1e-12)
    nearest = (U_test @ U_train.T).argmax(axis=1)
    return (y_train[nearest] == y_test).mean()

def first_pixels(k):
    """A (k, 64) matrix that keeps pixels 0..k-1 and drops the rest."""
    return np.eye(64)[:k]

# TODO 1: take the SVD of C_train (use full_matrices=False) and write
#         svd_directions(k), returning the (k, 64) matrix made of the first k
#         rows of Vt. Applying it to an image gives k dot products: how much
#         of each of the k strongest directions the image contains.

# TODO 2: add a column to the table for the SVD compressor: compress with
#         C @ P.T, then call search_accuracy. Also print, for each k, the
#         relative error of rebuilding the training images from their k
#         numbers: the rebuilt images are Z_train @ P.

# TODO 3: check that the k numbers per training image are nothing new: they
#         equal U[:, :k] * s[:k] from the SVD (use np.allclose, k = 8).

# TODO 4: print the smallest k whose accuracy is within one percentage point
#         of the accuracy with all 64 numbers.

print("numbers kept   first k pixels")
for k in (2, 4, 8, 16, 32, 64):
    P = first_pixels(k)                                   # (k, 64)
    Z_train, Z_test = C_train @ P.T, C_test @ P.T         # (1300, k) and (497, k)
    print(f"{k:>12}   {search_accuracy(Z_train, Z_test):>14.1%}")
