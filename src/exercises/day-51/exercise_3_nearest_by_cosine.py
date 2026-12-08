"""
Lesson 51, Exercise 3: Nearest neighbour by cosine, with one matrix product

Task: for each unseen digit image, find the MOST SIMILAR training image and
borrow its label. All of the comparisons (497 test images against 1,300
training images, 646,100 pairs) must come from a single `@`.

The script runs as it is, but it compares images with the RAW dot product,
which favours training images that are simply darker (longer vectors).
"""
import numpy as np
from sklearn.datasets import load_digits

digits = load_digits()
X = digits.data / 16.0                        # (1797, 64), one image per row
y = digits.target
order = np.random.default_rng(0).permutation(len(X))
train, test = order[:1300], order[1300:]
X_train, y_train = X[train], y[train]         # (1300, 64)
X_test, y_test = X[test], y[test]             # (497, 64)

# --- Placeholder: raw dot products ---------------------------------------------------
similarity = X_test @ X_train.T               # (497, 64) @ (64, 1300) -> (497, 1300)
nearest = similarity.argmax(axis=1)           # for each test image, the best training image
accuracy = (y_train[nearest] == y_test).mean()
print(f"raw dot product:    accuracy {accuracy:.1%}")
lengths = np.linalg.norm(X_train, axis=1)
print(f"   average length of a training image {lengths.mean():.2f},"
      f" of the images chosen as 'nearest' {lengths[nearest].mean():.2f}")

# TODO 1: centre the data. Compute the mean image of X_train (shape (64,)) and
#         subtract it from BOTH X_train and X_test. (Use the training mean for
#         both: the test images must not influence the preparation.)

# TODO 2: scale every row to length 1. np.linalg.norm(..., axis=1, keepdims=True)
#         gives the lengths as a column, shape (n, 1), ready to divide by.

# TODO 3: one matrix product gives the cosine of every test image with every
#         training image. Write its shape in a comment, then take argmax along
#         axis 1 and print the accuracy, as above.

# TODO 4: check a fact about unit vectors: for two vectors of length 1,
#         squared distance = 2 - 2 * cosine. Verify it with np.allclose for
#         test image 0 against all 1,300 training images.
print("cosine similarity:  not written yet (complete the TODOs)")
