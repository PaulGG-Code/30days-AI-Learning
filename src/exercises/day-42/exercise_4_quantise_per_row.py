"""
Lesson 42, Exercise 4: Per-row quantisation

This extends the lesson's quantisation example. There, each weight matrix was
quantised with ONE scale and ONE zero-point, set by its largest and smallest weight.
But the rows of a matrix (one row per unit) do not all use the same range. A row of
small weights is squeezed into a few of the available integer values.

Fix: give every row its own scale and zero-point.

The script runs as it is, but per_row() just calls the whole-matrix method, so the
two accuracy columns are identical. Fill in the TODOs.
"""
import warnings

import numpy as np
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def quantise(weights, bits=8):
    """Affine quantisation of a whole array with ONE scale and ONE zero-point."""
    levels = 2 ** bits - 1
    scale = (weights.max() - weights.min()) / levels
    zero_point = np.round(-weights.min() / scale)
    codes = np.clip(np.round(weights / scale) + zero_point, 0, levels).astype(np.uint8)
    return codes, scale, zero_point


def dequantise(codes, scale, zero_point):
    return ((codes.astype(np.float32) - zero_point) * scale).astype(np.float32)


def whole_matrix(W, bits):
    """The lesson's method: quantise, then restore, with one range for the whole matrix."""
    return dequantise(*quantise(W, bits))


def per_row(W, bits):
    """Quantise each row on its own, so every row gets a scale that fits its own range."""
    # TODO 1: quantise and restore every row of W separately, then stack the rows back into
    #         a matrix: np.stack([... for row in W]). For one row the recipe is the same as
    #         in whole_matrix above: dequantise(*quantise(row, bits)).
    return whole_matrix(W, bits)   # placeholder: identical to the whole-matrix method


X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=200, random_state=0).fit(X_train, y_train)
W1, W2 = [m.T.astype(np.float32) for m in model.coefs_]      # (32, 64) and (10, 32): one row per unit
b1, b2 = [b.astype(np.float32) for b in model.intercepts_]


def accuracy(W1, W2):
    hidden = np.maximum(0, X_test @ W1.T + b1)
    return ((hidden @ W2.T + b2).argmax(axis=1) == y_test).mean()


row_ranges = W1.max(axis=1) - W1.min(axis=1)
print(f"Range of the whole first matrix: {W1.max() - W1.min():.2f}")
print(f"Range of its rows: from {row_ranges.min():.2f} to {row_ranges.max():.2f}")
print(f"\nAccuracy with 32-bit weights: {accuracy(W1, W2):.4f}\n")

print("bits   whole matrix   per row   average error, whole -> per row")
for bits in (8, 4, 3, 2):
    whole = accuracy(whole_matrix(W1, bits), whole_matrix(W2, bits))
    rows = accuracy(per_row(W1, bits), per_row(W2, bits))
    error_whole = np.abs(whole_matrix(W1, bits) - W1).mean()
    error_rows = np.abs(per_row(W1, bits) - W1).mean()
    print(f"{bits:>4}   {whole:>12.4f}   {rows:>7.4f}   {error_whole:.4f} -> {error_rows:.4f}")

# TODO 2: per-row quantisation must store a scale and a zero-point for EVERY row, instead of
#         one pair per matrix. How many extra numbers is that for W1 and W2 together?
#         (len(W1) and len(W2) give the numbers of rows.) Replace the 0 below.
extra = 0
print(f"\nPrice of per-row quantisation: {extra} extra numbers to store "
      f"(a scale and a zero-point for each of the {len(W1) + len(W2)} rows instead of each of the 2 matrices).")
