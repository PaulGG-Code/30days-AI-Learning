"""
Lesson 31 Example (part 1 of 2): numpy essentials on the Wine dataset

numpy gives Python one new thing: the array, a grid of numbers that all have
the same type. Almost every other library in this course is built on it.

This script walks through what you need most often:

  1. list vs array                 5. vectorised maths vs a Python loop
  2. shape, indexing, slicing      6. seeded random numbers
  3. axis in sum / mean            7. dot product and matrix multiply
  4. broadcasting                  8. two classic surprises: views and dtypes

Runs in the browser: only numpy and scikit-learn (for the data) are needed.
"""
import time
import numpy as np
from sklearn.datasets import load_wine

np.set_printoptions(precision=2, suppress=True)   # print 12.34, not 1.234e+01

# --- 1. A list is a container. An array is a grid of numbers. -----------------
as_list = [1.0, 2.0, 3.0]
as_array = np.array([1.0, 2.0, 3.0])
print("1. List vs array")
print("   list  * 2 ->", as_list * 2, "  (the list is repeated)")
print("   array * 2 ->", as_array * 2, "               (every number is doubled)")

# --- 2. Shape, indexing and slicing -------------------------------------------
# 178 wines, 13 chemical measurements each. X is a 2-D array: rows x columns.
wine = load_wine()
X = wine.data
y = wine.target                      # grape variety of each wine: 0, 1 or 2
print("\n2. Shape and indexing")
print("   X.shape:", X.shape, "  X.ndim:", X.ndim, "  X.dtype:", X.dtype)
print("   X[0, 0]    (first wine, first column: alcohol):", X[0, 0])
print("   X[0, :3]   (first wine, first three columns): ", X[0, :3])
print("   X[:4, 0]   (alcohol of the first four wines):  ", X[:4, 0])
print("   X[-1, 0]   (alcohol of the last wine):         ", X[-1, 0])

# A boolean mask selects the rows where a condition is true.
strong = X[:, 0] > 14.0              # one True/False per wine
print("   wines with alcohol above 14:", strong.sum(), "-> X[strong].shape:", X[strong].shape)

# --- 3. axis: which direction a sum or mean collapses -------------------------
# axis=0 collapses the rows (one answer per column).
# axis=1 collapses the columns (one answer per row).
print("\n3. axis")
print("   X.mean()             one number for everything:", round(float(X.mean()), 2))
print("   X.mean(axis=0).shape one mean per column:      ", X.mean(axis=0).shape)
print("   X.mean(axis=1).shape one mean per wine:        ", X.mean(axis=1).shape)

# --- 4. Broadcasting: arrays of different shapes can still combine ------------
# Standardise every column: subtract its mean, divide by its standard deviation.
# X is (178, 13); the means are (13,). numpy lines the shapes up from the right
# and stretches the means across all 178 rows. No loop needed.
col_mean = X.mean(axis=0)
col_std = X.std(axis=0)
X_std = (X - col_mean) / col_std
print("\n4. Broadcasting")
print("   (178, 13) - (13,) works. Alcohol before:", X[:3, 0], " after:", X_std[:3, 0])
print(f"   every column now has mean 0 (largest: {abs(X_std.mean(axis=0)).max():.2f})"
      f" and std 1 (smallest: {X_std.std(axis=0).min():.2f})")

# The most common numpy error: shapes that do not line up.
row_mean = X.mean(axis=1)            # shape (178,)
try:
    X - row_mean                     # (178, 13) - (178,): 13 and 178 do not match
except ValueError as error:
    print("   (178, 13) - (178,) fails:", error)
# Fix: keep the collapsed axis as a length-1 axis, so the shape is (178, 1).
row_mean_2d = X.mean(axis=1, keepdims=True)
print("   (178, 13) - (178, 1) works:", (X - row_mean_2d).shape)

# --- 5. Vectorised maths vs a Python loop -------------------------------------
# Same job twice: the sum of squares of a million numbers.
numbers = np.arange(1_000_000, dtype=np.float64)

start = time.perf_counter()
total_loop = 0.0
for value in numbers:
    total_loop += value * value
loop_seconds = time.perf_counter() - start

start = time.perf_counter()
total_vec = np.sum(numbers * numbers)
vec_seconds = time.perf_counter() - start

print("\n5. Loop vs vectorised (times vary from run to run)")
print(f"   Python loop: {loop_seconds * 1000:8.1f} ms")
print(f"   numpy:       {vec_seconds * 1000:8.1f} ms")
print(f"   Same answer: {bool(np.isclose(total_loop, total_vec))}."
      f" numpy was about {loop_seconds / vec_seconds:.0f} times faster.")

# --- 6. Random numbers you can reproduce --------------------------------------
# A Generator with a seed gives the same "random" numbers on every run.
rng = np.random.default_rng(42)
print("\n6. Seeded random numbers")
print("   three dice rolls:    ", rng.integers(1, 7, size=3))
print("   three normal draws:  ", rng.normal(loc=0.0, scale=1.0, size=3))
shuffled = rng.permutation(len(X))   # the row numbers 0..177 in random order
print("   first five shuffled row numbers:", shuffled[:5])
print("   same seed again gives the same rolls:",
      np.random.default_rng(42).integers(1, 7, size=3))

# --- 7. Dot product and matrix multiply ---------------------------------------
# A dot product multiplies two vectors pair by pair and adds up the results.
# It is the "weighted sum" inside the neuron from Day 6.
weights = rng.normal(size=13)        # one made-up weight per measurement
one_wine = X_std[0]
by_hand = sum(one_wine[i] * weights[i] for i in range(13))
print("\n7. Dot product and matrix multiply")
print(f"   by hand: {by_hand:.4f}   np.dot: {np.dot(one_wine, weights):.4f}")

# The @ operator does that for every wine at once: (178, 13) @ (13,) -> (178,)
all_scores = X_std @ weights
print("   X_std @ weights ->", all_scores.shape, " first three:", all_scores[:3])

# With a (13, 3) weight matrix we get three scores per wine. This single line
# is one layer of a neural network: (178, 13) @ (13, 3) -> (178, 3)
W = rng.normal(size=(13, 3))
print("   X_std @ W       ->", (X_std @ W).shape, "(inner sizes 13 and 13 must match)")

# --- 8. Two classic surprises -------------------------------------------------
print("\n8. Surprises")
# (a) A slice is a VIEW of the same memory, not a copy.
original = np.array([10, 20, 30, 40])
view = original[:2]
view[0] = 999                        # this also changes `original`
print("   after changing a slice, the original is:", original)
safe = original[:2].copy()           # .copy() gives independent memory
safe[0] = -1
print("   after changing a .copy(), the original is:", original)

# (b) An array has ONE dtype. An integer array silently drops the decimals.
counts = np.array([1, 2, 3])         # whole numbers in, so an integer dtype
counts[0] = 2.9
print("   int array after counts[0] = 2.9:", counts, " (2.9 became 2)")
print("   [7, 8, 9] / 2  ->", np.array([7, 8, 9]) / 2, "   true division gives floats")
print("   [7, 8, 9] // 2 ->", np.array([7, 8, 9]) // 2, "         floor division stays integer")
