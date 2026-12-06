"""
Day 29, Exercise 3: One project, four ideas from the course

Handwritten digits (8x8 pixel images, 1,797 of them). You chain:
  Day 2  look at the data        Day 5  split and evaluate
  Day 3  train a classifier      Day 5  find where it goes wrong

The script runs as it is, but it reports a placeholder accuracy of 0.000.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Day 2: the data. Each image is 64 numbers (pixel brightness 0-16) plus a label 0-9.
digits = load_digits()
X, y = digits.data, digits.target
print(f"{X.shape[0]} images, {X.shape[1]} pixels each")
print("The first image is a", y[0], "and looks like this:")
for row in digits.images[0]:
    print("  " + "".join("#" if pixel > 4 else "." for pixel in row))

# TODO 1 (Day 5): split into training and test sets
#         (test_size=0.25, random_state=29, stratify=y).
X_train, X_test, y_train, y_test = X, X, y, y

# TODO 2 (Day 3): train make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
#         on the training set and predict the test set.
y_pred = np.zeros_like(y_test)        # placeholder: predicts "0" for everything

# TODO 3 (Day 5): compute the real accuracy with accuracy_score.
accuracy = 0.0
print(f"\nTest accuracy: {accuracy:.3f}")

# TODO 4 (Day 5): find the most common mistake. Build confusion_matrix(y_test, y_pred),
#         set its diagonal to 0 with np.fill_diagonal, and use
#         np.unravel_index(matrix.argmax(), matrix.shape) to get (true digit, predicted digit).
print("Most common mistake: (not computed yet)")
