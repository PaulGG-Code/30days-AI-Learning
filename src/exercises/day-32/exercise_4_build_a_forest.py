"""
Lesson 32, Exercise 4: Build a random forest out of single trees

This extends the lesson's second example, on a harder problem: recognising
handwritten digits (1,797 small images, 64 pixel values each, 10 classes).
A random forest is three ideas:

  1. give every tree its own bootstrap sample of the training data
  2. let every split look at only a random handful of features
  3. let the trees vote

You will build one from plain DecisionTreeClassifiers and compare it with a
single tree and with scikit-learn's RandomForestClassifier.

The script runs as it is, but "your forest" is one tree repeated 50 times, so
it scores the same as a single tree. Fill in the three TODOs.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

data = load_digits()                           # labels are the digits 0 to 9
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=42, stratify=data.target
)

single_tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
print(f"Single full-depth tree:       test accuracy {single_tree.score(X_test, y_test):.3f}")

# --- Your forest ---------------------------------------------------------------
N_TREES = 50
rng = np.random.default_rng(0)
trees = []
for i in range(N_TREES):
    # TODO 1: draw a bootstrap sample: len(X_train) row numbers chosen at random
    #         WITH replacement. Hint: rng.choice(len(X_train), size=..., replace=True)
    rows = np.arange(len(X_train))             # placeholder: every row once, no randomness

    # TODO 2: make the trees differ more. Add max_features="sqrt" so each split
    #         only considers a random handful of features, and use random_state=i
    #         so every tree draws a different handful.
    tree = DecisionTreeClassifier(random_state=42)

    tree.fit(X_train[rows], y_train[rows])
    trees.append(tree)

# Every tree gives each test image 10 probabilities, one per digit.
# Stacked together: shape (N_TREES, number of test images, 10).
all_probabilities = np.array([tree.predict_proba(X_test) for tree in trees])
print("  shape of all_probabilities:", all_probabilities.shape)

# TODO 3: let the trees vote. Average the probabilities over the trees (which
#         axis disappears?) to get shape (number of test images, 10), then pick
#         the digit with the highest average for each image (argmax along axis=1).
forest_prediction = trees[0].predict(X_test)   # placeholder: only the first tree is heard

your_accuracy = (forest_prediction == y_test).mean()
print(f"Your forest of {N_TREES} trees:      test accuracy {your_accuracy:.3f}")

# How different are the trees from one another?
tree_scores = [tree.score(X_test, y_test) for tree in trees]
print(f"  individual trees range from {min(tree_scores):.3f} to {max(tree_scores):.3f}")

# --- The library version, for comparison ---------------------------------------
library_forest = RandomForestClassifier(n_estimators=N_TREES, random_state=42).fit(X_train, y_train)
print(f"scikit-learn's forest:        test accuracy {library_forest.score(X_test, y_test):.3f}")
