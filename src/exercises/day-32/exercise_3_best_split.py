"""
Lesson 32, Exercise 3: Find a tree's first question yourself

The lesson found the best first split for two classes. Here you do it for the
Wine dataset, which has THREE grape varieties, so the Gini function has to
handle any number of classes.

The script runs as it is, but gini() and the search are placeholders, so "your"
best question is empty. Fill in the three TODOs until your answer matches the
one scikit-learn prints.
"""
import numpy as np
from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier

wine = load_wine()
X, y = wine.data, wine.target                  # 178 wines, 13 features, classes 0, 1, 2
feature_names = [str(name) for name in wine.feature_names]
n = len(y)


def gini(labels):
    """Gini impurity of a group of labels: 1 - (sum of squared class shares)."""
    # TODO 1: make this work for any number of classes.
    #   np.bincount(labels) counts how many labels are 0, how many are 1, ...
    #   Divide the counts by len(labels) to get shares, square them, sum them,
    #   and subtract from 1. Return 0.0 for an empty group.
    return 0.0                                 # placeholder


def score_question(column, threshold):
    """Weighted average Gini of the two groups made by 'feature <= threshold?'."""
    # TODO 2: split y into the wines that go left (X[:, column] <= threshold) and
    #   the rest, and return the size-weighted average of their Gini impurities.
    return 1.0                                 # placeholder


print(f"Gini impurity of all {n} wines: {gini(y):.3f}   (should be 0.658)")

best_score, best_column, best_threshold = 1.0, None, None
# TODO 3: loop over every column, and over every midpoint between neighbouring
#   values in that column (np.unique gives the sorted values). Keep the question
#   with the LOWEST score in best_score, best_column, best_threshold.

if best_column is None:
    print("Your best question: (none yet)")
else:
    print(f"Your best question: is {feature_names[best_column]} <= {best_threshold:.3f}?"
          f"   weighted Gini {best_score:.3f}")

# The answer to match: a one-question tree from scikit-learn.
stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
print(f"scikit-learn chose: is {feature_names[stump.tree_.feature[0]]}"
      f" <= {stump.tree_.threshold[0]:.3f}?")
