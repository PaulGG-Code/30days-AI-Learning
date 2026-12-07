"""
Lesson 33, Exercise 3: Find and fix the leak

The data below is pure noise: 100 rows, 5,000 random columns, and labels
handed out at random (50 of each). Nothing can be learned from it, so an honest accuracy must be
close to 0.50.

The workflow below reports far more than that. It picks the 20 "best" columns
using ALL the rows, and only then cross-validates. Your job is to fix it by
moving the selection step inside a Pipeline.

The script runs as it is and prints the leaky score.
"""
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))               # 5,000 columns of random numbers
y = rng.permutation(np.repeat([0, 1], 50))     # 50 zeros and 50 ones in random order
print(f"Data: {X.shape[0]} rows, {X.shape[1]} columns of noise, labels assigned at random.")

# --- The leaky workflow --------------------------------------------------------
# SelectKBest keeps the k columns that best separate the two classes.
# Here it is fitted on ALL 100 rows, labels included, BEFORE cross-validation.
selector = SelectKBest(f_classif, k=20)
X_selected = selector.fit_transform(X, y)      # <-- the leak: every row's label was used
leaky_scores = cross_val_score(LogisticRegression(solver="liblinear"), X_selected, y, cv=5)
print(f"\nLeaky workflow:  accuracy {leaky_scores.mean():.2f}"
      f"   (folds: {', '.join(f'{s:.2f}' for s in leaky_scores)})")

# --- The honest workflow -------------------------------------------------------
# TODO 1: build a Pipeline with two steps: ("select", SelectKBest(f_classif, k=20))
#         and ("model", LogisticRegression(solver="liblinear")).
# TODO 2: cross-validate that pipeline on the FULL X (all 5,000 columns) with cv=5.
#         Inside each fold the pipeline will now choose its 20 columns from the
#         training rows only. Store the five scores in honest_scores.
honest_scores = None                           # placeholder

if honest_scores is None:
    print("Honest workflow: (not built yet)")
else:
    print(f"Honest workflow: accuracy {honest_scores.mean():.2f}"
          f"   (folds: {', '.join(f'{s:.2f}' for s in honest_scores)})")
