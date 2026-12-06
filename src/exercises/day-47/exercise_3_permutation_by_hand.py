"""
Lesson 47, Exercise 3: Permutation importance, written by hand

The lesson used sklearn.inspection.permutation_importance. Here you write the
same idea yourself, so that it stops being a black box:

    importance of a feature = score on intact test data
                              - score after shuffling that one column

Data: the breast cancer dataset that ships with scikit-learn, using only its
first ten columns (ten measurements of a cell nucleus, such as radius and
texture). The model predicts whether a tumour is benign or malignant.
Teaching example only, not medical advice.

The script runs as it is, but every importance is a placeholder 0.000.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X = data.data[:, :10]
y = data.target
names = [str(name).replace("mean ", "") for name in data.feature_names[:10]]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)
model = RandomForestClassifier(n_estimators=100, random_state=0).fit(X_train, y_train)
baseline = model.score(X_test, y_test)
print(f"Test accuracy with intact data: {baseline:.3f}")


def importance_by_hand(model, X, y, column, n_repeats=10, seed=0):
    """Average drop in accuracy when one column of X is shuffled."""
    rng = np.random.default_rng(seed)
    drops = []
    for _ in range(n_repeats):
        # TODO 1: make a copy of X (never shuffle the original!).
        # TODO 2: replace the chosen column of the copy with a shuffled version
        #         of itself. rng.permutation(values) returns a shuffled copy.
        # TODO 3: append (baseline - accuracy on the shuffled copy) to drops.
        drops.append(0.0)   # placeholder
    return float(np.mean(drops))


mine = [importance_by_hand(model, X_test, y_test, column) for column in range(len(names))]
theirs = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=0)

print("\nfeature              by hand    scikit-learn")
for i in np.argsort(-theirs.importances_mean):
    print(f"{names[i]:<20} {mine[i]:+.3f}      {theirs.importances_mean[i]:+.3f}")

# TODO 4: print the name of the feature with the largest by-hand importance.
print("\nMost important feature by hand: (not computed yet)")
