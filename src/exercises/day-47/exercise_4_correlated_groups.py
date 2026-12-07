"""
Lesson 47, Exercise 4: When "nothing matters": correlated features

Exercise 3 ended with a puzzle. The forest is 92% accurate, yet shuffling any
single column costs almost nothing. Does no feature matter?

The answer is in the data. radius, perimeter and area all measure the SIZE of
the cell nucleus and move together almost perfectly. Shuffle one, and the model
reads the same information from the other two.

Your job: shuffle a whole GROUP of columns at once and see what the model
really depends on. Teaching example only, not medical advice.

The script runs as it is, but every group importance is a placeholder 0.000.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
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

# How strongly do the three size measurements move together? (1.0 = perfectly)
size = [names.index("radius"), names.index("perimeter"), names.index("area")]
print("\nCorrelation between radius, perimeter and area:")
print(np.corrcoef(X_train[:, size].T).round(3))


def group_importance(model, X, y, columns, n_repeats=10, seed=0):
    """Average drop in accuracy when all the given columns are shuffled TOGETHER."""
    rng = np.random.default_rng(seed)
    drops = []
    for _ in range(n_repeats):
        X_shuffled = X.copy()
        # TODO 1: draw ONE random order of the rows: rng.permutation(len(X)).
        # TODO 2: for every column in `columns`, replace the column of X_shuffled
        #         with the values of X in that new row order. Using the same
        #         order for the whole group keeps a patient's radius, perimeter
        #         and area together, but detaches them from the rest of the row.
        # TODO 3: append (baseline - accuracy on X_shuffled) to drops.
        drops.append(0.0)   # placeholder
    return float(np.mean(drops))


print("\nOne column at a time:")
single = {}
for column in size:
    single[column] = group_importance(model, X_test, y_test, [column])
    print(f"  {names[column]:<10} {single[column]:+.3f}")
print(f"  sum of the three: {sum(single.values()):+.3f}")

print("\nWhole groups at once:")
groups = {
    "size  (radius, perimeter, area)": size,
    # TODO 4: add a second group called "shape (compactness, concavity, concave points)"
    #         with the indices of those three columns.
}
for label, columns in groups.items():
    print(f"  {label:<48} {group_importance(model, X_test, y_test, columns):+.3f}")
