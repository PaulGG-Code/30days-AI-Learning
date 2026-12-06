"""
Day 5, Exercise 4: Catch overfitting with a validation set

A decision tree (Day 3) can be made more complex by letting it grow deeper.
You will train trees of different depths and compare their accuracy on the
training set with their accuracy on a validation set. Then you will pick
the best depth and give it one final exam on the test set.
"""
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 600 noisy points in two classes
X, y = make_moons(n_samples=600, noise=0.35, random_state=0)

# First split off 20% as the test set, then split the rest into
# training (60% of all data) and validation (20% of all data).
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, random_state=0)
print(f"Training: {len(X_train)}, validation: {len(X_val)}, test: {len(X_test)}")

depths = [1, 2, 3, 5, 8, 12, 20]
best_depth = None
best_val_accuracy = 0.0

print("\ndepth  train acc  validation acc")
for depth in depths:
    # TODO 1: create DecisionTreeClassifier(max_depth=depth, random_state=0)
    #         and fit it on the training set.

    # TODO 2: compute the accuracy on the training set and on the validation
    #         set with model.score(X, y), and print them next to the depth.

    # TODO 3: if the validation accuracy is the best so far, remember it
    #         in best_val_accuracy and remember the depth in best_depth.
    print(f"{depth:5d}  (not computed yet)")

# TODO 4: train one more tree with max_depth=best_depth on the training set
#         and print its accuracy on the TEST set. This is the final exam,
#         so it happens only once.
print(f"\nBest depth: {best_depth}")
