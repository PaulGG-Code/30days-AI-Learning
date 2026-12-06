"""
Day 7, Exercise 4: Which measurements matter?

Each Iris flower has four measurements:
  column 0: sepal length   column 1: sepal width
  column 2: petal length   column 3: petal width
Your job: compare a model that sees only the two sepal measurements with a
model that sees only the two petal measurements.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=3, stratify=iris.target)


def evaluate(columns, name):
    """Train on the given feature columns only and print the results."""
    # TODO: keep only the chosen columns, e.g. X_train[:, columns]
    # TODO: train LogisticRegression(max_iter=1000) on the reduced training data
    # TODO: predict on the reduced test data
    # TODO: print the accuracy and the confusion matrix
    print(f"{name}: not implemented yet")


evaluate([0, 1, 2, 3], "All four features")
# TODO: call evaluate() for the sepal columns only and for the petal columns only
