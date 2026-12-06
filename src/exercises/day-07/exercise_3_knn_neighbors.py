"""
Day 7, Exercise 3: How many neighbours?

K-Nearest Neighbors classifies a flower by looking at the k most similar
flowers in the training set. Your job: find out how the choice of k changes
the accuracy on the Iris test set.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=3, stratify=iris.target)


def knn_accuracy(k):
    """Train a KNN classifier with k neighbours; return (train accuracy, test accuracy)."""
    # TODO: create a KNeighborsClassifier with n_neighbors=k
    # TODO: fit it on X_train, y_train
    # TODO: return the accuracy on the training set and on the test set
    return 0.0, 0.0   # placeholder so the file runs


print(f"{'k':>4}{'train acc':>11}{'test acc':>10}")
for k in [1, 3, 5, 15, 50, 100]:
    train_acc, test_acc = knn_accuracy(k)
    print(f"{k:>4}{train_acc:>11.3f}{test_acc:>10.3f}")
