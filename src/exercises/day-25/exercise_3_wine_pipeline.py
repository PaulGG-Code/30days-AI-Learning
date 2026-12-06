"""
Day 25, Exercise 3: Your own pipeline on a new dataset

The Wine dataset: 178 wines, 13 chemical measurements each, 3 grape varieties.
Build the same pipeline as the lesson's Iris example. The script runs as it is,
but it prints a placeholder accuracy of 0.00 until you fill in the TODOs.
"""
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Data collection
wine = load_wine()
X, y = wine.data, wine.target
print(f"{X.shape[0]} wines, {X.shape[1]} measurements, classes: {[str(n) for n in wine.target_names]}")

# TODO 1: split X and y into training and test sets.
#         Use test_size=0.3, random_state=42 and stratify=y.
X_train, X_test, y_train, y_test = X, X, y, y   # placeholder: no real split yet

# TODO 2: create a DecisionTreeClassifier(random_state=42) and train it on the training set.
model = None

# TODO 3: predict the classes of the test wines and compute the accuracy.
#         Then print a classification_report with target_names=wine.target_names.
test_accuracy = 0.0

print(f"Training wines: {len(X_train)}   Test wines: {len(X_test)}")
print(f"Test accuracy: {test_accuracy:.2f}")
