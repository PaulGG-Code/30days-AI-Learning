"""
Day 30, Exercise 4: Capstone starter - from raw data to a packaged model

A complete small project in one file, using what Days 5, 25 and 27 taught:
  1. split the data            4. test the winner once on the test set
  2. compare three models      5. package it with pickle and reload it
  3. pick the best             6. predict with the reloaded model

Dataset: breast cancer measurements (569 tumours, 30 measurements, benign or
malignant). The script runs as it is, but the scores are placeholders.
"""
import pickle
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

data = load_breast_cancer()
X, y = data.data, data.target            # 0 = malignant, 1 = benign
print(f"{X.shape[0]} tumours, {X.shape[1]} measurements each")

# TODO 1: split into training and test sets (test_size=0.25, random_state=30, stratify=y).
X_train, X_test, y_train, y_test = X, X, y, y

candidates = {
    "decision tree": DecisionTreeClassifier(max_depth=4, random_state=30),
    "k-nearest neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
}

# TODO 2: score every candidate with 5-fold cross-validation on the training set
#         (cross_val_score(...).mean()) and store the result in scores[name].
scores = {name: 0.0 for name in candidates}
print("\nCross-validated accuracy:")
for name, score in scores.items():
    print(f"  {name:<22} {score:.3f}")

# TODO 3: pick the name with the highest score, fit that candidate on the training set,
#         and print a classification_report for the test set
#         (target_names=data.target_names).
best_name = None
print(f"\nBest model: {best_name}")

# TODO 4: package {"name": best_name, "model": the fitted model} with pickle.dumps,
#         reload it with pickle.loads, and check that the reloaded model gives the
#         same predictions on X_test as the original.
print("Packaged and reloaded: (not done yet)")
