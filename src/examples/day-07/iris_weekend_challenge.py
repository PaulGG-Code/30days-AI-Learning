"""
Day 7 Example: The Weekend Challenge, Solved
Classify Iris flowers with two simple models, evaluate them with the Week 1
metrics, and see how much the result depends on the train/test split.
Runs in the browser: uses only scikit-learn and numpy.
"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

# 1. Load the dataset: 150 flowers, 4 measurements each, 3 species
iris = load_iris()
X, y = iris.data, iris.target
print("Features:", iris.feature_names)
print("Species: ", [str(name) for name in iris.target_names])
print("Shape of X:", X.shape, "| flowers per species:", np.bincount(y))

# 2. Split the data. stratify=y keeps the three species balanced in both parts.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=3, stratify=y)
print(f"\nTraining flowers: {len(X_train)}, test flowers: {len(X_test)}")

# 3-6. Train two classifiers and evaluate each one on the unseen test set
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "K-Nearest Neighbors (k=5)": KNeighborsClassifier(n_neighbors=5),
}

for name, model in models.items():
    model.fit(X_train, y_train)          # learn from the labeled examples
    y_pred = model.predict(X_test)       # predict species for unseen flowers

    print(f"\n--- {name} ---")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.3f}")
    print(f"Precision: {precision_score(y_test, y_pred, average='weighted'):.3f}")
    print(f"Recall:    {recall_score(y_test, y_pred, average='weighted'):.3f}")
    print(f"F1-score:  {f1_score(y_test, y_pred, average='weighted'):.3f}")
    print("Confusion matrix (rows = true species, columns = predicted):")
    print(confusion_matrix(y_test, y_pred))

    # Which flowers did the model get wrong?
    for i in np.where(y_pred != y_test)[0]:
        print(f"  Mistake: a {iris.target_names[y_test[i]]} with measurements "
              f"{X_test[i]} was called {iris.target_names[y_pred[i]]}")

# 7. Reflect: one split is only one roll of the dice.
# With just 30 test flowers, a single mistake changes accuracy by 3.3 points,
# so we repeat the experiment with 20 different splits and look at the spread.
print("\n--- How much does the split matter? (Logistic Regression, 20 splits) ---")
scores = []
for seed in range(20):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    model = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
    scores.append(accuracy_score(y_te, model.predict(X_te)))

print("Accuracies:", " ".join(f"{s:.2f}" for s in scores))
print(f"Lowest {min(scores):.2f}, highest {max(scores):.2f}, "
      f"average {np.mean(scores):.3f}")
print("Lesson: report an average over several splits, not one lucky number.")
