"""
Day 25 Example: The Machine Learning Pipeline, End to End (Iris)

This is the lesson's Iris classifier as a complete, runnable script.
It walks through every step of the pipeline in order:

  1. define the problem      5. choose a model
  2. collect the data        6. train it
  3. look at / prepare it    7. evaluate on unseen data
  4. split it                8. tune a hyperparameter (without touching the test set)
                             9. use the model on a new flower

Runs in the browser: only scikit-learn, pandas and matplotlib are needed.
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# --- 1. Problem definition ---------------------------------------------------
# Given four measurements of an Iris flower, predict which of three species it is.

# --- 2. Data collection ------------------------------------------------------
iris = load_iris()
X = iris.data      # features: 150 flowers x 4 measurements (in cm)
y = iris.target    # labels: 0 = setosa, 1 = versicolor, 2 = virginica

# --- 3. Look at the data (always do this before modelling) --------------------
df = pd.DataFrame(X, columns=iris.feature_names)
df["species"] = [iris.target_names[i] for i in y]
print("First rows of the data:")
print(df.head())
print("\nFlowers per species:")
print(df["species"].value_counts().to_string())
print("\nMissing values:", int(df.isna().sum().sum()))
# Iris is clean and numeric, so no cleaning is needed. A decision tree does not
# need feature scaling either. Real data is rarely this kind.

# --- 4. Data splitting -------------------------------------------------------
# stratify=y keeps the same share of each species in both parts.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print(f"\nTraining flowers: {len(X_train)}   Test flowers: {len(X_test)}")

# --- 5 + 6. Model selection and training -------------------------------------
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# --- 7. Evaluation on the unseen test set ------------------------------------
y_pred = model.predict(X_test)
print(f"\nTraining accuracy: {accuracy_score(y_train, model.predict(X_train)):.2f}")
print(f"Test accuracy:     {accuracy_score(y_test, y_pred):.2f}")
print("\nClassification report (test set):")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# --- 8. Hyperparameter tuning ------------------------------------------------
# max_depth limits how many questions the tree may ask in a row.
# We compare depths with 5-fold cross-validation on the TRAINING data only,
# so the test set stays a fair, untouched final exam.
print("Cross-validated accuracy for different tree depths:")
best_depth, best_score = None, 0.0
for depth in [1, 2, 3, 4, 5]:
    candidate = DecisionTreeClassifier(max_depth=depth, random_state=42)
    score = cross_val_score(candidate, X_train, y_train, cv=5).mean()
    print(f"  max_depth={depth}: {score:.3f}")
    if score > best_score:
        best_depth, best_score = depth, score

final_model = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
final_model.fit(X_train, y_train)
final_pred = final_model.predict(X_test)
print(f"Best depth: {best_depth}. Test accuracy of the tuned tree: "
      f"{accuracy_score(y_test, final_pred):.2f}")

# Which measurements does the tree rely on?
print("\nFeature importances:")
for name, importance in zip(iris.feature_names, final_model.feature_importances_):
    print(f"  {name:<18} {importance:.2f}")

# --- 9. Using the model ("deployment" in miniature) --------------------------
new_flower = [[5.1, 3.5, 1.4, 0.2]]   # sepal length, sepal width, petal length, petal width
predicted = final_model.predict(new_flower)[0]
print(f"\nNew flower {new_flower[0]} -> predicted species: {iris.target_names[predicted]}")

# A confusion matrix shows which species get mixed up with which.
ConfusionMatrixDisplay.from_predictions(
    y_test, final_pred, display_labels=iris.target_names, cmap="Blues"
)
plt.title("Iris test set: true vs predicted species")
plt.tight_layout()
plt.show()
