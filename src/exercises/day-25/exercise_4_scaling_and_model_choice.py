"""
Day 25, Exercise 4: Does preprocessing matter? Compare models fairly

Step 3 of the pipeline mentions scaling. Here you measure what it is worth.
You compare three candidates on the Wine data using 5-fold cross-validation
on the TRAINING set, pick the best, and only then open the test set.

The script runs as it is, but every score is a placeholder 0.000.
"""
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

wine = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    wine.data, wine.target, test_size=0.3, random_state=42, stratify=wine.target
)

# The measurements live on very different scales:
print("Largest value of 'proline':", X_train[:, 12].max())
print("Largest value of 'hue':    ", X_train[:, 10].max())

candidates = {
    "decision tree": DecisionTreeClassifier(random_state=42),
    "k-NN, raw features": KNeighborsClassifier(n_neighbors=5),
    # TODO 1: add a third candidate called "k-NN, scaled features".
    #         Use make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).
}

print("\nCross-validated accuracy on the training set:")
scores = {}
for name, candidate in candidates.items():
    # TODO 2: replace 0.0 with the mean of cross_val_score(candidate, X_train, y_train, cv=5).
    scores[name] = 0.0
    print(f"  {name:<24} {scores[name]:.3f}")

# TODO 3: find the name with the highest score, train that candidate on the whole
#         training set, and print its accuracy on the test set (use .score(X_test, y_test)).
best_name = None
print(f"\nBest candidate: {best_name}")
print("Test accuracy of the best candidate: (not computed yet)")
