"""
Lesson 32 Example (part 1 of 2): How a decision tree picks its first question

A decision tree learns by asking one question at a time, such as
"is worst radius <= 16.8?". This script shows where that question comes from:

  1. measure how mixed a group of labels is (Gini impurity)
  2. score one candidate question by hand
  3. try every possible question and keep the best one
  4. check that scikit-learn's tree chose the same question
  5. print a small tree as text and read it

Data: the breast cancer dataset from Day 5 (569 tumours, 30 measurements,
label 0 = malignant, 1 = benign).

Runs in the browser: only numpy and scikit-learn are needed.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

data = load_breast_cancer()
feature_names = [str(name) for name in data.feature_names]
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=42, stratify=data.target
)


# --- 1. Gini impurity: how mixed is a group? ----------------------------------
def gini(labels):
    """0.0 means the group is pure (one class only). 0.5 is a 50/50 mix."""
    if len(labels) == 0:
        return 0.0
    share_benign = labels.mean()              # labels are 0 or 1, so the mean is a share
    share_malignant = 1 - share_benign
    return 1 - share_benign ** 2 - share_malignant ** 2


n = len(y_train)
print(f"Training set: {n} tumours, {int(y_train.sum())} benign, {int(n - y_train.sum())} malignant")
print(f"Gini impurity before any question: {gini(y_train):.3f}")


# --- 2. Score one question by hand --------------------------------------------
def score_question(column, threshold, show=False):
    """Weighted Gini of the two groups made by 'is this feature <= threshold?'."""
    goes_left = X_train[:, column] <= threshold          # True = answer is yes
    left, right = y_train[goes_left], y_train[~goes_left]
    weighted = (len(left) * gini(left) + len(right) * gini(right)) / n
    if show:
        print(f"  yes: {len(left):3d} tumours, {int(left.sum()):3d} benign,"
              f" {int(len(left) - left.sum()):3d} malignant  -> Gini {gini(left):.3f}")
        print(f"  no:  {len(right):3d} tumours, {int(right.sum()):3d} benign,"
              f" {int(len(right) - right.sum()):3d} malignant  -> Gini {gini(right):.3f}")
        print(f"  weighted average Gini after the question: {weighted:.3f}")
    return weighted


column = feature_names.index("mean radius")
print("\nCandidate question: is mean radius <= 15.0?")
score_question(column, 15.0, show=True)

# --- 3. Try every question and keep the best ----------------------------------
# For each feature, the candidate thresholds are the midpoints between
# neighbouring values that occur in the training data.
best_score, best_column, best_threshold = 1.0, None, None
questions_tried = 0
for column in range(X_train.shape[1]):
    values = np.unique(X_train[:, column])               # sorted, no repeats
    for threshold in (values[:-1] + values[1:]) / 2:
        score = score_question(column, threshold)
        questions_tried += 1
        if score < best_score:
            best_score, best_column, best_threshold = score, column, threshold

print(f"\nTried {questions_tried} questions across {X_train.shape[1]} features.")
print(f"Best question: is {feature_names[best_column]} <= {best_threshold:.3f}?")
score_question(best_column, best_threshold, show=True)

# --- 4. Does scikit-learn agree? ----------------------------------------------
stump = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X_train, y_train)
print("\nscikit-learn's one-question tree chose:",
      f"{feature_names[stump.tree_.feature[0]]} <= {stump.tree_.threshold[0]:.3f}")
print(f"That single question gets {stump.score(X_test, y_test):.3f} accuracy on the test set.")

# --- 5. A small tree, printed as text -----------------------------------------
# The tree repeats the same search inside each group, then inside each of
# those groups, until it reaches max_depth or a group is pure.
tree = DecisionTreeClassifier(max_depth=2, random_state=42).fit(X_train, y_train)
print("\nA tree allowed two questions in a row (class 0 = malignant, 1 = benign):")
print(export_text(tree, feature_names=feature_names, show_weights=True))
print(f"Depth-2 tree, test accuracy: {tree.score(X_test, y_test):.3f}")
