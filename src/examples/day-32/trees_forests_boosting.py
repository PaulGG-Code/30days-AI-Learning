"""
Lesson 32 Example (part 2 of 2): One tree, a forest, and boosting

Part 1 showed how a tree chooses a question. This script shows what happens
when trees grow deep, why one tree is shaky, and two ways of combining many
trees into a better model:

  1. depth and overfitting: train vs test accuracy as the tree grows
  2. instability: small changes in the data give different trees
  3. random forest: many different trees vote
  4. gradient boosting: each small tree corrects the ones before it
  5. feature importances, and one way they mislead

Data: the breast cancer dataset (label 0 = malignant, 1 = benign).

Runs in the browser: numpy, scikit-learn and matplotlib only.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

data = load_breast_cancer()
feature_names = [str(name) for name in data.feature_names]
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=42, stratify=data.target
)
print(f"{len(X_train)} training tumours, {len(X_test)} test tumours, {X_train.shape[1]} features")

# --- 1. Depth and overfitting -------------------------------------------------
# max_depth = how many questions the tree may ask in a row.
print("\n1. One tree, allowed to grow deeper and deeper")
print("   depth  leaves  train accuracy  test accuracy")
depths = [1, 2, 3, 4, 5, 6, 7]
train_scores, test_scores = [], []
for depth in depths:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_train, y_train)
    train_scores.append(tree.score(X_train, y_train))
    test_scores.append(tree.score(X_test, y_test))
    print(f"   {depth:5d}  {tree.get_n_leaves():6d}  {train_scores[-1]:14.3f}  {test_scores[-1]:13.3f}")
print("   Training accuracy climbs to 1.000: the tree has memorised its examples.")
print("   Test accuracy stopped improving several questions earlier.")

plt.figure(figsize=(6, 4))
plt.plot(depths, train_scores, marker="o", label="training set")
plt.plot(depths, test_scores, marker="o", label="test set")
plt.xlabel("max_depth (questions in a row)")
plt.ylabel("accuracy")
plt.title("A deeper tree memorises more, but does not generalise better")
plt.legend()
plt.tight_layout()
plt.show()

# --- 2. Instability -----------------------------------------------------------
# Train five full trees, each on a "bootstrap sample": 398 training tumours
# drawn at random WITH replacement, so some appear twice and some not at all.
print("\n2. Five trees, each trained on a slightly different sample of the same data")
rng = np.random.default_rng(0)
tree_predictions = []
for i in range(5):
    rows = rng.choice(len(X_train), size=len(X_train), replace=True)
    tree = DecisionTreeClassifier(random_state=42).fit(X_train[rows], y_train[rows])
    tree_predictions.append(tree.predict(X_test))
    first_feature = feature_names[tree.tree_.feature[0]]
    print(f"   tree {i + 1}: first question is about '{first_feature}',"
          f" test accuracy {tree.score(X_test, y_test):.3f}")
tree_predictions = np.array(tree_predictions)            # shape (5 trees, 171 tumours)
votes_benign = tree_predictions.sum(axis=0)              # how many of the 5 say "benign"
disagree = (votes_benign > 0) & (votes_benign < 5)
print(f"   The five trees disagree on {int(disagree.sum())} of {len(y_test)} test tumours.")

# Let them vote. This is "bagging" done by hand.
majority = (votes_benign >= 3).astype(int)
print(f"   Majority vote of the five trees: test accuracy {(majority == y_test).mean():.3f}")

# --- 3. Random forest ---------------------------------------------------------
# The same idea with more trees, plus one extra trick: at each split a tree may
# only look at a random handful of the features, which makes the trees differ more.
print("\n3. Random forest: more trees, more votes")
for n_trees in [1, 5, 25, 100]:
    forest = RandomForestClassifier(n_estimators=n_trees, random_state=42).fit(X_train, y_train)
    print(f"   {n_trees:3d} trees: test accuracy {forest.score(X_test, y_test):.3f}")

# --- 4. Gradient boosting -----------------------------------------------------
# Trees are built one after another. Each new small tree is trained on the
# errors the model so far still makes, and its correction is added in.
print("\n4. Gradient boosting: 100 small trees (two questions deep), added one at a time")
boosted = GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.1,
                                     random_state=42).fit(X_train, y_train)
train_wrong = [int((pred != y_train).sum()) for pred in boosted.staged_predict(X_train)]
test_wrong = [int((pred != y_test).sum()) for pred in boosted.staged_predict(X_test)]
print("   trees so far  training mistakes  test mistakes")
for n_trees in [1, 5, 10, 25, 50, 100]:
    print(f"   {n_trees:12d}  {train_wrong[n_trees - 1]:17d}  {test_wrong[n_trees - 1]:13d}")
print(f"   Final test accuracy: {boosted.score(X_test, y_test):.3f}")

plt.figure(figsize=(6, 4))
plt.plot(range(1, 101), train_wrong, label="training set (398 tumours)")
plt.plot(range(1, 101), test_wrong, label="test set (171 tumours)")
plt.xlabel("number of trees added so far")
plt.ylabel("tumours classified wrongly")
plt.title("Boosting: each tree corrects some remaining mistakes")
plt.legend()
plt.tight_layout()
plt.show()

# --- 5. Feature importances, and their limits ---------------------------------
# An importance is the share of the total impurity reduction that came from
# splits on that feature. The importances of a model add up to 1.
# (`forest` is the 100-tree forest trained at the end of step 3.)
order = np.argsort(forest.feature_importances_)[::-1]    # largest first
print("\n5. Random forest feature importances (top 5 of 30)")
for column in order[:5]:
    print(f"   {feature_names[column]:<22} {forest.feature_importances_[column]:.3f}")

# The limit: copy the top feature three more times and train again. The feature
# is exactly as useful as before, but the four identical columns now share the credit.
top = order[0]
copies = np.repeat(X_train[:, [top]], 3, axis=1)         # three identical columns
X_with_copies = np.hstack([X_train, copies])
forest_copies = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_with_copies, y_train)
importance_now = forest_copies.feature_importances_[top]
importance_of_copies = forest_copies.feature_importances_[-3:]
print(f"\n   After adding three exact copies of '{feature_names[top]}':")
print(f"   importance of the original column: {importance_now:.3f}"
      f"   (was {forest.feature_importances_[top]:.3f})")
print("   importance of each copy:           " + "  ".join(f"{v:.3f}" for v in importance_of_copies))
print("   The measurement did not become less useful. Its credit was split.")
