These exercises practise the lesson's main ideas: scoring a split with Gini impurity, judging what a tree model's numbers do and do not tell you, and building a forest from single trees.

## Exercise 1: Which question would the tree ask?

A spam filter's training set has 100 emails: 40 spam and 60 not spam. A decision tree is considering two first questions.

*   **Question A, "does the email contain the word 'free'?"** Yes: 30 emails, of which 25 are spam. No: 70 emails, of which 15 are spam.
*   **Question B, "was the email sent at night?"** Yes: 50 emails, of which 22 are spam. No: 50 emails, of which 18 are spam.

Work out the Gini impurity before any question, then the weighted Gini impurity after each question. Which question does the tree choose, and what does the result for question B tell you?

<details>
<summary>Show answer</summary>

Gini impurity is 1 minus the sum of the squared class shares.

**Before any question:** shares are 0.4 and 0.6, so `1 - 0.16 - 0.36 = 0.48`.

**Question A.**

*   Yes group (30 emails): shares 25/30 and 5/30, so `1 - 0.694 - 0.028 = 0.278`.
*   No group (70 emails): shares 15/70 and 55/70, so `1 - 0.046 - 0.617 = 0.337`.
*   Weighted average: `(30 * 0.278 + 70 * 0.337) / 100 = 0.319`.

**Question B.**

*   Yes group (50 emails): shares 0.44 and 0.56, so `1 - 0.194 - 0.314 = 0.493`.
*   No group (50 emails): shares 0.36 and 0.64, so `1 - 0.130 - 0.410 = 0.461`.
*   Weighted average: `(50 * 0.493 + 50 * 0.461) / 100 = 0.477`.

The tree chooses question A, because 0.319 is lower than 0.477. Question B barely changes the impurity (0.48 to 0.477): both of its groups are still close to the original 40/60 mix, so knowing the answer tells you almost nothing about whether an email is spam. A split is only useful if the groups it makes differ from each other in their mix of classes. Note also that the "yes" group of question B is more mixed than the data was before the split (0.493 against 0.48). That is allowed: only the weighted average is guaranteed not to rise.

</details>

## Exercise 2: Three conclusions from one forest

A teammate trains a random forest to predict which customers will cancel a subscription. The table has 20 columns, including `customer_id` (a unique number for each customer), `monthly_fee` and `yearly_fee` (which is always 12 times the monthly fee). They report three things:

1. "Training accuracy is 1.00, so the model is excellent."
2. "`customer_id` has the highest feature importance, so the ID number is the best predictor of cancelling."
3. "`monthly_fee` and `yearly_fee` both have low importance, so price does not matter to customers."

For each statement, say what is wrong and what you would do to check.

<details>
<summary>Show answer</summary>

**1. A perfect training score carries no information.** A forest of full-depth trees can memorise its training data, just as the single tree in the lesson reached 1.000 by depth 6 while its test accuracy stayed near 0.92. Ask for the cross-validated accuracy, or the accuracy on held-out customers, and compare it with a simple baseline such as always predicting "stays".

**2. The ID is a memorisation aid, not a predictor.** `customer_id` has a different value in every row, so it offers the trees a huge number of thresholds for carving out individual customers. Impurity-based importances favour features like that, and they are measured on the training data, so they reward memorising. A new customer's ID tells the model nothing. (If IDs were handed out in order of sign-up date, the ID may be acting as a rough stand-in for how long someone has been a customer, in which case use the sign-up date itself.) Check: remove the column and see whether the cross-validated score changes, or compute permutation importance on held-out data. Columns that identify a row should normally be dropped before training.

**3. The two fee columns are copies, so they split the credit.** `yearly_fee` is exactly 12 times `monthly_fee`, so they carry identical information, and every time a tree wants to split on price it can use either one. The lesson's experiment showed the same thing: adding three copies of the top feature halved its importance without making it any less useful. Check: drop one of the two columns and retrain. The remaining one will collect the importance of both. And even a high importance would only show that the model uses price to predict cancelling. It would not show that changing the price would change what customers do.

</details>

## Exercise 3: Find a tree's first question yourself

Open the "Run it" tab and pick `exercise_3_best_split.py` from the file list. The lesson found the best first split for a two-class problem. This exercise does the same for the Wine dataset, which has three classes, so `gini` has to work for any number of classes. Complete the three TODOs: write `gini` using `np.bincount`, write `score_question`, and write the search over every feature and threshold. You are done when the script prints a Gini impurity of 0.658 for all 178 wines and your best question is the same as the one scikit-learn chose.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier

wine = load_wine()
X, y = wine.data, wine.target                  # 178 wines, 13 features, classes 0, 1, 2
feature_names = [str(name) for name in wine.feature_names]
n = len(y)


def gini(labels):
    """Gini impurity of a group of labels: 1 - (sum of squared class shares)."""
    if len(labels) == 0:
        return 0.0
    shares = np.bincount(labels) / len(labels)
    return 1 - (shares ** 2).sum()


def score_question(column, threshold):
    """Weighted average Gini of the two groups made by 'feature <= threshold?'."""
    goes_left = X[:, column] <= threshold
    left, right = y[goes_left], y[~goes_left]
    return (len(left) * gini(left) + len(right) * gini(right)) / n


print(f"Gini impurity of all {n} wines: {gini(y):.3f}   (should be 0.658)")

best_score, best_column, best_threshold = 1.0, None, None
for column in range(X.shape[1]):
    values = np.unique(X[:, column])
    for threshold in (values[:-1] + values[1:]) / 2:
        score = score_question(column, threshold)
        if score < best_score:
            best_score, best_column, best_threshold = score, column, threshold

if best_column is None:
    print("Your best question: (none yet)")
else:
    print(f"Your best question: is {feature_names[best_column]} <= {best_threshold:.3f}?"
          f"   weighted Gini {best_score:.3f}")

# The answer to match: a one-question tree from scikit-learn.
stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
print(f"scikit-learn chose: is {feature_names[stump.tree_.feature[0]]}"
      f" <= {stump.tree_.threshold[0]:.3f}?")
```

Output:

```text
Gini impurity of all 178 wines: 0.658   (should be 0.658)
Your best question: is proline <= 755.000?   weighted Gini 0.407
scikit-learn chose: is proline <= 755.000?
```

`np.bincount(labels)` returns how many labels are 0, how many are 1 and how many are 2. Dividing by the group size turns the counts into shares, and the rest is the same formula as before. With three nearly equal classes the starting impurity is 0.658, close to the maximum for three classes, which is `1 - 3 * (1/3) ** 2 = 0.667`.

One question about proline brings it down to 0.407. It cannot go much lower in one step: a single yes-or-no question makes two groups, and there are three varieties to separate, so at least one group must stay mixed. That is why trees need depth.

</details>

## Exercise 4: Build a random forest out of single trees

Open the "Run it" tab and pick `exercise_4_build_a_forest.py`. This extends the lesson's second example to a harder problem, recognising handwritten digits. A single full-depth tree scores 0.852 on the test set. Build a forest by hand from 50 `DecisionTreeClassifier`s: give each tree its own bootstrap sample, restrict each split to a random handful of features with `max_features="sqrt"`, and combine the trees by averaging their predicted probabilities. As it stands, the starter trains the same tree 50 times, so "your forest" also scores 0.852. You are done when your forest scores above 0.95, close to scikit-learn's own forest. Then look at the line reporting the range of the individual trees' scores and explain what you see.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

data = load_digits()                           # labels are the digits 0 to 9
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=42, stratify=data.target
)

single_tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
print(f"Single full-depth tree:       test accuracy {single_tree.score(X_test, y_test):.3f}")

# --- Your forest ---------------------------------------------------------------
N_TREES = 50
rng = np.random.default_rng(0)
trees = []
for i in range(N_TREES):
    # 1. a bootstrap sample: row numbers drawn at random WITH replacement
    rows = rng.choice(len(X_train), size=len(X_train), replace=True)
    # 2. each split may only look at a random handful of the features
    tree = DecisionTreeClassifier(max_features="sqrt", random_state=i)
    tree.fit(X_train[rows], y_train[rows])
    trees.append(tree)

# Every tree gives each test image 10 probabilities, one per digit.
# Stacked together: shape (N_TREES, number of test images, 10).
all_probabilities = np.array([tree.predict_proba(X_test) for tree in trees])
print("  shape of all_probabilities:", all_probabilities.shape)

# 3. the vote: average over the trees (axis 0), then take the most likely digit
average_probabilities = all_probabilities.mean(axis=0)        # shape (540, 10)
forest_prediction = average_probabilities.argmax(axis=1)

your_accuracy = (forest_prediction == y_test).mean()
print(f"Your forest of {N_TREES} trees:      test accuracy {your_accuracy:.3f}")

# How different are the trees from one another?
tree_scores = [tree.score(X_test, y_test) for tree in trees]
print(f"  individual trees range from {min(tree_scores):.3f} to {max(tree_scores):.3f}")

# --- The library version, for comparison ---------------------------------------
library_forest = RandomForestClassifier(n_estimators=N_TREES, random_state=42).fit(X_train, y_train)
print(f"scikit-learn's forest:        test accuracy {library_forest.score(X_test, y_test):.3f}")
```

Output:

```text
Single full-depth tree:       test accuracy 0.852
  shape of all_probabilities: (50, 540, 10)
Your forest of 50 trees:      test accuracy 0.965
  individual trees range from 0.715 to 0.813
scikit-learn's forest:        test accuracy 0.959
```

Look at the individual trees: every one of them scores between 0.715 and 0.813, which is worse than the plain single tree (0.852). Each was handicapped twice, by seeing only a bootstrap sample and by being allowed only a random handful of pixels at each split. Yet their average scores 0.965, far better than any of them and far better than the unhandicapped tree. The handicaps are the point. They make the trees wrong in different ways, and mistakes that differ cancel out in the vote, while the things the trees get right are reinforced.

Averaging probabilities, as here, is also what scikit-learn's `RandomForestClassifier` does. Your forest and the library's differ by a few images only because they drew different random samples.

A note on the data: these are tiny 8-by-8 images, small enough for a forest to do well. On full-size photographs, where there are far more pixels and each one means little alone, neural networks are the right tool, as the lesson explained.

</details>
