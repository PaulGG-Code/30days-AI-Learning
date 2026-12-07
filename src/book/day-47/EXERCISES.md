These exercises practise reading explanations with care: comparing coefficients fairly, telling a model's reliance from a real-world cause, and measuring importance yourself, one column and one group at a time.

## Exercise 1: The coefficient that looked tiny

A bank trains a logistic regression on raw, unscaled features to predict whether a loan will be repaid. Two of its coefficients are `income` (in euros per year): 0.00004, and `late_payments` (count in the last two years): -0.9. A manager reads the table and says: "Income barely matters; late payments are more than twenty thousand times as important." In the training data, income has a standard deviation of 20,000 euros and late payments a standard deviation of 1.2. Is the manager right? Work out the numbers.

<details>
<summary>Show answer</summary>

No. A coefficient is the effect of one unit, and the units here are not comparable: one euro of yearly income against one whole late payment. Compare the effect of one typical step instead, by multiplying each coefficient by its feature's standard deviation:

*   income: `0.00004 * 20000 = 0.8`
*   late payments: `-0.9 * 1.2 = -1.08`

On that fair scale the two features have effects of similar size, in opposite directions. Late payments still weigh a little more, but by a factor of about 1.35, not twenty thousand. The reliable way to get this table directly is to standardise the features before fitting, as the lesson did; then every coefficient already means "per standard deviation".

</details>

## Exercise 2: The gym that wanted to force visits

A gym chain trains a model to predict which members will cancel. Permutation importance on the test set puts `visits_last_month` far ahead of every other feature. Two proposals follow. Marketing says: "Visits prevent cancelling, so let us send every member vouchers to make them visit more, and cancellations will fall." An analyst says: "`age` and `years_as_member` both have importance near zero, so delete both columns." What is wrong with each proposal, and what would you do instead?

<details>
<summary>Show answer</summary>

**Marketing** has read a description of the model as a cause in the world. The importance score says the model's predictions depend on visit counts. It does not say that visits keep people from cancelling. More likely both come from something else: a member who has lost interest visits less and then cancels. Pushing up the visit count of a member who has already lost interest need not change their mind. The only way to know whether vouchers reduce cancellations is an experiment: send vouchers to a random half of members and compare cancellation rates.

**The analyst** has forgotten correlated features. Older members have usually been members for longer, so the two columns carry much of the same information. Shuffling one alone costs little because the model reads it from the other, and so each looks unimportant. Deleting both might remove something the model needs. The check is direct: shuffle the two columns together (exercise 4), or retrain without both and compare the cross-validated score. If the score holds, delete them; if it falls, keep at least one.

</details>

## Exercise 3: Permutation importance by hand

Open the "Run it" tab and pick `exercise_3_permutation_by_hand.py` from the file list. It trains a random forest on ten measurements from the breast cancer dataset (a teaching example, not medical advice) and prints a by-hand importance of 0.000 for every feature next to scikit-learn's numbers. Complete the TODOs in `importance_by_hand`: copy the test data, shuffle one column, and record the drop in accuracy. You are done when your column shows real numbers, the same two features lead both columns, and the last line names the most important feature. Your numbers will not match scikit-learn's exactly. Before reading the answer, decide why.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X = data.data[:, :10]
y = data.target
names = [str(name).replace("mean ", "") for name in data.feature_names[:10]]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)
model = RandomForestClassifier(n_estimators=100, random_state=0).fit(X_train, y_train)
baseline = model.score(X_test, y_test)
print(f"Test accuracy with intact data: {baseline:.3f}")


def importance_by_hand(model, X, y, column, n_repeats=10, seed=0):
    """Average drop in accuracy when one column of X is shuffled."""
    rng = np.random.default_rng(seed)
    drops = []
    for _ in range(n_repeats):
        X_shuffled = X.copy()
        X_shuffled[:, column] = rng.permutation(X_shuffled[:, column])
        drops.append(baseline - model.score(X_shuffled, y))
    return float(np.mean(drops))


mine = [importance_by_hand(model, X_test, y_test, column) for column in range(len(names))]
theirs = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=0)

print("\nfeature              by hand    scikit-learn")
for i in np.argsort(-theirs.importances_mean):
    print(f"{names[i]:<20} {mine[i]:+.3f}      {theirs.importances_mean[i]:+.3f}")

print(f"\nMost important feature by hand: {names[int(np.argmax(mine))]}")
```

Output:

```text
Test accuracy with intact data: 0.918

feature              by hand    scikit-learn
concave points       +0.025      +0.019
concavity            +0.016      +0.015
texture              -0.001      +0.013
perimeter            +0.001      +0.000
smoothness           +0.004      +0.000
fractal dimension    +0.001      -0.001
radius               +0.002      -0.001
symmetry             -0.001      -0.003
area                 -0.005      -0.006
compactness          -0.008      -0.008

Most important feature by hand: concave points
```

Both columns put `concave points` and `concavity` on top. The rest differ slightly because the two methods drew different random shuffles. With 171 test patients, one patient changing sides moves accuracy by about 0.006, so differences of 0.01 are noise. That is why the lesson told you to look at the spread before trusting a ranking.

Something else should bother you: the forest is 92% accurate, yet no single feature costs more than a few points when shuffled. Exercise 4 explains why.

</details>

## Exercise 4: When nothing seems to matter

Open the "Run it" tab and pick `exercise_4_correlated_groups.py`. This extends exercise 3. In this data `radius`, `perimeter` and `area` all measure the size of the cell nucleus and are almost perfectly correlated. Complete `group_importance` so that it shuffles several columns together, using the same row order for the whole group, and add a second group for the three shape measurements. You are done when the size group's importance is above 0.10 while the three size features shuffled one at a time sum to about zero.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X = data.data[:, :10]
y = data.target
names = [str(name).replace("mean ", "") for name in data.feature_names[:10]]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)
model = RandomForestClassifier(n_estimators=100, random_state=0).fit(X_train, y_train)
baseline = model.score(X_test, y_test)
print(f"Test accuracy with intact data: {baseline:.3f}")

size = [names.index("radius"), names.index("perimeter"), names.index("area")]
print("\nCorrelation between radius, perimeter and area:")
print(np.corrcoef(X_train[:, size].T).round(3))


def group_importance(model, X, y, columns, n_repeats=10, seed=0):
    """Average drop in accuracy when all the given columns are shuffled TOGETHER."""
    rng = np.random.default_rng(seed)
    drops = []
    for _ in range(n_repeats):
        X_shuffled = X.copy()
        order = rng.permutation(len(X))
        for column in columns:
            X_shuffled[:, column] = X[order, column]
        drops.append(baseline - model.score(X_shuffled, y))
    return float(np.mean(drops))


print("\nOne column at a time:")
single = {}
for column in size:
    single[column] = group_importance(model, X_test, y_test, [column])
    print(f"  {names[column]:<10} {single[column]:+.3f}")
print(f"  sum of the three: {sum(single.values()):+.3f}")

print("\nWhole groups at once:")
groups = {
    "size  (radius, perimeter, area)": size,
    "shape (compactness, concavity, concave points)": [
        names.index("compactness"), names.index("concavity"), names.index("concave points")
    ],
}
for label, columns in groups.items():
    print(f"  {label:<48} {group_importance(model, X_test, y_test, columns):+.3f}")
```

Output:

```text
Test accuracy with intact data: 0.918

Correlation between radius, perimeter and area:
[[1.    0.998 0.986]
 [0.998 1.    0.986]
 [0.986 0.986 1.   ]]

One column at a time:
  radius     +0.002
  perimeter  +0.001
  area       -0.005
  sum of the three: -0.002

Whole groups at once:
  size  (radius, perimeter, area)                  +0.139
  shape (compactness, concavity, concave points)   +0.156
```

One at a time, the size features look worthless: the three importances sum to about zero. Shuffled together, they cost 14 points of accuracy. Nothing about the model changed between the two measurements. When one size column is scrambled, the forest reads the same information from the other two, so single-column permutation importance reports that each one can be spared. That is true of each alone and false of the group.

In practice: before you declare a feature unimportant, check what it is correlated with, and measure correlated features as a group.

</details>
