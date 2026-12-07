These exercises practise the two halves of the toolkit: reasoning about array shapes in numpy, and cleaning and summarising a table in pandas.

## Exercise 1: Thirty students, four tests

A teacher stores marks in a numpy array `scores` of shape `(30, 4)`: one row per student, one column per test. Without running anything, answer three questions.

1. Which call gives the class average on each test, and what is the shape of the result?
2. The teacher wants to know how far each mark is from that student's own average and writes `scores - scores.mean(axis=1)`. It fails. Why, and what is the fix?
3. The four tests count 10%, 20%, 30% and 40% towards the final grade, stored as `weights = np.array([0.1, 0.2, 0.3, 0.4])`. Which single expression gives every student's final grade, and what shape does it have?

<details>
<summary>Show answer</summary>

1. `scores.mean(axis=0)`. The axis you name is the one that disappears: collapsing axis 0 (the 30 students) leaves one number per test, shape `(4,)`.

2. `scores.mean(axis=1)` has shape `(30,)`. Broadcasting lines shapes up from the right, so numpy compares 4 (from `(30, 4)`) with 30 (from `(30,)`). They are not equal and neither is 1, so it raises "operands could not be broadcast together". The fix is to keep the collapsed axis: `scores - scores.mean(axis=1, keepdims=True)`. The mean then has shape `(30, 1)`, the 1 stretches across the four tests, and each row has its own mean subtracted. If the array had been `(4, 4)` the wrong version would have run without any error and subtracted the wrong numbers, which is why printing shapes is a better habit than waiting for errors.

3. `scores @ weights`. The shapes are `(30, 4) @ (4,)`: the inner sizes match and disappear, leaving `(30,)`, one final grade per student. Each grade is the dot product of that student's four marks with the four weights. `scores * weights` would also run, but it multiplies element by element and returns a `(30, 4)` table of weighted marks, which would still need `.sum(axis=1)`.

</details>

## Exercise 2: The shrinking customer table

A table `df` has 1,000 customers and three columns: `age`, `city` and `income`. The `income` column is empty for 300 customers, all of whom signed up online, where the form never asked for it. A teammate writes:

```python
df = df.dropna()
print("Average customer age:", df["age"].mean())
df[df["age"] < 30]["segment"] = "young"
```

Name the two things that are wrong, say what each one does to the result, and say what you would write instead.

<details>
<summary>Show answer</summary>

**The `dropna()` throws away 300 customers to answer a question that did not need the income column.** `dropna()` removes every row with a gap in any column, so the table shrinks to 700 rows. Worse, the gaps are not random: every removed customer signed up online. If online customers tend to be younger (or older) than the rest, the "average customer age" is now the average age of customers who did not sign up online, and nothing in the output says so. The `age` column had no gaps, so the fix is simply not to drop anything: `df["age"].mean()` on the full table. If rows really must be dropped for a later step, drop them only for that step, and report how many went and who they were.

**The last line is a chained assignment, so it does nothing.** `df[df["age"] < 30]` builds a temporary copy of the young customers, `["segment"] = "young"` adds a column to that copy, and the copy is discarded. `df` has no `segment` column afterwards, and pandas prints a warning that is easy to miss. The fix is one `.loc` call that names the rows and the column together: `df.loc[df["age"] < 30, "segment"] = "young"`.

The general habit: after any step that can remove rows, print `df.shape`, and after any step that should add a column, check that the column is there.

</details>

## Exercise 3: The most similar wines, without a loop

Open the "Run it" tab and pick `exercise_3_nearest_wines.py` from the file list. It should find the five wines chemically closest to wine number 152, twice: once using the raw measurements and once using standardised ones. As it stands it uses placeholders and reports wines 1 to 5. Complete the three TODOs using broadcasting, `axis` and `np.argsort`, with no `for` loops inside the function. You are done when the raw features find 0 of 5 neighbours of the right variety and the standardised features find 5 of 5. Before you run it, predict why standardising makes such a difference (Day 25's exercise 4 is a hint).

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_wine

wine = load_wine()
X = wine.data                         # shape (178, 13)
y = wine.target                       # variety of each wine: 0, 1 or 2
QUERY = 152                           # the wine we want neighbours for
print("X shape:", X.shape, f"  wine {QUERY} is variety", y[QUERY])


def nearest_wines(features, query, how_many=5):
    """Return the row numbers of the wines closest to wine `query` (not counting itself)."""
    differences = features - features[query]              # (178, 13) - (13,)
    distances = np.sqrt((differences ** 2).sum(axis=1))   # shape (178,)
    order = np.argsort(distances)                         # nearest first
    return order[1:how_many + 1]                          # skip the query wine itself


X_std = (X - X.mean(axis=0)) / X.std(axis=0)

for label, features in [("raw features", X), ("standardised features", X_std)]:
    neighbours = nearest_wines(features, QUERY)
    same = int((y[neighbours] == y[QUERY]).sum())
    print(f"\nUsing {label}:")
    print("  five nearest wines:", neighbours)
    print("  their varieties:   ", y[neighbours])
    print(f"  {same} of 5 are the same variety as wine {QUERY}")
```

Output:

```text
X shape: (178, 13)   wine 152 is variety 2

Using raw features:
  five nearest wines: [ 75 102 113  63  61]
  their varieties:    [1 1 1 1 1]
  0 of 5 are the same variety as wine 152

Using standardised features:
  five nearest wines: [150 168 151 169 132]
  their varieties:    [2 2 2 2 2]
  5 of 5 are the same variety as wine 152
```

`features - features[query]` is `(178, 13) - (13,)`, so broadcasting subtracts the query wine from every row. Summing the squares along `axis=1` collapses the 13 columns and leaves one distance per wine.

On raw features the distance is almost entirely the difference in `proline`, because its values are in the hundreds and vary far more than any other column. Wine 152 has a low proline value for its variety (425), in the range where variety 1 wines are common, so all five "neighbours" come from the wrong variety. After standardising, all 13 measurements count equally and the five nearest wines are all variety 2. This is a k-nearest-neighbours classifier in a dozen lines of numpy.

</details>

## Exercise 4: Clean a table and summarise it

Open the "Run it" tab and pick `exercise_4_clean_and_summarise.py`. This extends the lesson's pandas example. The Wine table has had 20 proline readings removed, and because the script removed them itself, it can measure how far each filled-in value is from the truth. Complete the four TODOs: count the gaps, fill them with the whole-column median, fill them with the median of each wine's own variety (the starter gives a hint for `groupby(...).transform`), then build a per-variety summary table. You are done when the script reports 20 missing values, the per-variety fill has less than half the error of the whole-column fill, and the summary shows one row per variety with four columns.

<details>
<summary>Show answer</summary>

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine

pd.set_option("display.width", 120)
pd.set_option("display.precision", 2)

df = load_wine(as_frame=True).frame
df["variety"] = df["target"].map({0: "variety_A", 1: "variety_B", 2: "variety_C"})
true_proline = df["proline"].copy()            # the answers, kept to one side
rng = np.random.default_rng(7)
gaps = rng.choice(len(df), size=20, replace=False)
df.loc[gaps, "proline"] = np.nan

# Find
n_missing = int(df["proline"].isna().sum())
print("Missing proline values:", n_missing)

# Fill, two ways
filled_global = df["proline"].fillna(df["proline"].median())
variety_median = df.groupby("variety")["proline"].transform("median")
filled_by_variety = df["proline"].fillna(variety_median)


def average_error(filled):
    """Average distance between the filled-in values and the true ones."""
    if filled.isna().any():
        return float("nan")
    return (filled[gaps] - true_proline[gaps]).abs().mean()


print(f"Average error, whole-column median: {average_error(filled_global):.1f}")
print(f"Average error, per-variety median:  {average_error(filled_by_variety):.1f}")

# Keep the better version and summarise
df["proline"] = filled_by_variety
df["strong"] = df["alcohol"] > 13
summary = df.groupby("variety").agg(
    wines=("alcohol", "count"),
    mean_alcohol=("alcohol", "mean"),
    mean_proline=("proline", "mean"),
    share_strong=("strong", "mean"),
)
print("\nSummary per variety:")
print(summary)
```

Output:

```text
Missing proline values: 20
Average error, whole-column median: 222.6
Average error, per-variety median:  93.9

Summary per variety:
           wines  mean_alcohol  mean_proline  share_strong
variety                                                   
variety_A     59         13.74       1124.91          0.97
variety_B     71         12.28        517.18          0.11
variety_C     48         13.15        636.46          0.56
```

The whole-column median is a poor stand-in here because proline differs so much between varieties (the lesson's `groupby` table showed means of roughly 1,116, 520 and 630). Filling with the median of the wine's own variety uses what we already know about the row, and the average error drops from 222.6 to 93.9.

Two cautions. We could only measure the error because we made the gaps ourselves; with real missing data you never see the true values. And this trick used the variety, which is the label a classifier would be trying to predict. For a table you are only describing, that is fine. For training a model it would leak the answer into a feature, so there you would fill using other features, not the label. Lesson 33 returns to this.

`share_strong` works because the mean of a True/False column counts True as 1 and False as 0: 97% of variety A wines are above 13% alcohol, against 11% of variety B.

</details>
