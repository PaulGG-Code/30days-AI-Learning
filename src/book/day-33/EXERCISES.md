These exercises practise the habits from the lesson: spotting leakage, telling a real gain from noise, and measuring what a feature is worth.

## Exercise 1: Find the leaks

A colleague describes how they built a model to predict whether a hospital patient will be readmitted within 30 days:

1. Loaded 5,000 patient records, filled the missing blood-pressure values with the average over all 5,000 patients, and standardised every column.
2. Kept the 15 columns most strongly related to the readmission label, measured over all 5,000 patients.
3. Split into 4,000 training and 1,000 test patients.
4. Tried 40 hyperparameter settings, measured each on the test set, and kept the best.
5. Reported the best setting's test accuracy, 0.91.

One of the columns is `discharge_summary_code`, which is filled in several weeks after the patient leaves. List every problem you can find, say which are likely to matter most, and describe the workflow you would use instead.

<details>
<summary>Show answer</summary>

There are four separate problems.

**Step 1: preparation fitted on all rows.** The average and the scaling statistics were computed from all 5,000 patients, including the 1,000 who later became the test set. This is leakage, though usually a mild one for averages and scaling.

**Step 2: feature selection using the test patients' labels.** This is the serious preprocessing leak. The 15 columns were chosen by looking at the readmission label of every patient, test patients included. Some columns will look related to the label by chance, and they were chosen precisely because that chance pattern also holds in the test rows. Exercise 3 shows this step alone producing 0.94 accuracy on pure noise.

**Step 4: tuning on the test set.** Forty settings were compared on the test set and the winner kept. The reported 0.91 is the best of 40 noisy numbers, so it is biased upwards, and there is no untouched data left to say by how much.

**The `discharge_summary_code` column would not exist at prediction time.** The model is meant to be used when the patient leaves, but this column is filled in weeks later, quite possibly after a readmission has already happened. A model that leans on it will look excellent in testing and be unusable in practice. This kind of leak can be the largest of all, and no pipeline catches it. Only knowing where each column comes from does.

The honest workflow: remove columns not available at prediction time. Split off the test set first. Put imputation, scaling and column selection inside a pipeline. Choose the hyperparameters with cross-validation on the 4,000 training patients (`GridSearchCV` around the whole pipeline). Then measure the final pipeline on the 1,000 test patients once and report that number, whatever it is. Expect it to be well below 0.91.

</details>

## Exercise 2: Is model B better?

You compare two pipelines with 5-fold cross-validation on the same training data.

*   **Model A**, a logistic regression: fold scores 0.83, 0.86, 0.81, 0.85, 0.85. Mean 0.840. Trains in one second, and its weights can be explained to the people who will use it.
*   **Model B**, a tuned boosted-tree model: fold scores 0.87, 0.82, 0.85, 0.83, 0.86. Mean 0.846. Trains in five minutes and is hard to explain.

A teammate says: "B is better, 0.846 beats 0.840, ship it." Do you agree? What would you want to know or do before deciding?

<details>
<summary>Show answer</summary>

The numbers do not support "B is better". The gap between the means is 0.006. Each model's own scores wander across folds by far more than that: A ranges from 0.81 to 0.86 and B from 0.82 to 0.87, a standard deviation of roughly 0.02 each. Look fold by fold as well: B wins on folds 1 and 3, A wins on folds 2 and 4, and on fold 5 they are a point apart. Nothing here says B would win on new data. By the lesson's rough rule, a gap smaller than the fold-to-fold spread is a tie.

In a tie, prefer the simpler model. A trains 300 times faster and can be explained, which matters to the people relying on it and makes mistakes easier to find. So on this evidence, ship A.

What could change the decision:

*   **A more precise comparison.** Repeat the cross-validation several times with different shuffles, or get more data. If B still leads by 0.006 over, say, 50 folds, with a much smaller spread, the gap may be real, though still small.
*   **What 0.006 is worth.** If each extra correct prediction is worth a great deal and is made millions of times, a real 0.6-point gain can justify the complexity. For most projects it does not.
*   **Where they differ.** The two models may make different mistakes. Error analysis could show that B is clearly better on one important group of cases, which a single average hides.

Notice also that B was tuned and A was not. A fair comparison gives both the same care.

</details>

## Exercise 3: Find and fix the leak

Open the "Run it" tab and pick `exercise_3_fix_the_leak.py` from the file list. The data in it is pure noise: 100 rows, 5,000 random columns, and labels assigned at random, so nothing can be learned and an honest accuracy must be near 0.50. Yet the script reports 0.94. It selects the 20 "best" columns using all the rows and only then cross-validates. Fix it by building a `Pipeline` that contains the selection step and the model, and cross-validating that pipeline on the full data. You are done when the honest workflow prints an accuracy close to 0.50. Then explain in a sentence how noise produced 0.94.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))               # 5,000 columns of random numbers
y = rng.permutation(np.repeat([0, 1], 50))     # 50 zeros and 50 ones in random order
print(f"Data: {X.shape[0]} rows, {X.shape[1]} columns of noise, labels assigned at random.")

# --- The leaky workflow --------------------------------------------------------
# SelectKBest keeps the k columns that best separate the two classes.
# Here it is fitted on ALL 100 rows, labels included, BEFORE cross-validation.
selector = SelectKBest(f_classif, k=20)
X_selected = selector.fit_transform(X, y)      # <-- the leak: every row's label was used
leaky_scores = cross_val_score(LogisticRegression(solver="liblinear"), X_selected, y, cv=5)
print(f"\nLeaky workflow:  accuracy {leaky_scores.mean():.2f}"
      f"   (folds: {', '.join(f'{s:.2f}' for s in leaky_scores)})")

# --- The honest workflow -------------------------------------------------------
honest = Pipeline([
    ("select", SelectKBest(f_classif, k=20)),
    ("model", LogisticRegression(solver="liblinear")),
])
honest_scores = cross_val_score(honest, X, y, cv=5)

if honest_scores is None:
    print("Honest workflow: (not built yet)")
else:
    print(f"Honest workflow: accuracy {honest_scores.mean():.2f}"
          f"   (folds: {', '.join(f'{s:.2f}' for s in honest_scores)})")
```

Output:

```text
Data: 100 rows, 5000 columns of noise, labels assigned at random.

Leaky workflow:  accuracy 0.94   (folds: 1.00, 0.95, 0.85, 0.95, 0.95)
Honest workflow: accuracy 0.51   (folds: 0.50, 0.60, 0.35, 0.55, 0.55)
```

With 5,000 random columns and only 100 rows, some columns will line up with the labels by pure chance. The leaky workflow searched all 100 rows for the 20 columns that did so most strongly. Cross-validation then trained on 80 rows and tested on 20, but those 20 rows had already helped choose the columns, so the chance pattern held for them too and the score came out at 0.94.

Inside the pipeline, each fold chooses its 20 columns using its 80 training rows only. The columns still fit those 80 rows by chance, but the chance pattern does not carry over to the 20 held-out rows, and the score falls to about 0.5, which is the truth. The individual folds range from 0.35 to 0.60: with 20 test rows per fold, that much wobble is normal.

The code change is three lines. The lesson to keep: anything that learns from more than one row, and above all anything that looks at the labels, goes inside the pipeline.

</details>

## Exercise 4: Which feature helps which model?

Open the "Run it" tab and pick `exercise_4_which_feature_helps.py`. This extends the lesson's example. The lesson added `hours_from_7` and `load_per_porter` together. Here you take them apart. Complete `add_features`, then add the three missing feature sets so that the script scores a logistic regression and a boosted-tree model on four versions of the data: no extra features, each feature alone, and both. You are done when the table has four rows. Before you run it, predict which feature each model needs. Then use the table to answer: which feature helped which model, and why is it not the same one?

<details>
<summary>Show answer</summary>

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_supply_runs(n=1200, seed=7):
    """Invent n supply runs. Lateness follows hidden rules plus plenty of chance."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "distance_km": rng.uniform(5, 60, n).round(1),
        "load_kg": rng.uniform(40, 400, n).round(0),
        "porters": rng.integers(2, 13, n),
        "leader_years": rng.integers(0, 21, n).astype(float),
        "start_hour": rng.integers(3, 12, n),
        "terrain": rng.choice(["valley", "forest", "ridge", "glacier"], n, p=[0.35, 0.3, 0.2, 0.15]),
        "season": rng.choice(["dry", "wet", "snow"], n, p=[0.5, 0.3, 0.2]),
    })
    high = df["terrain"].isin(["ridge", "glacier"])
    rough = df["season"].isin(["wet", "snow"])
    overloaded = df["load_kg"] / df["porters"] > 30
    score = 1.5 * (np.where(overloaded, np.where(high, 2.5, 0.8), -0.8)
                   + 0.04 * (df["distance_km"] - 30) + np.where(high, 0.5, -0.3)
                   + np.where(high & (df["season"] == "snow"), 2.0, 0.0)
                   + np.where(rough & (df["leader_years"] < 4), 2.0, 0.0)
                   + 0.9 * ((df["start_hour"] - 7).abs() - 2) - 0.9)
    df["late"] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)
    df.loc[rng.choice(n, size=n // 12, replace=False), "leader_years"] = np.nan   # some gaps
    return df


# --- Data and split: exactly as in the lesson's example ------------------------
df = make_supply_runs()
X_train, X_test, y_train, y_test = train_test_split(
    df.drop(columns="late"), df["late"], test_size=0.25, random_state=42, stratify=df["late"]
)
numeric = ["distance_km", "load_kg", "porters", "leader_years", "start_hour"]
categorical = ["terrain", "season"]


def make_pipeline(model, numeric_columns):
    prepare = ColumnTransformer([
        ("numbers", Pipeline([("fill_gaps", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numeric_columns),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prepare", prepare), ("model", model)])


def add_features(table):
    table = table.copy()
    table["hours_from_7"] = (table["start_hour"] - 7).abs()
    table["load_per_porter"] = table["load_kg"] / table["porters"]
    return table


X_train_fe = add_features(X_train)
models = {
    "logistic regression": LogisticRegression(solver="liblinear"),
    "gradient boosting": GradientBoostingClassifier(n_estimators=40, max_depth=2, random_state=42),
}

feature_sets = [[], ["hours_from_7"], ["load_per_porter"], ["hours_from_7", "load_per_porter"]]

print("Cross-validated accuracy on the training data (mean of 5 folds, std in brackets)\n")
print(f"{'extra features':<32}" + "".join(f"{name:>24}" for name in models))
for extra in feature_sets:
    row = f"{', '.join(extra) or 'none':<32}"
    for name, model in models.items():
        scores = cross_val_score(make_pipeline(model, numeric + extra), X_train_fe, y_train, cv=5)
        row += f"{scores.mean():>16.3f} ({scores.std():.3f})"
    print(row)
```

Output:

```text
Cross-validated accuracy on the training data (mean of 5 folds, std in brackets)

extra features                       logistic regression       gradient boosting
none                                       0.699 (0.023)           0.770 (0.027)
hours_from_7                               0.783 (0.025)           0.778 (0.027)
load_per_porter                            0.703 (0.029)           0.811 (0.036)
hours_from_7, load_per_porter              0.786 (0.031)           0.816 (0.026)
```

**Logistic regression** gains from `hours_from_7` (0.699 to 0.783) and gains nothing from `load_per_porter` (0.703, which is inside the noise). The late rate is high for early starts, low around seven and high again for late starts. A model that gives `start_hour` a single weight cannot express "the middle is best", so it needed us to build that shape into a column.

**Gradient boosting** is the reverse. It starts higher (0.770) because trees can find the dip around seven without help, using two thresholds on `start_hour`, so `hours_from_7` tells it nothing new (0.778). But a tree can only compare one column with a threshold. It has no way to divide `load_kg` by `porters`, and approximating a ratio with separate thresholds on the two columns takes many splits and a lot of data. Give it the ratio as a column and it jumps to 0.811.

The general point: a useful engineered feature is one that expresses something the model cannot work out alone, and that depends on the model. It is also why the lesson measured features with cross-validation and did not assume they would help. Compare each gain with the standard deviation in brackets (about 0.03): the two large jumps are real, and the small differences are not.

</details>
