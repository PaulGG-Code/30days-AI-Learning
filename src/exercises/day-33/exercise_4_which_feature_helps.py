"""
Lesson 33, Exercise 4: Which feature helps which model?

This extends the lesson's example. The lesson added two engineered features
at once and saw the score rise. Here you take them apart: score a logistic
regression and a boosted-tree model on four feature sets,

    no extra features / hours_from_7 only / load_per_porter only / both

and find out which model needed which feature.

The script runs as it is, but it only scores the first feature set, and the
two engineered columns are placeholders (all zeros). Fill in the TODOs.
"""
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
    # TODO 1: replace the two placeholders with the real features.
    #   hours_from_7:    how far start_hour is from 7, ignoring the sign (.abs())
    #   load_per_porter: load_kg divided by porters
    table["hours_from_7"] = 0.0                # placeholder
    table["load_per_porter"] = 0.0             # placeholder
    return table


X_train_fe = add_features(X_train)
models = {
    "logistic regression": LogisticRegression(solver="liblinear"),
    "gradient boosting": GradientBoostingClassifier(n_estimators=40, max_depth=2, random_state=42),
}

# TODO 2: add the three missing feature sets to this list:
#         ["hours_from_7"], ["load_per_porter"] and ["hours_from_7", "load_per_porter"].
feature_sets = [[]]

print("Cross-validated accuracy on the training data (mean of 5 folds, std in brackets)\n")
print(f"{'extra features':<32}" + "".join(f"{name:>24}" for name in models))
for extra in feature_sets:
    row = f"{', '.join(extra) or 'none':<32}"
    for name, model in models.items():
        scores = cross_val_score(make_pipeline(model, numeric + extra), X_train_fe, y_train, cv=5)
        row += f"{scores.mean():>16.3f} ({scores.std():.3f})"
    print(row)

# TODO 3 (no code): read the table. Which feature helped the logistic regression?
#         Which helped the boosted trees? Why is it not the same one?
