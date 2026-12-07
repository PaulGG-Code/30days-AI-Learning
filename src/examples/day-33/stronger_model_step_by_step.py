"""
Lesson 33 Example: Building a stronger model, one honest step at a time

Problem: an expedition company wants to predict which supply runs will arrive
LATE. Each row is one run. We start from a plain baseline and improve it,
printing the cross-validated score after every step so you can see what each
step bought:

  0. look at the data, split off a test set, and lock it away
  1. two baselines
  2. proper preprocessing inside a Pipeline (impute, scale, one-hot encode)
  3. feature engineering (two derived columns)
  4. compare model families with cross-validation
  5. tune hyperparameters with GridSearchCV
  6. ONE final evaluation on the test set
  7. error analysis

The data is generated inside this file (the browser has no internet), from
rules the models are not told. Real data is messier, but the method is the same.

Runs in the browser: numpy, pandas, scikit-learn and matplotlib only.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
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


# --- 0. Look, split, lock the test set away -----------------------------------
df = make_supply_runs()
print("0. The data")
print(df.head(4).to_string())
print(f"   {len(df)} runs, {df['late'].mean():.0%} late,"
      f" {int(df['leader_years'].isna().sum())} missing leader_years")

X = df.drop(columns="late")
y = df["late"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"   {len(X_train)} runs to work with, {len(X_test)} locked away until step 6")

numeric = ["distance_km", "load_kg", "porters", "leader_years", "start_hour"]
categorical = ["terrain", "season"]
results = {}                                    # step name -> the five fold scores


def report(name, model, features):
    """5-fold cross-validation on the TRAINING data only. Print mean and spread."""
    scores = cross_val_score(model, features, y_train, cv=5)
    results[name] = scores
    print(f"   {name:<34} {scores.mean():.3f}  (folds from {scores.min():.3f} to {scores.max():.3f})")


# --- 1. Baselines -------------------------------------------------------------
print("\n1. Baselines (accuracy, 5-fold cross-validation)")
report("always guess the commonest answer", DummyClassifier(strategy="most_frequent"), X_train)
plain = Pipeline([
    ("fill_gaps", SimpleImputer(strategy="median")),
    ("model", LogisticRegression(solver="liblinear")),
])
report("plain: numeric columns only", plain, X_train[numeric])


# --- 2. Preprocessing inside a Pipeline ---------------------------------------
# ColumnTransformer sends each group of columns through its own preparation.
# Because it sits INSIDE the pipeline, the medians, means, standard deviations
# and category lists are learned from the training folds only, every time.
def make_pipeline(model, numeric_columns):
    prepare = ColumnTransformer([
        ("numbers", Pipeline([("fill_gaps", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numeric_columns),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prepare", prepare), ("model", model)])


print("\n2. Add scaling and one-hot encoded terrain and season")
report("+ preprocessing pipeline", make_pipeline(LogisticRegression(solver="liblinear"), numeric), X_train)

# --- 3. Feature engineering ---------------------------------------------------
# Look for patterns in the TRAINING data only. Late rate by start hour:
late_by_hour = X_train.assign(late=y_train).groupby("start_hour")["late"].mean()
print("\n3. Feature engineering. Share of late runs by start hour (training data):")
print("   " + "  ".join(f"{hour}h: {rate:.2f}" for hour, rate in late_by_hour.items()))
print("   Lowest around 7h, higher on both sides. A straight line cannot use that.")


def add_features(table):
    """Each new column is computed from the row's own values, so no leakage."""
    table = table.copy()
    table["hours_from_7"] = (table["start_hour"] - 7).abs()
    table["load_per_porter"] = table["load_kg"] / table["porters"]
    return table


X_train_fe, X_test_fe = add_features(X_train), add_features(X_test)
numeric_fe = numeric + ["hours_from_7", "load_per_porter"]
report("+ two engineered features", make_pipeline(LogisticRegression(solver="liblinear"), numeric_fe), X_train_fe)

# --- 4. Compare model families ------------------------------------------------
print("\n4. Same features, different models")
forest = RandomForestClassifier(n_estimators=30, random_state=42)
boosted = GradientBoostingClassifier(n_estimators=40, max_depth=2, random_state=42)
report("random forest", make_pipeline(forest, numeric_fe), X_train_fe)
report("gradient boosting", make_pipeline(boosted, numeric_fe), X_train_fe)

# --- 5. Hyperparameter search -------------------------------------------------
# Try every combination in the grid, each with 5-fold cross-validation.
# "model__max_depth" means: the max_depth setting of the pipeline step called "model".
print("\n5. Tune the boosted model: 4 combinations x 5 folds")
grid = {"model__max_depth": [2, 3], "model__learning_rate": [0.1, 0.3]}
search = GridSearchCV(make_pipeline(boosted, numeric_fe), grid, cv=5)
search.fit(X_train_fe, y_train)
for params, mean, std in zip(search.cv_results_["params"],
                             search.cv_results_["mean_test_score"],
                             search.cv_results_["std_test_score"]):
    print(f"   depth {params['model__max_depth']}, learning rate {params['model__learning_rate']}:"
          f"  {mean:.3f}  (std across folds {std:.3f})")
print(f"   Best: {search.best_params_}  ->  {search.best_score_:.3f}")

# --- 6. The one final evaluation ----------------------------------------------
# GridSearchCV has already retrained the best pipeline on all the training data.
final_model = search.best_estimator_
test_accuracy = final_model.score(X_test_fe, y_test)
print(f"\n6. Test accuracy of the final model, measured once: {test_accuracy:.3f}")

# --- 7. Error analysis --------------------------------------------------------
predicted = final_model.predict(X_test_fe)
p_late = final_model.predict_proba(X_test_fe)[:, 1]      # the model's probability of "late"
tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
print("\n7. Error analysis on the test set")
print(f"   on time, predicted on time: {tn:3d}    on time, predicted late: {fp:3d}")
print(f"   late, predicted on time:    {fn:3d}    late, predicted late:    {tp:3d}")

wrong = predicted != y_test.to_numpy()
close_call = (p_late > 0.3) & (p_late < 0.7)
print(f"   {int(wrong.sum())} mistakes. {int((wrong & close_call).sum())} were close calls"
      f" (probability between 0.3 and 0.7); {int((wrong & ~close_call).sum())} were confident and wrong.")
print(f"   Error rate on close calls: {wrong[close_call].mean():.2f}"
      f"   on confident predictions: {wrong[~close_call].mean():.2f}")
errors = X_test.assign(wrong=wrong).groupby("terrain")["wrong"].agg(["mean", "count"])
print("   Error rate by terrain:")
print("   " + "   ".join(f"{name}: {row['mean']:.2f} (of {int(row['count'])})" for name, row in errors.iterrows()))

# Figure 1: what each step bought, with the spread across folds.
names = list(results)
means = [results[name].mean() for name in names]
spread = [results[name].std() for name in names]
plt.figure(figsize=(7, 3.6))
plt.barh(names[::-1], means[::-1], xerr=spread[::-1], color="steelblue")
plt.xlim(0.4, 1.0)
plt.xlabel("cross-validated accuracy (bar: mean, line: spread across folds)")
plt.title("What each step bought")
plt.tight_layout()
plt.show()

# Figure 2: the confusion matrix of the final model on the test set.
ConfusionMatrixDisplay.from_predictions(y_test, predicted, display_labels=["on time", "late"], cmap="Blues")
plt.title("Final model on the test set")
plt.tight_layout()
plt.show()
