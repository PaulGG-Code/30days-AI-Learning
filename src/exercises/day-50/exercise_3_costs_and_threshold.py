"""
Lesson 50, Exercise 3: The checklist on a new problem: costs and threshold

A factory wants to predict which machines will fail in the coming week, so
that they can be inspected first. The data is synthetic (generated below):
3,000 machine-weeks with four sensor readings each. About 7% end in a failure.

The factory's costs (invented for the exercise):
    a missed failure   = 20   (an unplanned breakdown)
    a false alarm      =  1   (an inspection that finds nothing)

Your job: steps 4 to 7 of the lesson's checklist. The script runs as it is,
but the model is scored only at the default threshold of 0.5.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COST_MISSED_FAILURE, COST_FALSE_ALARM = 20, 1

# --- Synthetic data -------------------------------------------------------------------
rng = np.random.default_rng(0)
n = 3000
temperature = rng.normal(70, 8, n)        # degrees C
vibration = rng.gamma(4, 0.5, n)          # mm/s
age = rng.uniform(0, 15, n)               # years in service
load = rng.normal(60, 15, n)              # percent of rated load
risk = (0.09 * (temperature - 70) + 1.1 * (vibration - 2) + 0.12 * (age - 7.5)
        + 0.02 * (load - 60) - 3.4)
y = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)       # 1 = failed that week
X = np.column_stack([temperature, vibration, age, load])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)
print(f"{len(X_train)} machine-weeks for training, {len(X_test)} locked away for testing")
print(f"failures in training: {y_train.sum()} ({y_train.mean():.1%})")

def total_cost(flagged, truth):
    missed = int(((flagged == 0) & (truth == 1)).sum())
    false_alarms = int(((flagged == 1) & (truth == 0)).sum())
    return COST_MISSED_FAILURE * missed + COST_FALSE_ALARM * false_alarms

def describe(flagged, truth):
    caught = int(((flagged == 1) & (truth == 1)).sum())
    return (f"caught {caught} of {int(truth.sum())} failures, "
            f"{int(flagged.sum()) - caught} false alarms, cost {total_cost(flagged, truth)}")

# --- Step 4: the trivial baseline ---------------------------------------------------------
# TODO 1: the baseline "no machine ever fails" flags nothing. Build its flags
#         for the training data (an array of zeros, one per row of y_train),
#         then print its accuracy and describe(...) it.
print("\nBaseline 'never fails': (not computed yet)")

# --- Step 5: a first model, with out-of-fold probabilities ------------------------------------
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
probability = cross_val_predict(model, X_train, y_train, cv=5, method="predict_proba")[:, 1]
print(f"\nModel at threshold 0.5 (cross-validated): {describe(probability >= 0.5, y_train)}")

# --- Step 6: choose the threshold from the costs -------------------------------------------------
thresholds = np.round(np.arange(0.02, 0.61, 0.02), 2)
# TODO 2: compute total_cost(probability >= t, y_train) for every t in thresholds
#         and set best_threshold to the t with the lowest cost.
best_threshold = 0.5                             # placeholder
print(f"Chosen threshold: {best_threshold}")

# --- Step 7: open the test set once -----------------------------------------------------------------
model.fit(X_train, y_train)
test_probability = model.predict_proba(X_test)[:, 1]
# TODO 3: print describe(...) for the test set at best_threshold and at 0.5,
#         and the cost of the 'never fails' baseline on the test set.
print(f"Test set at threshold 0.5: {describe(test_probability >= 0.5, y_test)}")
