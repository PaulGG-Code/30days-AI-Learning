"""
Day 23, Exercise 4: Does removing the proxy feature fix the model?

This uses the same synthetic loan data as the example
fairness_audit_toy_classifier.py. Both groups are equally able to repay, but
the historical approvals (the training labels) were biased against group B,
and the "neighbourhood" feature is a proxy for the group.

The script trains model 1 on [income, neighbourhood] and audits it.

Your job:
  1. Finish `audit` so it returns the approval rate for group A and group B.
  2. Train model 2 on income ONLY (no proxy) and audit it too.
Then compare the two disparate impact ratios.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# --- Synthetic data (same recipe as the example) ---
rng = np.random.default_rng(42)
n = 4000
group = rng.choice(["A", "B"], size=n)
income = rng.normal(50, 12, size=n)
neighbourhood = np.where(group == "A", rng.normal(0.7, 0.15, n), rng.normal(0.3, 0.15, n))
repays = (income + rng.normal(0, 8, n)) > 50
approved_in_past = repays.copy()
approved_in_past[(group == "B") & repays & (rng.random(n) < 0.5)] = False

X = np.column_stack([income, neighbourhood])
X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(
    X, approved_in_past, group, test_size=0.5, random_state=0)


def audit(prediction, groups):
    """Return (approval rate for group A, approval rate for group B)."""
    # TODO 1: prediction is an array of True/False, groups an array of "A"/"B".
    # Return the mean of prediction for group A and for group B.
    # Hint: prediction[groups == "A"].mean()
    return 0.0, 0.0


def report(name, prediction):
    rate_a, rate_b = audit(prediction, g_test)
    ratio = rate_b / rate_a if rate_a > 0 else float("nan")
    print(f"{name:<32} A: {rate_a:.2f}   B: {rate_b:.2f}   ratio B/A: {ratio:.2f}")


# Model 1: income + neighbourhood (the proxy)
model_1 = LogisticRegression(max_iter=1000).fit(X_train, y_train)
report("Model 1 (income + neighbourhood)", model_1.predict(X_test))

# TODO 2: train model_2 on the income column only and report it.
# Hint: X_train[:, [0]] keeps only the first column (income) as a 2-D array.
