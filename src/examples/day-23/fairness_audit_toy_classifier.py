"""
Day 23 Example: Auditing a toy classifier for unequal outcomes between groups

We build a made-up "loan approval" dataset in which the historical decisions
were biased against group B, train a classifier on it, and then measure how
differently the model treats the two groups.

Key point: the model is never shown the group column. It still learns the
bias, because another feature (the neighbourhood score) acts as a PROXY
for group membership.

All data is synthetic and generated with a fixed seed.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
n = 4000

# --- 1. Make synthetic applicants -------------------------------------------
group = rng.choice(["A", "B"], size=n)                # the sensitive attribute
income = rng.normal(50, 12, size=n)                   # same distribution in both groups
# The proxy: a "neighbourhood score" that is mostly high for A and low for B.
neighbourhood = np.where(group == "A", rng.normal(0.7, 0.15, n), rng.normal(0.3, 0.15, n))

# Who would truly repay? Depends on income only, so it is equally likely in both groups.
repays = (income + rng.normal(0, 8, n)) > 50

# Historical decisions (our training labels): mostly approved people who would
# repay, BUT past loan officers rejected half of the deserving group-B applicants.
approved_in_past = repays.copy()
unfairly_rejected = (group == "B") & repays & (rng.random(n) < 0.5)
approved_in_past[unfairly_rejected] = False

# --- 2. Train a model WITHOUT the group column ------------------------------
X = np.column_stack([income, neighbourhood])
X_train, X_test, y_train, y_test, g_train, g_test, r_train, r_test = train_test_split(
    X, approved_in_past, group, repays, test_size=0.5, random_state=0)

model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
prediction = model.predict(X_test)
print(f"Accuracy against the historical labels: {(prediction == y_test).mean():.2f}")
print("(One overall number. Accuracy alone does not reveal the problem.)\n")

# --- 3. Audit: compare outcomes per group -----------------------------------
print("group  applicants  approval rate  approval rate among true repayers")
rates = {}
for g in ["A", "B"]:
    in_group = g_test == g
    approval_rate = prediction[in_group].mean()
    # "True positive rate": of the people who would really repay, how many are approved?
    deserving = in_group & r_test
    tpr = prediction[deserving].mean()
    rates[g] = (approval_rate, tpr)
    print(f"{g:<6} {in_group.sum():>10} {approval_rate:>14.2f} {tpr:>34.2f}")

# --- 4. Two common fairness numbers -----------------------------------------
parity_gap = rates["A"][0] - rates["B"][0]
impact_ratio = rates["B"][0] / rates["A"][0]
opportunity_gap = rates["A"][1] - rates["B"][1]

print(f"\nDemographic parity gap (difference in approval rates): {parity_gap:.2f}")
print(f"Disparate impact ratio (B rate / A rate):              {impact_ratio:.2f}")
print("  A common rule of thumb flags ratios below 0.80 for review.")
print(f"Equal opportunity gap (difference among true repayers): {opportunity_gap:.2f}")

print("\nWhat happened: both groups are equally able to repay, and the model never")
print("saw the group column. It learned the old bias from the labels and applied")
print("it through the neighbourhood score, which stands in for the group.")
