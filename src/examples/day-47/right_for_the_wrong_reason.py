"""
Lesson 47 Example 2: A model that is right for the wrong reason

Same diabetes data as example 1, turned into a yes/no question:
"Will this patient's disease progress more than is typical within a year?"

We then make a classic mistake on purpose. The table we train on contains a
column that was filled in AFTER the outcome was known: the number of follow-up
appointments during that year. Patients who got worse were called back more
often, so the column gives the answer away. This is called a LEAK.

The story in four steps:
  1. the leaky model scores very well on the test set
  2. permutation importance shows what it is really leaning on
  3. in real use the column is empty (the year has not happened yet): collapse
  4. an honest model without the column scores lower on paper, higher in real use

The follow-up column is invented for this lesson. Nothing here is medical advice.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

# --- The honest part of the data ----------------------------------------------
data = load_diabetes(scaled=False)
y = (data.target > np.median(data.target)).astype(int)   # 1 = progressed more than typical
names = list(data.feature_names) + ["follow_ups"]

# --- The leak --------------------------------------------------------------------
# Follow-up appointments in the year AFTER the first visit. Patients whose
# disease progressed (y = 1) were seen about five times, the others about once.
rng = np.random.default_rng(0)
follow_ups = np.where(y == 1, rng.poisson(5.0, len(y)), rng.poisson(1.0, len(y)))
X = np.column_stack([data.data, follow_ups])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

# --- 1. The leaky model looks excellent ------------------------------------------
leaky = RandomForestClassifier(n_estimators=100, random_state=0).fit(X_train, y_train)
leaky_test_accuracy = leaky.score(X_test, y_test)
print("1. Model trained on all 11 columns")
print(f"   Test accuracy: {leaky_test_accuracy:.2f}   (looks like a great model)")

# --- 2. Ask the model what it relies on ------------------------------------------
# Shuffle one test column at a time and see how much accuracy is lost.
perm = permutation_importance(leaky, X_test, y_test, n_repeats=5, random_state=0)
print("\n2. Permutation importance (drop in test accuracy when a column is shuffled):")
for i in np.argsort(-perm.importances_mean)[:4]:
    print(f"   {names[i]:<11} {perm.importances_mean[i]:+.3f}")
print("   One column carries almost everything. Is it a cause of the outcome, or a")
print("   consequence of it? Follow-ups happen AFTER the thing we want to predict.")

# --- 3. Real use: the shortcut is gone -------------------------------------------
# On the day of the first visit nobody has had a follow-up yet, so for a new
# patient the column is 0. Same patients, same true outcomes, shortcut removed:
X_first_visit = X_test.copy()
X_first_visit[:, -1] = 0
leaky_real_accuracy = leaky.score(X_first_visit, y_test)
predicted_yes = leaky.predict(X_first_visit).mean()
print("\n3. The same test patients as the model would see them in real use")
print(f"   Accuracy: {leaky_real_accuracy:.2f}   (was {leaky_test_accuracy:.2f})")
print(f"   It now says 'will progress' for only {predicted_yes:.0%} of patients; "
      f"the true share is {y_test.mean():.0%}.")
print("   Zero follow-ups used to mean 'did not get worse', so it reassures almost everyone.")

# --- 4. The honest model -----------------------------------------------------------
# Drop the leaked column and train again on what is known at the first visit.
honest = RandomForestClassifier(n_estimators=100, random_state=0)
honest.fit(X_train[:, :-1], y_train)
honest_accuracy = honest.score(X_test[:, :-1], y_test)
honest_perm = permutation_importance(
    honest, X_test[:, :-1], y_test, n_repeats=5, random_state=0
)
print("\n4. Model trained without the leaked column")
print(f"   Test accuracy: {honest_accuracy:.2f}   (lower on paper, but it is real)")
print("   It leans on:", ", ".join(
    f"{names[i]} ({honest_perm.importances_mean[i]:+.3f})"
    for i in np.argsort(-honest_perm.importances_mean)[:3]))

print("\nSummary")
print(f"   leaky model, test set with the leak:   {leaky_test_accuracy:.2f}")
print(f"   leaky model, real use without it:      {leaky_real_accuracy:.2f}")
print(f"   honest model, test set and real use:   {honest_accuracy:.2f}")
print("   Always guessing the more common answer would score "
      f"{max(y_test.mean(), 1 - y_test.mean()):.2f}.")

# --- Figure: what each model leans on ------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
positions = np.arange(len(names))
left.barh(positions, perm.importances_mean, color="tab:red")
left.set_yticks(positions)
left.set_yticklabels(names)
left.set_title(f"Leaky model (test accuracy {leaky_test_accuracy:.2f})")
left.set_xlabel("drop in accuracy when shuffled")
right.barh(positions[:-1], honest_perm.importances_mean, color="tab:blue")
right.set_yticks(positions[:-1])
right.set_yticklabels(names[:-1])
right.set_title(f"Honest model (test accuracy {honest_accuracy:.2f})")
right.set_xlabel("drop in accuracy when shuffled")
plt.tight_layout()
plt.show()
