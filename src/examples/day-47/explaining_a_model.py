"""
Lesson 47 Example 1: Four ways to ask a model "why?"

We train two models on the diabetes dataset that ships with scikit-learn
(442 patients, 10 measurements taken at a first visit; the target is a score
for how far the disease had progressed one year later) and explain them:

  1. coefficients of a linear model      (global: one number per feature)
  2. impurity vs permutation importance  (global, for a random forest)
  3. partial dependence, by hand         (global: the shape of one feature's effect)
  4. a local explanation                 (why did THIS patient get THIS prediction?)

Teaching example only: nothing here is medical advice.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --- Data ---------------------------------------------------------------------
# scaled=False gives the measurements in their original units (years, kg/m^2 ...).
# s1..s6 are six blood tests: s1 total cholesterol, s2 LDL, s3 HDL,
# s4 cholesterol/HDL ratio, s5 a blood-fat level on a log scale, s6 blood sugar.
data = load_diabetes(scaled=False)
names = list(data.feature_names) + ["noise"]

# We add one column of pure random numbers. It has nothing to do with diabetes,
# so an honest explanation method should say it does not matter.
rng = np.random.default_rng(0)
X = np.column_stack([data.data, rng.normal(size=len(data.data))])
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
print(f"{len(X_train)} training patients, {len(X_test)} test patients, {X.shape[1]} features")
print(f"Average progression score in training: {y_train.mean():.0f}")

# --- 1. Coefficients of a linear model ------------------------------------------
# A linear model predicts: intercept + coef_1 * feature_1 + coef_2 * feature_2 + ...
# Each coefficient says how much the prediction moves when that feature goes up
# by ONE UNIT. But one unit of what? A year of age, one bmi point and one unit
# of s5 are not comparable, so raw coefficients cannot be ranked.
raw_model = LinearRegression().fit(X_train, y_train)

# After standardising, one unit means "one standard deviation" for every feature,
# so the coefficients can be compared with each other.
scaler = StandardScaler().fit(X_train)
std_model = LinearRegression().fit(scaler.transform(X_train), y_train)

print("\n1. Linear model coefficients (test R^2 = "
      f"{raw_model.score(X_test, y_test):.2f})")
print("   feature   typical spread   raw coefficient   standardised coefficient")
for i, name in enumerate(names):
    print(f"   {name:<8} {X_train[:, i].std():>12.2f} {raw_model.coef_[i]:>17.2f} "
          f"{std_model.coef_[i]:>20.1f}")
print("   Raw: sex and s5 look huge and bmi small. Standardised: bmi is among the")
print("   largest, because bmi varies by several points between patients.")

# --- 2. Two kinds of feature importance for a random forest --------------------
forest = RandomForestRegressor(n_estimators=100, random_state=0).fit(X_train, y_train)
print(f"\n2. Random forest: train R^2 = {forest.score(X_train, y_train):.2f}, "
      f"test R^2 = {forest.score(X_test, y_test):.2f}")

# Impurity-based importance: how much each feature reduced the error inside the
# trees while they were being built. It is computed from the TRAINING data only.
impurity = forest.feature_importances_

# Permutation importance: shuffle one column of the TEST data, so that feature
# no longer carries information, and measure how much the score drops.
perm = permutation_importance(forest, X_test, y_test, n_repeats=10, random_state=0)

print("   feature   impurity-based   permutation (drop in test R^2, +/- spread)")
for i in np.argsort(-impurity):
    print(f"   {names[i]:<8} {impurity[i]:>12.3f} {perm.importances_mean[i]:>14.3f} "
          f"+/- {perm.importances_std[i]:.3f}")
print("   The noise column gets real impurity importance, because deep trees split")
print("   on it to memorise training patients. Shuffling it on the test set changes")
print("   nothing, so its permutation importance is about zero.")

# --- 3. Partial dependence by hand ----------------------------------------------
# Question: across all patients, how does the forest's prediction change with bmi?
# Recipe: set bmi to the same value for EVERY test patient, predict, average.
# Repeat for a range of values.
bmi = names.index("bmi")
grid = np.linspace(np.percentile(X_train[:, bmi], 5), np.percentile(X_train[:, bmi], 95), 12)
partial_dependence = []
for value in grid:
    X_changed = X_test.copy()
    X_changed[:, bmi] = value            # everyone gets this bmi, all else unchanged
    partial_dependence.append(forest.predict(X_changed).mean())

print("\n3. Partial dependence of the prediction on bmi:")
for value, average in list(zip(grid, partial_dependence))[::3]:
    print(f"   bmi = {value:4.1f}  ->  average predicted score {average:5.1f}")

# --- 4. A local explanation for one patient -------------------------------------
# Replace one feature at a time with a typical value (the training median) and
# see how far the prediction moves. A big move means that feature mattered for
# THIS patient.
patient = X_test[np.argmax(forest.predict(X_test))].copy()   # the highest prediction
typical = np.median(X_train, axis=0)
prediction = forest.predict([patient])[0]

effects = []
for i in range(len(names)):
    changed = patient.copy()
    changed[i] = typical[i]
    effects.append(prediction - forest.predict([changed])[0])

print(f"\n4. One patient: predicted score {prediction:.0f} "
      f"(the average patient scores {y_train.mean():.0f}). Why so high?")
for i in np.argsort(-np.abs(effects))[:4]:
    print(f"   {names[i]:<6} = {patient[i]:6.1f} (typical {typical[i]:6.1f})  "
          f"adds {effects[i]:+6.1f} to the prediction")

# --- Figure ---------------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
order = np.argsort(perm.importances_mean)
positions = np.arange(len(names))
left.barh(positions - 0.2, impurity[order], height=0.4, label="impurity-based")
left.barh(positions + 0.2, perm.importances_mean[order], height=0.4, label="permutation (test)")
left.set_yticks(positions)
left.set_yticklabels([names[i] for i in order])
left.set_title("Two importance measures, one forest")
left.legend()
right.plot(grid, partial_dependence, marker="o")
right.set_xlabel("bmi")
right.set_ylabel("average predicted progression score")
right.set_title("Partial dependence on bmi")
plt.tight_layout()
plt.show()
