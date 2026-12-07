"""
Lesson 50 Example 1: From question to an evaluated model (capstone, part 1)

One dataset, one model, and the first seven steps of the lesson's checklist:

  Step 1. frame the question and put a cost on each kind of error
  Step 2. get to know the data
  Step 3. lock a test set away, then score a trivial baseline
  Step 4. a first model, scored with cross-validation
  Step 5. choose the decision threshold from the costs
  Step 6. open the test set once, then check subgroups
  Step 7. write a model card

Steps 8 and 9 (save, reload, monitor) are in capstone_ship_and_monitor.py.

Data: scikit-learn's breast cancer dataset (569 tumours, 30 measurements each).
THIS IS A TEACHING EXAMPLE, NOT MEDICAL ADVICE. The costs below are invented
to show the method; real ones come from the people who own the decision.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# --- Step 1. The question, and what each mistake costs ---------------------------------
# Question: given measurements of a tumour sample, should it be flagged for
# urgent follow-up? "Positive" = malignant.
#   false negative = a malignant tumour not flagged   (the expensive mistake)
#   false positive = a benign tumour flagged          (an unnecessary follow-up)
COST_FALSE_NEGATIVE = 10
COST_FALSE_POSITIVE = 1

def total_cost(flagged, truth):
    false_negatives = int(((flagged == 0) & (truth == 1)).sum())
    false_positives = int(((flagged == 1) & (truth == 0)).sum())
    return COST_FALSE_NEGATIVE * false_negatives + COST_FALSE_POSITIVE * false_positives

def describe(flagged, truth):
    caught = int(((flagged == 1) & (truth == 1)).sum())
    alarms = int(flagged.sum()) - caught
    precision = f"{caught / flagged.sum():.2f}" if flagged.sum() > 0 else "n/a"
    return (f"caught {caught} of {int(truth.sum())} malignant (recall {caught / truth.sum():.2f}), "
            f"{alarms} false alarm{'' if alarms == 1 else 's'} (precision {precision}), "
            f"cost {total_cost(flagged, truth)}")

# --- Step 2. Get to know the data --------------------------------------------------------
data = load_breast_cancer()
X = data.data
# Check what the labels mean before anything else. In this dataset 0 = malignant
# and 1 = benign, the opposite of what our question needs, so we flip them.
y = (data.target == 0).astype(int)               # 1 = malignant, 0 = benign
print(f"Step 2. {X.shape[0]} tumours, {X.shape[1]} features, {int(np.isnan(X).sum())} missing values")
print(f"   malignant: {y.sum()} ({y.mean():.0%})   benign: {(1 - y).sum()} ({1 - y.mean():.0%})")
print(f"   feature scales differ widely: 'mean area' averages {X[:, 3].mean():.0f}, "
      f"'mean smoothness' {X[:, 4].mean():.3f}, so we will scale")

# --- Step 3. Lock a test set away ----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"\nStep 3. {len(X_train)} tumours to work with, {len(X_test)} locked away until step 6")

# --- Step 3, continued. A trivial baseline --------------------------------------------------------------
baseline = DummyClassifier(strategy="most_frequent")      # always says "benign"
baseline_accuracy = cross_val_score(baseline, X_train, y_train, cv=5).mean()
baseline_flags = cross_val_predict(baseline, X_train, y_train, cv=5)
print(f"   Baseline 'always benign': accuracy {baseline_accuracy:.2f}")
print(f"   {describe(baseline_flags, y_train)}")

# --- Step 4. A first model, scored with cross-validation ---------------------------------------
# The scaler lives INSIDE the pipeline, so each fold scales with its own training part.
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
accuracies = cross_val_score(model, X_train, y_train, cv=5)
# Out-of-fold probabilities: every training tumour is scored by a model that never saw it.
probability = cross_val_predict(model, X_train, y_train, cv=5, method="predict_proba")[:, 1]
print(f"\nStep 4. Logistic regression: accuracy {accuracies.mean():.3f} "
      f"(folds: {', '.join(f'{a:.2f}' for a in accuracies)})")
print(f"   at the default threshold 0.5: {describe(probability >= 0.5, y_train)}")

# --- Step 5. Choose the threshold from the costs --------------------------------------------------
# The model gives a probability. WE decide how high it must be before we flag.
thresholds = np.round(np.arange(0.05, 0.95, 0.05), 2)
costs = [total_cost(probability >= t, y_train) for t in thresholds]
best_threshold = float(thresholds[int(np.argmin(costs))])
print("\nStep 5. Cross-validated results at different thresholds:")
for t in [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.9]:
    marker = "  <- lowest cost" if t == best_threshold else ""
    print(f"   flag if p >= {t:<4}: {describe(probability >= t, y_train)}{marker}")
rule_of_thumb = COST_FALSE_POSITIVE / (COST_FALSE_POSITIVE + COST_FALSE_NEGATIVE)
print(f"   Rule of thumb, cost_FP / (cost_FP + cost_FN) = {rule_of_thumb:.2f}: the same region.")

# --- Step 6. Open the test set, once -----------------------------------------------------------------
model.fit(X_train, y_train)
test_probability = model.predict_proba(X_test)[:, 1]
print("\nStep 6. The test set, opened once:")
print(f"   threshold {best_threshold}: {describe(test_probability >= best_threshold, y_test)}")
print(f"   threshold 0.5:  {describe(test_probability >= 0.5, y_test)}")

# --- Step 6, continued. Subgroups: is it equally good for small and large tumours? ---------------------------
# An overall score can hide a group the model serves badly (Day 23). We have no
# patient details here, so we split by tumour size. Always print the counts.
median_radius = np.median(X_train[:, 0])
def subgroup_report(name, probabilities, truth, radius):
    lines = []
    for label, group in [("small", radius < median_radius), ("large", radius >= median_radius)]:
        flagged = probabilities[group] >= best_threshold
        malignant, benign = truth[group] == 1, truth[group] == 0
        lines.append(f"   {name}, {label} tumours: caught {int((flagged & malignant).sum())} of "
                     f"{int(malignant.sum())} malignant; {int((flagged & benign).sum())} false "
                     f"alarms among {int(benign.sum())} benign")
    return lines
subgroup_lines = (subgroup_report("cross-validation", probability, y_train, X_train[:, 0])
                  + subgroup_report("test set", test_probability, y_test, X_test[:, 0]))
print("   Subgroups by size (mean radius below or above the training median):")
print("\n".join(subgroup_lines))

# --- Step 7. The model card: one page that travels with the model ---------------------------------------
test_flags = test_probability >= best_threshold
model_card = f"""
MODEL CARD: tumour-flagger v1 (teaching example, not for clinical use)
Purpose      Flag tumour samples for urgent follow-up. A person makes the decision.
Not for      Diagnosis without review; data measured by a different process.
Data         {len(X)} samples from one source ({y.mean():.0%} malignant), 30 numeric
             measurements each, no missing values. {len(X_train)} for training, {len(X_test)} for testing.
Model        Standardised features -> logistic regression.
Threshold    Flag if probability >= {best_threshold}. Chosen by cross-validation to minimise
             cost, with a missed malignancy costed at {COST_FALSE_NEGATIVE}x a false alarm.
Test result  {describe(test_flags, y_test)}.
Baseline     'Always benign': {describe(baseline_flags, y_train)}.
Subgroups    Small tumours: few malignant cases in the data, so recall there is
             uncertain. Most false alarms are large benign tumours.
Limits       One source, {len(X)} cases, one point in time. Not checked on other
             hospitals, equipment or patient groups.
Monitoring   Watch input drift monthly; re-check recall when confirmed labels arrive.
"""
print("\nStep 7." + model_card)

# --- Figure: the trade-off behind step 5 --------------------------------------------------------------
recalls = [((probability >= t) & (y_train == 1)).sum() / y_train.sum() for t in thresholds]
precisions = [((probability >= t) & (y_train == 1)).sum() / (probability >= t).sum() for t in thresholds]
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
left.plot(thresholds, recalls, marker="o", label="recall (malignant caught)")
left.plot(thresholds, precisions, marker="s", label="precision (flags that were right)")
left.axvline(best_threshold, color="grey", linestyle="--")
left.set_xlabel("threshold")
left.set_title("Precision and recall move in opposite directions")
left.legend()
right.plot(thresholds, costs, marker="o", color="tab:red")
right.axvline(best_threshold, color="grey", linestyle="--")
right.set_xlabel("threshold")
right.set_ylabel("total cost on training folds")
right.set_title("Cost of errors at each threshold")
plt.tight_layout()
plt.show()
