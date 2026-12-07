"""
Lesson 50 Example 2: Ship it, then keep watching (capstone, part 2)

Part 1 ended with an evaluated model and a model card. This part covers the
last two steps of the lesson's checklist:

  Step 8. package the model with everything needed to use it correctly,
          save it, load it back, and prove the copy behaves identically
  Step 9. simulate six months of use in which one measurement slowly goes
          wrong, catch the change from the INPUTS alone, before any labels
          arrive, watch what it does to performance, and decide what to do

The browser cannot write files, so we "save" to an in-memory buffer. On your
own computer you would open a real file instead; nothing else changes.

THIS IS A TEACHING EXAMPLE, NOT MEDICAL ADVICE.
"""
import io
import pickle
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# --- The model from part 1 (same data, same split, same threshold) -----------------
data = load_breast_cancer()
feature_names = [str(name) for name in data.feature_names]
X, y = data.data, (data.target == 0).astype(int)          # 1 = malignant
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
THRESHOLD = 0.15                                           # chosen from the costs in part 1

# --- Step 8. Package: the model is not enough on its own ------------------------------------
# Whoever loads this needs the threshold, the column order, and a picture of
# what "normal" input looked like, or they cannot use or monitor it properly.
package = {
    "version": "tumour-flagger-v1",
    "model": model,
    "threshold": THRESHOLD,
    "feature_names": feature_names,
    "train_mean": X_train.mean(axis=0),
    "train_std": X_train.std(axis=0),
    "n_train": len(X_train),
    "expected_flag_rate": float((model.predict_proba(X_train)[:, 1] >= THRESHOLD).mean()),
}

# --- Step 8, continued. Save, reload, verify ---------------------------------------------------------------
buffer = io.BytesIO()                  # behaves like a file, but lives in memory
pickle.dump(package, buffer)
print(f"Step 8. Saved '{package['version']}' ({buffer.tell():,} bytes)")

buffer.seek(0)                         # rewind, as if opening the file again
# Only unpickle files you created yourself: loading a pickle can run code.
loaded = pickle.load(buffer)
before = model.predict_proba(X_test)[:, 1]
after = loaded["model"].predict_proba(X_test)[:, 1]
print(f"   Reloaded copy gives identical probabilities on all {len(X_test)} test tumours: "
      f"{np.array_equal(before, after)}")

def flag(batch):
    """What the deployed service does: probability, then the packaged threshold."""
    return loaded["model"].predict_proba(batch)[:, 1] >= loaded["threshold"]

# --- Step 9. Six months of incoming data, with a slow fault ------------------------------------------
# From month 3 the imaging software is miscalibrated a little more each month:
# every length it reports (radius, perimeter) comes out too small, and every
# area too small by the square of that factor. Nobody is told.
length_columns = [i for i, n in enumerate(feature_names) if "radius" in n or "perimeter" in n]
area_columns = [i for i, n in enumerate(feature_names) if "area" in n]
calibration = {1: 1.00, 2: 1.00, 3: 0.95, 4: 0.90, 5: 0.85, 6: 0.80}

def incoming_batch(month):
    """This month's tumours, as the faulty software reports them. To isolate the
    effect of the fault we reuse the same 143 test tumours every month."""
    batch = X_test.copy()
    batch[:, length_columns] *= calibration[month]
    batch[:, area_columns] *= calibration[month] ** 2
    return batch, y_test

# --- Step 9, continued. A drift check that needs no labels -----------------------------------------------------------
# For each feature: how far is this batch's average from the training average,
# measured in training standard deviations? Chance alone moves the average of a
# small batch a little, so we raise the alarm only at three times that wobble.
def drift_check(batch):
    shift = np.abs(batch.mean(axis=0) - loaded["train_mean"]) / loaded["train_std"]
    wobble = np.sqrt(1 / len(batch) + 1 / loaded["n_train"])
    return shift, 3 * wobble

print("\nStep 9. Month by month. The first three columns need no labels; recall needs")
print("   them, and in real life confirmed labels arrive weeks or months later.")
print("   month  largest shift  features over alarm level  share flagged  | recall  missed")
for month in range(1, 7):
    batch, truth = incoming_batch(month)
    shift, alarm_level = drift_check(batch)
    flagged = flag(batch)
    caught = (flagged & (truth == 1)).sum()
    missed = int((truth == 1).sum() - caught)
    status = "DRIFT" if (shift > alarm_level).any() else "ok"
    print(f"   {month:>5}  {shift.max():>8.2f} std  {int((shift > alarm_level).sum()):>14} {status:<10}"
          f"  {flagged.mean():>10.0%}    |  {caught / (truth == 1).sum():.2f}  {missed:>6}")
print(f"   (alarm level: {alarm_level:.2f} std; share flagged on the training data: "
      f"{loaded['expected_flag_rate']:.0%})")

# Which features moved? The alarm should point at the cause.
worst = np.argsort(-shift)[:4]
print("\n   Month 6, features that moved most: "
      + ", ".join(f"{feature_names[i]} ({shift[i]:.2f})" for i in worst))

# --- Step 9, continued. What to do about it ------------------------------------------------------------------------------
print("""
What the table says:
  - Months 1-2: every shift is within chance. Leave the model alone.
  - Month 3: the fault has begun and one more tumour is missed, but the shift is
    still inside the range of chance. No detector sees everything.
  - Months 4-6: the input alarm fires, with no labels needed, and it points at
    the size measurements. The share flagged drifts down too: a second warning.
  - Recall decays as the fault grows: malignant tumours are measured as smaller
    than they are, and slip under the threshold.
What to do: here the WORLD did not change, a measurement broke. Retraining on
broken inputs would teach the model the fault. Fix the calibration, then re-check.
Retrain when the world itself has moved: new equipment for good, a new patient
population, or recall on fresh labels below the floor you set before launch.
Keep the previous version stored, so that you can roll back (Day 27).""")
