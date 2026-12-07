"""
Lesson 50, Exercise 4: Ship the machine-failure model and watch it

This extends exercise 3. The model and its threshold (0.06, chosen from the
costs) are ready. Now do the second half of the checklist:

  - package the model with its threshold and training statistics
  - save it to an in-memory buffer, load it back, prove the copy is identical
  - write a drift check that needs no labels
  - run it on two weeks of new data. In the second week one sensor has
    developed a fault. Find out which one from the drift check alone, and
    see what the fault does to the failures caught.

The script runs as it is, but nothing is saved and the drift check reports
a shift of 0.00 for every sensor.
"""
import io
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SENSORS = ["temperature", "vibration", "age", "load"]
THRESHOLD = 0.06

# --- The data and model from exercise 3 -----------------------------------------------
rng = np.random.default_rng(0)
n = 3000
temperature = rng.normal(70, 8, n)
vibration = rng.gamma(4, 0.5, n)
age = rng.uniform(0, 15, n)
load = rng.normal(60, 15, n)
risk = (0.09 * (temperature - 70) + 1.1 * (vibration - 2) + 0.12 * (age - 7.5)
        + 0.02 * (load - 60) - 3.4)
y = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)
X = np.column_stack([temperature, vibration, age, load])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)

# --- Package, save, reload ----------------------------------------------------------------
# TODO 1: build a dict called package with the keys "model", "threshold",
#         "train_mean", "train_std" and "n_train" (mean and std per column of X_train).
# TODO 2: pickle.dump it into an io.BytesIO() buffer, rewind the buffer with
#         .seek(0), and pickle.load it back into `loaded`.
loaded = {"model": model, "threshold": THRESHOLD}        # placeholder: nothing was saved
identical = False                                        # placeholder
# TODO 3: set `identical` by comparing predict_proba of model and loaded["model"]
#         on X_test with np.array_equal.
print(f"Reloaded copy gives identical probabilities: {identical}")

# --- Two weeks of incoming data -----------------------------------------------------------------
week_1 = X_test[: len(X_test) // 2].copy()
week_2 = X_test[len(X_test) // 2:].copy()
truth_1, truth_2 = y_test[: len(X_test) // 2], y_test[len(X_test) // 2:]
week_2[:, 1] *= 0.7        # the fault (pretend you cannot see this line)

def drift_check(batch):
    """Shift of each sensor's average, in training standard deviations, and the alarm level."""
    # TODO 4: shift = abs(batch mean - training mean) / training std, per column,
    #         using the statistics stored in `loaded`.
    #         alarm_level = 3 * sqrt(1 / len(batch) + 1 / n_train)
    shift = np.zeros(batch.shape[1])                     # placeholder
    alarm_level = 1.0                                    # placeholder
    return shift, alarm_level

for name, batch, truth in [("Week 1", week_1, truth_1), ("Week 2", week_2, truth_2)]:
    shift, alarm_level = drift_check(batch)
    flagged = loaded["model"].predict_proba(batch)[:, 1] >= loaded["threshold"]
    caught = int((flagged & (truth == 1)).sum())
    print(f"\n{name}: {len(batch)} machine-weeks, alarm level {alarm_level:.2f} std")
    for sensor, value in zip(SENSORS, shift):
        print(f"   {sensor:<12} shift {value:.2f} std  {'DRIFT' if value > alarm_level else 'ok'}")
    print(f"   share flagged for inspection: {flagged.mean():.0%}")
    print(f"   once the week is over: caught {caught} of {int(truth.sum())} failures")
