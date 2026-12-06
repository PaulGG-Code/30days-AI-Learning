"""
Day 27 Example: Packaging, Serving and Watching a Model (no server needed)

A web server cannot run in the browser, but everything around it can.
This script shows the three jobs that surround every deployed model:

  1. Packaging  - turn the trained model into bytes and load it back
  2. Serving    - a predict() function that validates its input before trusting it
  3. Monitoring - a simple drift check that compares incoming data with training data
"""
import pickle
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# --- Train a small model (this happens in "development") ----------------------
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=42, stratify=iris.target
)
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
print(f"Model trained. Test accuracy: {model.score(X_test, y_test):.2f}")

# --- 1. Packaging --------------------------------------------------------------
# We bundle the model with everything the server needs to use it safely:
# a version label, the class names, and statistics of the training data.
package = {
    "version": "iris-v1",
    "model": model,
    "class_names": [str(name) for name in iris.target_names],
    "feature_names": list(iris.feature_names),
    "train_mean": X_train.mean(axis=0),
    "train_std": X_train.std(axis=0),
    "train_min": X_train.min(axis=0),
    "train_max": X_train.max(axis=0),
}
blob = pickle.dumps(package)          # bytes you could write to a file or upload
print(f"Packaged model '{package['version']}' into {len(blob):,} bytes")

# "Production" loads the bytes back. Only ever unpickle files you created
# yourself: loading a pickle from an untrusted source can run arbitrary code.
served = pickle.loads(blob)
same = np.array_equal(served["model"].predict(X_test), model.predict(X_test))
print(f"Reloaded model gives identical predictions: {same}")

# --- 2. Serving: validate first, predict second --------------------------------
def predict(features):
    """Return a prediction, or a clear error message for bad input."""
    if not isinstance(features, (list, tuple)) or len(features) != 4:
        return {"error": "expected a list of exactly 4 numbers"}
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in features):
        return {"error": "all 4 values must be numbers"}
    x = np.array(features, dtype=float)
    if np.isnan(x).any() or (x <= 0).any():
        return {"error": "measurements must be positive numbers"}
    probabilities = served["model"].predict_proba(x.reshape(1, -1))[0]
    best = int(np.argmax(probabilities))
    result = {
        "model_version": served["version"],
        "prediction": served["class_names"][best],
        "confidence": round(float(probabilities[best]), 3),
    }
    # Inputs far outside anything seen in training get a warning, not a refusal.
    outside = (x < served["train_min"] * 0.5) | (x > served["train_max"] * 1.5)
    if outside.any():
        result["warning"] = "input is far outside the training data; do not trust this"
    return result

print("\nRequests:")
for request in [[5.1, 3.5, 1.4, 0.2], [6.7, 3.0, 5.2, 2.3], [5.1, 3.5], [5.1, "3.5", 1.4, 0.2],
                [5.1, 3.5, -1.4, 0.2], [51.0, 35.0, 14.0, 2.0]]:
    print(f"  {request} -> {predict(request)}")

# --- 3. Monitoring: has the incoming data drifted? -----------------------------
def drift_report(incoming, threshold=0.5):
    """Compare each feature's mean with training, in units of training std."""
    shifts = np.abs(incoming.mean(axis=0) - served["train_mean"]) / served["train_std"]
    for name, shift in zip(served["feature_names"], shifts):
        flag = "DRIFT" if shift > threshold else "ok"
        print(f"    {name:<18} shift = {shift:4.2f} std   {flag}")
    return bool((shifts > threshold).any())

rng = np.random.default_rng(0)
week_1 = X_test + rng.normal(0, 0.05, X_test.shape)   # looks like training data
week_9 = week_1.copy()
week_9[:, 2:] = week_9[:, 2:] * 0.6                    # a miscalibrated ruler shrinks the petal readings

for label, batch in [("Week 1", week_1), ("Week 9", week_9)]:
    print(f"\n{label}: drift check on {len(batch)} incoming flowers")
    drifted = drift_report(batch)
    # In real life the true labels arrive late or never. Here we have them, so we
    # can see what the drift check was warning us about.
    accuracy = served["model"].score(batch, y_test)
    print(f"    drift detected: {drifted}   accuracy (once labels arrive): {accuracy:.2f}")

print("\nWhen drift appears: investigate, fix the data or retrain, and keep the")
print("previous model version so you can roll back if the new one is worse.")
