"""
Day 27, Exercise 3: A predict function that cannot be crashed

A deployed model receives whatever the outside world sends it. Your job is to
write validate(), which checks a request BEFORE the model sees it.

The script runs as it is, but validate() accepts everything, so bad requests
either crash the "server" or get a confident, meaningless answer.
"""
import pickle
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

# --- "Development": train and package the model ---------------------------------
iris = load_iris()
model = LogisticRegression(max_iter=1000).fit(iris.data, iris.target)
blob = pickle.dumps({"version": "iris-v1", "model": model,
                     "class_names": [str(n) for n in iris.target_names]})

# --- "Production": load the package and answer requests -------------------------
served = pickle.loads(blob)

def validate(features):
    """Return None if the request is fine, or a short error message (a string) if not."""
    # TODO 1: reject anything that is not a list (or tuple) of exactly 4 items.
    # TODO 2: reject items that are not numbers (int or float).
    # TODO 3: reject NaN values and values that are zero or negative
    #         (hint: a NaN is the only number for which value != value is True).
    return None

def predict(features):
    problem = validate(features)
    if problem is not None:
        return {"error": problem}
    x = np.array(features, dtype=float).reshape(1, -1)
    label = int(served["model"].predict(x)[0])
    return {"model_version": served["version"], "prediction": served["class_names"][label]}

requests = [
    [5.1, 3.5, 1.4, 0.2],          # a normal flower
    [6.7, 3.0, 5.2, 2.3],          # another normal flower
    [5.1, 3.5, 1.4],               # one measurement missing
    "5.1, 3.5, 1.4, 0.2",          # a string instead of a list
    [5.1, "wide", 1.4, 0.2],       # a word where a number should be
    [5.1, 3.5, -1.4, 0.2],         # a negative length
    [5.1, 3.5, float("nan"), 0.2], # a missing value that slipped through
]
for request in requests:
    try:
        print(f"{request!r:<28} -> {predict(request)}")
    except Exception as error:
        print(f"{request!r:<28} -> SERVER CRASHED: {type(error).__name__}")

