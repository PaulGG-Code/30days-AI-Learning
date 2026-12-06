These exercises practise the decisions around a deployed model: where to run it, how to protect it from bad input, and how to notice when the world has changed.

## Exercise 1: Pick the deployment strategy

For each situation, choose cloud, on-premise or edge deployment and give the one reason from the lesson that decides it.

1. A keyboard app that suggests the next word as you type, which must work in airplane mode.
2. A hospital that wants a model to read patient scans; regulations say the scans may not leave the hospital's own systems.
3. A three-person startup launching a chatbot; some days it gets 50 visitors, some days 50,000.

<details>
<summary>Show answer</summary>

1. **Edge.** The model must run on the phone itself: it works offline, responds instantly, and what you type never leaves the device. The price is that the model must be small.
2. **On-premise.** Full control over the data and compliance with the regulation are the deciding factors, even though the hospital has to buy and run the hardware itself.
3. **Cloud.** The load swings a thousandfold, and cloud platforms scale up and down automatically. A tiny team also cannot afford the upfront cost or the operational work of running its own servers.

</details>

## Exercise 2: The spam filter that got worse

A spam filter was 98% accurate when it was deployed. Nobody has touched it since. Six months later users complain that spam is getting through. An engineer retrains it on recent emails and deploys the new version on Friday evening to all users at once; on Saturday, users complain that real emails are landing in the spam folder.

(a) Why did an unchanged model get worse? Name the kind of drift. (b) What should the team have been monitoring to catch this earlier? (c) What should they do right now, on Saturday, and what should they have done differently on Friday?

<details>
<summary>Show answer</summary>

(a) The model did not change, but the emails did. Spammers changed their wording and tricks, so what counts as spam, and what spam looks like, moved away from the training data. That is concept drift (the meaning of "spam" evolved), usually accompanied by data drift (the words in incoming emails changed).

(b) Signals that do not need to wait for complaints: the distribution of the inputs (are new words and patterns appearing?), the share of emails being marked as spam (a sudden fall or rise is suspicious), and accuracy on a small sample of recent emails that people label by hand.

(c) On Saturday: roll back to the previous version first, then investigate. A known, slightly stale model is better than an unknown, broken one. On Friday they should have kept the old version ready, tried the new model in shadow mode or on a small share of users (a canary release), and compared its results with the old model before giving it to everyone.

</details>

## Exercise 3: A predict function that cannot be crashed

Open the "Run it" tab and pick `exercise_3_validate_requests.py` from the file list. It packages an Iris model with pickle, reloads it, and sends it seven requests. As written, `validate()` accepts everything, so four of the bad requests crash the "server" and one (a negative petal length) gets a confident, meaningless answer. Complete `validate()` so that it returns `None` for a good request and a short error message otherwise. You are done when the two good requests still get predictions and the five bad ones each get a clear error, with no crashes.

<details>
<summary>Show answer</summary>

```python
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
    if not isinstance(features, (list, tuple)) or len(features) != 4:
        return "expected a list of exactly 4 numbers"
    for value in features:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "every measurement must be a number"
        if value != value:                      # only NaN is not equal to itself
            return "measurements must not be NaN"
        if value <= 0:
            return "measurements must be greater than 0"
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
```

Expected output:

```
[5.1, 3.5, 1.4, 0.2]         -> {'model_version': 'iris-v1', 'prediction': 'setosa'}
[6.7, 3.0, 5.2, 2.3]         -> {'model_version': 'iris-v1', 'prediction': 'virginica'}
[5.1, 3.5, 1.4]              -> {'error': 'expected a list of exactly 4 numbers'}
'5.1, 3.5, 1.4, 0.2'         -> {'error': 'expected a list of exactly 4 numbers'}
[5.1, 'wide', 1.4, 0.2]      -> {'error': 'every measurement must be a number'}
[5.1, 3.5, -1.4, 0.2]        -> {'error': 'measurements must be greater than 0'}
[5.1, 3.5, nan, 0.2]         -> {'error': 'measurements must not be NaN'}
```

The most dangerous request in the starter was not one of the crashes. It was the negative petal length, which the model happily classified as "setosa". A model always gives an answer, even to nonsense, so the checks have to happen before the model is asked. (`isinstance(value, bool)` is tested first because Python counts `True` and `False` as integers.)

</details>

## Exercise 4: Catch drift before the labels arrive

Open the "Run it" tab and pick `exercise_4_drift_check.py`. A wine classifier is in production and three batches of new measurements arrive. Complete `drift_report()`: for each feature, compute how far the batch mean is from the training mean, measured in training standard deviations, and return the features that moved by more than 0.5. You are done when the script names the drifted feature in one batch. Then look at the accuracies and answer: did the drift check catch every problem?

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

wine = load_wine()
X_train, X_live, y_train, y_live = train_test_split(
    wine.data, wine.target, test_size=0.4, random_state=27, stratify=wine.target
)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)

# The reference: what "normal" looked like at training time.
train_mean = X_train.mean(axis=0)
train_std = X_train.std(axis=0)

# Three batches of incoming data.
rng = np.random.default_rng(27)
batch_a = X_live + rng.normal(0, 0.02, X_live.shape) * train_std     # ordinary noise
batch_b = batch_a.copy()
batch_b[:, 12] = batch_b[:, 12] / 10      # "proline" now arrives in different units
batch_c = batch_a.copy()
batch_c[:, 0] = batch_c[:, 0] + 0.3       # "alcohol" readings creep upwards a little

def drift_report(batch, threshold=0.5):
    """Return the names of features whose mean moved more than threshold training stds."""
    batch_mean = batch.mean(axis=0)
    shifts = np.abs(batch_mean - train_mean) / train_std
    return [f"{name} ({shift:.1f})"
            for name, shift in zip(wine.feature_names, shifts) if shift > threshold]

for name, batch in [("Batch A", batch_a), ("Batch B", batch_b), ("Batch C", batch_c)]:
    drifted = drift_report(batch)
    print(f"{name}: drifted features: {', '.join(drifted) if drifted else 'none'}")
    print(f"         accuracy once the true labels arrive: {model.score(batch, y_live):.2f}")
```

Expected output:

```
Batch A: drifted features: none
         accuracy once the true labels arrive: 1.00
Batch B: drifted features: proline (2.2)
         accuracy once the true labels arrive: 0.79
Batch C: drifted features: none
         accuracy once the true labels arrive: 0.99
```

- **Batch A** is ordinary data: no drift, accuracy unchanged.
- **Batch B** has `proline` arriving in different units. Its mean is 2.2 standard deviations from the training mean, the check flags it, and accuracy has indeed collapsed from 1.00 to 0.79. The check needed no labels, so it could raise the alarm on the day the data arrived.
- **Batch C** has `alcohol` readings that crept up by 0.3. That is a shift of less than 0.5 standard deviations, so the check stays silent, and accuracy is slightly lower (0.99). No single threshold is right: a lower one would catch this but would also raise more false alarms on ordinary noise. This is why teams watch several signals, and still check real accuracy whenever labels do arrive.

</details>
