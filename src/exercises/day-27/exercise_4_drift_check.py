"""
Day 27, Exercise 4: Catch drift before the labels arrive

A wine classifier is in production. Three batches of new measurements come in.
Write drift_report(), which compares each feature of a batch with the training
data and returns the names of the features that have moved.

The script runs as it is, but drift_report() never reports anything.
"""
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
    # TODO 1: compute the mean of every feature in the batch (axis=0).
    # TODO 2: compute the shift: absolute difference from train_mean, divided by train_std.
    # TODO 3: return a list of "name (shift)" strings for the features whose shift is
    #         above the threshold, e.g. "proline (2.1)". Names are in wine.feature_names.
    return []

for name, batch in [("Batch A", batch_a), ("Batch B", batch_b), ("Batch C", batch_c)]:
    drifted = drift_report(batch)
    print(f"{name}: drifted features: {', '.join(drifted) if drifted else 'none'}")
    print(f"         accuracy once the true labels arrive: {model.score(batch, y_live):.2f}")

