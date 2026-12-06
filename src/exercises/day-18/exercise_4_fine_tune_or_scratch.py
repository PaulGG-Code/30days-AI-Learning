"""
Day 18, Exercise 4: Fine-tune or train from scratch?

A network was pre-trained on clean digit images. The new task is the same digits
from a dim, noisy scanner, and there are only a few labelled scans.
Complete fine_tune() and compare it with training from scratch for different
amounts of new data.
"""
import copy
import warnings

import numpy as np
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)
rng = np.random.default_rng(0)

X, y = load_digits(return_X_y=True)
X = X / 16.0
X_general, X_new, y_general, y_new = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
X_new = np.clip(X_new * 0.5 + 0.3 + rng.normal(0, 0.15, X_new.shape), 0, 1)  # the dim, noisy scanner
X_pool, X_test, y_pool, y_test = train_test_split(X_new, y_new, test_size=0.5, random_state=0, stratify=y_new)


def new_network():
    return MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=0)


pretrained = new_network().fit(X_general, y_general)
print(f"Pre-trained model on the new domain, no adaptation: {pretrained.score(X_test, y_test):.2f}\n")


def fine_tune(pretrained, X_small, y_small, passes=50):
    """Return a fine-tuned COPY of the pre-trained model."""
    model = copy.deepcopy(pretrained)   # never change the original
    # TODO 1: call model.partial_fit(X_small, y_small) `passes` times.
    #         Each call is one more pass over the small dataset.
    return model


print("examples   from scratch   fine-tuned")
for n in (20, 40, 80, 160):
    X_small, _, y_small, _ = train_test_split(X_pool, y_pool, train_size=n, random_state=0, stratify=y_pool)
    # TODO 2: train a new_network() from scratch on X_small, y_small and replace
    #         the 0.0 below with its score on X_test, y_test.
    scratch_score = 0.0  # placeholder
    tuned_score = fine_tune(pretrained, X_small, y_small).score(X_test, y_test)
    print(f"{n:8d}   {scratch_score:12.2f}   {tuned_score:10.2f}")
