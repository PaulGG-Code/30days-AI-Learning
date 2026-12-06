"""
Day 18 Example: The Fine-tuning Idea on a Small Network (scikit-learn only)

Fine-tuning a real LLM needs a GPU, but the idea fits in a small experiment:

  1. Pre-train: train a network on plenty of general data.
  2. Fine-tune: keep those learned weights and continue training for a short time
     on a small dataset from the new, specialised domain.

Here the "general data" is clean images of handwritten digits. The "new domain" is
the same digits seen through a dim, noisy scanner, and we only have 40 labelled
scans. We compare three models on the new domain:
  - the pre-trained model used as it is,
  - a fresh model trained from scratch on the 40 scans,
  - the pre-trained model fine-tuned on the 40 scans.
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
X = X / 16.0  # pixel values from 0 to 1

# Half of the images are the general data, the other half become the new domain
X_general, X_new, y_general, y_new = train_test_split(
    X, y, test_size=0.5, random_state=0, stratify=y
)


def dim_noisy_scanner(images):
    """The new domain: lower contrast, a grey background and random noise."""
    return np.clip(images * 0.5 + 0.3 + rng.normal(0, 0.15, images.shape), 0, 1)


X_new = dim_noisy_scanner(X_new)

# Only 40 labelled examples of the new domain to learn from; the rest is for testing
X_small, X_new_test, y_small, y_new_test = train_test_split(
    X_new, y_new, train_size=40, random_state=0, stratify=y_new
)
print(f"General data: {len(X_general)} images. New domain: {len(X_small)} for training, "
      f"{len(X_new_test)} for testing.\n")


def new_network():
    return MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=0)


# 1. Pre-training on the large general dataset
pretrained = new_network().fit(X_general, y_general)

# 2. Baseline: train from scratch on the 40 new examples only
from_scratch = new_network().fit(X_small, y_small)

# 3. Fine-tuning: start from a copy of the pre-trained weights and keep training.
#    partial_fit() does one more pass over the data without resetting the weights.
fine_tuned = copy.deepcopy(pretrained)
print("Fine-tuning, accuracy on the new domain after each stage:")
for passes in range(1, 51):
    fine_tuned.partial_fit(X_small, y_small)
    if passes in (1, 5, 20, 50):
        print(f"  passes over the 40 examples: {passes:2d}   accuracy: "
              f"{fine_tuned.score(X_new_test, y_new_test):.2f}")

print("\nAccuracy on the new domain (dim, noisy scans):")
print(f"  pre-trained, not adapted:        {pretrained.score(X_new_test, y_new_test):.2f}")
print(f"  from scratch on 40 examples:     {from_scratch.score(X_new_test, y_new_test):.2f}")
print(f"  pre-trained, then fine-tuned:    {fine_tuned.score(X_new_test, y_new_test):.2f}")

print("\nAccuracy on the original general data (did fine-tuning cost anything?):")
print(f"  before fine-tuning: {pretrained.score(X_general, y_general):.2f}")
print(f"  after fine-tuning:  {fine_tuned.score(X_general, y_general):.2f}")

print("\nWhat to notice:")
print("- The pre-trained model alone struggles: the new domain looks different.")
print("- 40 examples are too few to learn digits from scratch.")
print("- Fine-tuning wins because it reuses what pre-training already learned.")
print("- The fine-tuned model got a little worse on the original data. This is")
print("  called forgetting, and it gets worse the more the new data differs.")
