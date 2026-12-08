"""
Lesson 87: Probing a small network to read what its layers represent (numpy only)

We train a small network on one question about a handwritten digit:
"is this digit greater than 4?". It is never told which digit it is looking at.

Then we open it up. For every layer we record the activations (the numbers
that layer produces) and train a PROBE on them: a plain linear classifier whose
only job is to read some property back out of those numbers. We probe for

    task    is the digit greater than 4?      (what the network was trained on)
    digit   which digit is it, 0 to 9?        (never given as a label)
    parity  is it odd or even?                (nothing to do with the task)
    stamp   was a corner mark added?          (an extra 65th pixel we add ourselves,
                                               inked on a random half of the images)

and we run two controls, so that we can tell what the probe does by itself:
the same probes on an UNTRAINED copy of the network, and a probe trained on
RANDOM labels.
"""
import numpy as np
from sklearn.datasets import load_digits

# --- Data: 8x8 digit images, plus one extra "stamp" pixel ---------------------------
digits = load_digits()
rng = np.random.default_rng(0)
n = len(digits.target)
stamp = rng.integers(0, 2, n)                        # 0 or 1, independent of the digit
X = np.column_stack([digits.data / 16.0, stamp])     # 64 pixels in 0..1, then the stamp
digit = digits.target
properties = {                                       # name -> one integer label per image
    "task": (digit > 4).astype(int),
    "digit": digit,
    "parity": digit % 2,
    "stamp": stamp,
}
order = rng.permutation(n)
train, test = order[:1200], order[1200:]             # 1200 images to fit on, 597 held out

# --- The network: 65 -> 32 -> 16 -> 8 -> 1, ReLU between layers (Lesson 35) ---------
sizes = [65, 32, 16, 8, 1]
layer_names = ["input", "hidden 1", "hidden 2", "hidden 3", "output"]


def init_network(seed):
    r = np.random.default_rng(seed)
    return [[r.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)] for a, b in zip(sizes[:-1], sizes[1:])]


def forward(net, x):
    """Return the activations of every layer: [input, hidden 1, hidden 2, hidden 3, output]."""
    acts = [x]
    for i, (W, b) in enumerate(net):
        z = acts[-1] @ W + b
        acts.append(z if i == len(net) - 1 else np.maximum(z, 0))   # no ReLU on the output
    return acts


def train_network(net, x, y, steps=600, lr=0.01):
    """Mini-batch training with Adam (Lesson 36) on the yes/no task. The output is one logit."""
    m = [[np.zeros_like(p) for p in layer] for layer in net]
    v = [[np.zeros_like(p) for p in layer] for layer in net]
    r = np.random.default_rng(1)
    for step in range(1, steps + 1):
        idx = r.integers(0, len(x), 64)
        acts = forward(net, x[idx])
        p = 1 / (1 + np.exp(-acts[-1][:, 0]))                 # sigmoid: probability of "greater than 4"
        delta = ((p - y[idx]) / len(idx))[:, None]            # gradient of the loss at the output
        for i in reversed(range(len(net))):
            grads = [acts[i].T @ delta, delta.sum(axis=0)]
            if i > 0:
                delta = (delta @ net[i][0].T) * (acts[i] > 0)  # back through the weights and the ReLU
            for j in range(2):
                m[i][j] = 0.9 * m[i][j] + 0.1 * grads[j]
                v[i][j] = 0.999 * v[i][j] + 0.001 * grads[j] ** 2
                net[i][j] -= lr * (m[i][j] / (1 - 0.9 ** step)) / (np.sqrt(v[i][j] / (1 - 0.999 ** step)) + 1e-8)
    return net


# --- The probe: softmax regression on one layer's activations -----------------------
def fit_probe(acts, labels, steps=150, lr=1.0, l2=1e-3):
    """Fit a linear classifier that predicts `labels` from `acts`. Returns a predict function and W."""
    mean, std = acts.mean(axis=0), acts.std(axis=0) + 1e-6
    a = (acts - mean) / std                              # standardise, so one step size suits every layer
    n_classes = labels.max() + 1
    W, b = np.zeros((a.shape[1], n_classes)), np.zeros(n_classes)
    onehot = np.eye(n_classes)[labels]
    for _ in range(steps):                               # plain gradient descent on cross-entropy
        scores = a @ W + b
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        g = (p - onehot) / len(a)
        W -= lr * (a.T @ g + l2 * W)
        b -= lr * g.sum(axis=0)
    return (lambda new: (((new - mean) / std) @ W + b).argmax(axis=1)), W / std[:, None]


def probe_accuracy(acts_train, acts_test, labels):
    """Train a probe on the training images, score it on the held-out images."""
    predict, _ = fit_probe(acts_train, labels[train])
    return (predict(acts_test) == labels[test]).mean()


# --- Train one network; keep an untrained copy with the same starting weights -------
untrained = init_network(0)
trained = train_network(init_network(0), X[train], properties["task"][train].astype(float))
for name, net in (("trained", trained), ("untrained", untrained)):
    guess = forward(net, X[test])[-1][:, 0] > 0
    print(f"{name:>9} network, accuracy on 'greater than 4' (held-out images): "
          f"{(guess == properties['task'][test]).mean():.1%}")

# --- Probe every layer of both networks ---------------------------------------------
random_labels = np.random.default_rng(7).integers(0, 2, n)   # control: a coin flip per image
print("\nProbe accuracy on held-out images. Guessing would score: task 50%, digit 10%, parity 50%, stamp 50%.")
header = f"{'layer':<10}{'width':>6}{'task':>9}{'digit':>9}{'parity':>9}{'stamp':>9}   random labels (train / held-out)"
for name, net in (("TRAINED network", trained), ("UNTRAINED network (same shape, random weights)", untrained)):
    acts_train, acts_test = forward(net, X[train]), forward(net, X[test])
    print(f"\n{name}\n{header}")
    for layer in range(len(sizes)):
        scores = [probe_accuracy(acts_train[layer], acts_test[layer], labels) for labels in properties.values()]
        predict, _ = fit_probe(acts_train[layer], random_labels[train])
        fit = (predict(acts_train[layer]) == random_labels[train]).mean()
        held = (predict(acts_test[layer]) == random_labels[test]).mean()
        print(f"{layer_names[layer]:<10}{sizes[layer]:>6}" + "".join(f"{s:>9.1%}" for s in scores)
              + f"      {fit:>6.1%} / {held:.1%}")

# --- A probe is a direction -----------------------------------------------------------
# For a yes/no property, the probe's weights define ONE direction in the layer's
# activation space. Project each image's hidden-3 activations onto it: one number each.
acts_train, acts_test = forward(trained, X[train]), forward(trained, X[test])
_, W = fit_probe(acts_train[3], properties["task"][train])
direction = W[:, 1] - W[:, 0]                          # points from "no" towards "yes"
direction /= np.linalg.norm(direction)
projection = (acts_test[3] - acts_train[3].mean(axis=0)) @ direction
print("\nHidden 3 of the trained network, projected onto the probe's 'greater than 4' direction")
print("(average over the held-out images of each digit):")
print("  digit      " + "".join(f"{d:>7}" for d in range(10)))
print("  projection " + "".join(f"{projection[digit[test] == d].mean():>7.2f}" for d in range(10)))

# --- Readable is not the same as used -------------------------------------------------
# The stamp can be read from hidden 1. Does the network use it? Flip the stamp
# pixel on every held-out image and count how many answers change.
flipped = X[test].copy()
flipped[:, 64] = 1 - flipped[:, 64]
before = forward(trained, X[test])
after = forward(trained, flipped)
changed = ((before[-1][:, 0] > 0) != (after[-1][:, 0] > 0)).mean()
stamp_h1 = probe_accuracy(acts_train[1], acts_test[1], properties["stamp"])
print(f"\nThe stamp is readable from hidden 1 with {stamp_h1:.1%} accuracy.")
print(f"Flipping the stamp on all {len(test)} held-out images changes the network's answer on {changed:.1%} of them.")
