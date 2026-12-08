"""
Lesson 87, Exercise 4: Change the task, and watch what the network keeps

In the lesson the stamp faded from layer to layer, because the task ("is the
digit greater than 4?") never needed it. Here you train a second network on a
task that cannot be done WITHOUT the stamp: the answer is "greater than 4",
but flipped whenever the image is stamped. Then you probe both networks for
the stamp, for "greater than 4" and for the flipped label, layer by layer.

The script runs as it is, but it only trains and probes network A.
"""
import numpy as np
from sklearn.datasets import load_digits

# --- The lesson's data, network and probe, in compact form --------------------------
digits = load_digits()
rng = np.random.default_rng(0)
n = len(digits.target)
stamp = rng.integers(0, 2, n)                        # the extra 65th pixel: a random corner mark
X = np.column_stack([digits.data / 16.0, stamp])
digit = digits.target
task = (digit > 4).astype(int)
order = rng.permutation(n)
train, test = order[:1200], order[1200:]
sizes = [65, 32, 16, 8, 1]
layer_names = ["input", "hidden 1", "hidden 2", "hidden 3", "output"]


def init_network(seed):
    r = np.random.default_rng(seed)
    return [[r.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)] for a, b in zip(sizes[:-1], sizes[1:])]


def forward(net, x):
    acts = [x]
    for i, (W, b) in enumerate(net):
        z = acts[-1] @ W + b
        acts.append(z if i == len(net) - 1 else np.maximum(z, 0))
    return acts


def train_network(net, x, y, steps=600, lr=0.01):
    m = [[np.zeros_like(p) for p in layer] for layer in net]
    v = [[np.zeros_like(p) for p in layer] for layer in net]
    r = np.random.default_rng(1)
    for step in range(1, steps + 1):
        idx = r.integers(0, len(x), 64)
        acts = forward(net, x[idx])
        p = 1 / (1 + np.exp(-acts[-1][:, 0]))
        delta = ((p - y[idx]) / len(idx))[:, None]
        for i in reversed(range(len(net))):
            grads = [acts[i].T @ delta, delta.sum(axis=0)]
            if i > 0:
                delta = (delta @ net[i][0].T) * (acts[i] > 0)
            for j in range(2):
                m[i][j] = 0.9 * m[i][j] + 0.1 * grads[j]
                v[i][j] = 0.999 * v[i][j] + 0.001 * grads[j] ** 2
                net[i][j] -= lr * (m[i][j] / (1 - 0.9 ** step)) / (np.sqrt(v[i][j] / (1 - 0.999 ** step)) + 1e-8)
    return net


def probe_accuracy(acts_train, acts_test, labels, steps=150, lr=1.0, l2=1e-3):
    """Fit a linear probe on the training images, return its accuracy on the held-out images."""
    mean, std = acts_train.mean(axis=0), acts_train.std(axis=0) + 1e-6
    a, a_test = (acts_train - mean) / std, (acts_test - mean) / std
    n_classes = labels.max() + 1
    W, b = np.zeros((a.shape[1], n_classes)), np.zeros(n_classes)
    onehot = np.eye(n_classes)[labels[train]]
    for _ in range(steps):
        scores = a @ W + b
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        g = (p - onehot) / len(a)
        W -= lr * (a.T @ g + l2 * W)
        b -= lr * g.sum(axis=0)
    return ((a_test @ W + b).argmax(axis=1) == labels[test]).mean()


# Network A: the lesson's task. The stamp is irrelevant to it.
net_a = train_network(init_network(0), X[train], task[train].astype(float))
guess = forward(net_a, X[test])[-1][:, 0] > 0
print(f"network A (greater than 4): accuracy on its own task {(guess == task[test]).mean():.1%}")

# TODO 1: build the new labels: `task` flipped wherever `stamp` is 1.
#         Hint: for arrays of 0s and 1s, a ^ b is 1 exactly where they differ.
# TODO 2: train network B on the new labels. Same starting weights (init_network(0)),
#         but give it steps=1500: this task is harder. Print its accuracy on its own task.
# TODO 3: extend the table below so that every row also shows network B, and add a
#         third probe for both networks: the flipped label.

print(f"\n{'':<10}{'--- network A ---':>18}")
print(f"{'layer':<10}{'stamp':>9}{'gt4':>9}")
acts_train, acts_test = forward(net_a, X[train]), forward(net_a, X[test])
for layer in range(len(sizes)):
    scores = [probe_accuracy(acts_train[layer], acts_test[layer], labels) for labels in (stamp, task)]
    print(f"{layer_names[layer]:<10}" + "".join(f"{s:>9.1%}" for s in scores))
