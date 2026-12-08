"""
Lesson 87, Exercise 3: A property of your own, and a control for it

The lesson probed for the digit, parity and a stamp. Here you probe the same
trained network for a new property: does the digit's shape contain a closed
loop (0, 6, 8 and 9 do)? Then you build a CONTROL: properties with the same
structure and no meaning, "is the digit in this random set of four?". If the
probe reads the meaningless sets just as well, a high score for "loop" says
nothing special about loops.

The script runs as it is, but the loop and control columns are placeholders.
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


trained = train_network(init_network(0), X[train], task[train].astype(float))
acts_train, acts_test = forward(trained, X[train]), forward(trained, X[test])

# TODO 1: build the labels for the property: 1 if the digit is 0, 6, 8 or 9, else 0.
#         Hint: np.isin(digit, [0, 6, 8, 9]).astype(int)
loop = None                                          # placeholder

# The control: five random sets of four digits. Each set defines a yes/no
# property with the same structure as "loop" and no meaning at all.
control_sets = [np.random.default_rng(k).choice(10, 4, replace=False) for k in range(5)]
print("control sets:", [sorted(int(d) for d in s) for s in control_sets])

print(f"\n{'layer':<10}{'loop':>8}{'control':>9}{'selectivity':>13}")
for layer in range(len(sizes)):
    # TODO 2: probe this layer for `loop`:
    #         probe_accuracy(acts_train[layer], acts_test[layer], loop)
    loop_acc = 0.0                                   # placeholder
    # TODO 3: for each set in control_sets, build its labels (as in TODO 1), probe
    #         this layer for them, and take the mean of the five accuracies.
    control_acc = 0.0                                # placeholder
    print(f"{layer_names[layer]:<10}{loop_acc:>8.1%}{control_acc:>9.1%}{loop_acc - control_acc:>+13.1%}")
