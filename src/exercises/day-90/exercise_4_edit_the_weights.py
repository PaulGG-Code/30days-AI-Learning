"""
Lesson 90, Exercise 4: From a run-time edit to a weight edit

The lesson removed a direction from the hidden layer during the forward pass.
Take the edit function away and the model is exactly as it was. Here you make
the removal permanent by writing it into the weights of the next layer, so that
an ordinary forward pass, with no edit, behaves the same way. This is the
simplest example of editing a model's weights to change its behaviour.

The script runs as it is, but the "edited" weights are placeholder copies of the originals.
"""
import numpy as np
from sklearn.datasets import load_digits

# --- The lesson's data and two-question network, in compact form --------------------
digits = load_digits()
rng = np.random.default_rng(0)
X = digits.data / 16.0
digit = digits.target
Y = np.column_stack([digit > 4, digit % 2 == 1]).astype(float)    # greater than 4? odd?
order = rng.permutation(len(digit))
train, test = order[:1200], order[1200:]
sizes = [64, 32, 16, 2]
LAYER = 1                                                         # we work on the first hidden layer


def forward(net, x, edit=None):
    """Every layer's activations. `edit` maps a layer number to a function that changes that layer."""
    acts = [x]
    for i, (W, b) in enumerate(net):
        z = acts[-1] @ W + b
        a = z if i == len(net) - 1 else np.maximum(z, 0)
        if edit and i + 1 in edit:
            a = edit[i + 1](a)
        acts.append(a)
    return acts


def train_network(x, y, steps=800, lr=0.01):
    r = np.random.default_rng(0)
    net = [[r.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)] for a, b in zip(sizes[:-1], sizes[1:])]
    m = [[np.zeros_like(p) for p in layer] for layer in net]
    v = [[np.zeros_like(p) for p in layer] for layer in net]
    r = np.random.default_rng(1)
    for step in range(1, steps + 1):
        idx = r.integers(0, len(x), 64)
        acts = forward(net, x[idx])
        delta = (1 / (1 + np.exp(-acts[-1])) - y[idx]) / len(idx)
        for i in reversed(range(len(net))):
            grads = [acts[i].T @ delta, delta.sum(axis=0)]
            if i > 0:
                delta = (delta @ net[i][0].T) * (acts[i] > 0)
            for j in range(2):
                m[i][j] = 0.9 * m[i][j] + 0.1 * grads[j]
                v[i][j] = 0.999 * v[i][j] + 0.001 * grads[j] ** 2
                net[i][j] -= lr * (m[i][j] / (1 - 0.9 ** step)) / (np.sqrt(v[i][j] / (1 - 0.999 ** step)) + 1e-8)
    return net


net = train_network(X[train], Y[train])
hidden = forward(net, X[train])[LAYER]                             # 1200 images x 32 units
is_high = Y[train][:, 0] == 1
steer = hidden[is_high].mean(axis=0) - hidden[~is_high].mean(axis=0)   # the lesson's steering vector

unit = steer / np.linalg.norm(steer)
centre = hidden.mean(axis=0)


def report(name, outputs):
    right = (outputs > 0) == Y[test]
    print(f"{name:<34} greater than 4: {right[:, 0].mean():.1%}   odd or even: {right[:, 1].mean():.1%}")


# (a) Removal at run time, as in the lesson: an edit applied during the forward pass.
remove = lambda a: a - ((a - centre) @ unit)[:, None] * unit
hooked = forward(net, X[test], {LAYER: remove})[-1]

# (b) The same removal written into the weights of the NEXT layer, which is the only
#     reader of the hidden layer. That layer computes  a @ W + b.  After removal it would see
#         a - ((a - centre) @ unit) * unit   =   a @ P + (centre @ unit) * unit,
#     where P = I - outer(unit, unit) is the projection that deletes the direction. So:
W, b = net[LAYER]
# TODO 1: build P, the 32 x 32 matrix that deletes the direction:
#         the identity, np.eye(32), minus np.outer(unit, unit).
# TODO 2: W_edited = P @ W
# TODO 3: b_edited = b + (centre @ unit) * (unit @ W)
W_edited = W.copy()                                   # placeholder
b_edited = b.copy()                                   # placeholder
edited_net = [net[0], [W_edited, b_edited], net[2]]
edited = forward(edited_net, X[test])[-1]                        # an ordinary forward pass, no edit

report("original network", forward(net, X[test])[-1])
report("direction removed at run time", hooked)
report("direction removed in the weights", edited)
print(f"\nlargest difference between the two removals: {np.abs(hooked - edited).max():.1e}")
change = W_edited - W
print(f"weights changed: {(np.abs(change) > 1e-12).sum()} of {W.size} entries of one matrix, "
      f"and the change has rank {np.linalg.matrix_rank(change)}")
print(f"size of the change relative to the matrix: {np.linalg.norm(change) / np.linalg.norm(W):.1%}")
