"""
Lesson 90, Exercise 3: A cleaner steering vector from balanced examples

The lesson's steering vector is "average activation on digits 5 to 9" minus
"average activation on digits 0 to 4". Those two groups differ in more than
size: three of 5..9 are odd, but only two of 0..4. So the vector also carries
some "oddness", and steering with it damaged the odd/even answers.

Here you build a BALANCED vector that compares like with like (even high digits
against even low digits, odd against odd), and measure whether the damage shrinks.

The script runs as it is, but `balanced` is a placeholder copy of the lesson's vector.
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

# The parity direction: odd images minus even images. Steering along THIS would flip odd/even.
is_odd = Y[train][:, 1] == 1
parity_dir = hidden[is_odd].mean(axis=0) - hidden[~is_odd].mean(axis=0)


def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


# A balanced steering vector: compare like with like, so that odd/even cancels out.
# TODO 1: compute digit_mean, an array of shape (10, 32): row d is the average of `hidden`
#         over the training images of digit d (the labels are digit[train]).
# TODO 2: even_part = mean of the rows for digits 6, 8  minus  mean of the rows for 0, 2, 4
#         odd_part  = mean of the rows for digits 5, 7, 9  minus  mean of the rows for 1, 3
# TODO 3: balanced = 0.5 * even_part + 0.5 * odd_part
balanced = steer.copy()                               # placeholder: the lesson's vector again

print(f"cosine with the parity direction:  lesson's vector {cosine(steer, parity_dir):+.2f},  "
      f"balanced vector {cosine(balanced, parity_dir):+.2f}")
print(f"lengths:  lesson's vector {np.linalg.norm(steer):.2f},  balanced vector {np.linalg.norm(balanced):.2f}")

low = test[digit[test] <= 4]
print(f"\non {len(low)} held-out images of digits 0 to 4")
print("             lesson's vector                        balanced vector")
print("strength   says 'greater than 4'   odd/even right   says 'greater than 4'   odd/even right")
for strength in (0.5, 1.0, 1.5, 2.0):
    cells = ""
    for direction in (steer, balanced):
        said = forward(net, X[low], {LAYER: lambda a: a + strength * direction})[-1] > 0
        cells += f"{said[:, 0].mean():>14.1%}{(said[:, 1] == Y[low][:, 1]).mean():>20.1%}      "
    print(f"{strength:>6}   {cells.rstrip()}")
