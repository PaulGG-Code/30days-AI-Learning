"""
Lesson 90: Steering a network by adding a direction to its activations (numpy only)

One small network answers TWO yes/no questions about a handwritten digit:

    output 0:  is the digit greater than 4?
    output 1:  is the digit odd?

We then change its behaviour WITHOUT touching its weights:

1. Build a steering vector: the average hidden-layer activation on images that are
   greater than 4, minus the average on images that are not.
2. Add that vector, times a strength, to the hidden layer during the forward pass,
   on images of 0 to 4. Measure how many now get the answer "greater than 4"
   (the effect we want) and how many still get odd/even right (the damage).
3. Control: do the same with a random direction of the same length.
4. Remove the direction instead of adding it, and check what is and is not erased:
   with a new linear probe, and with a small new network trained to read the layer.
"""
import numpy as np
from sklearn.datasets import load_digits

# --- Data and network ---------------------------------------------------------------
digits = load_digits()
rng = np.random.default_rng(0)
X = digits.data / 16.0
digit = digits.target
Y = np.column_stack([digit > 4, digit % 2 == 1]).astype(float)    # two labels per image
order = rng.permutation(len(digit))
train, test = order[:1200], order[1200:]
sizes = [64, 32, 16, 2]                    # the steering happens at the first hidden layer (32 units)
LAYER = 1


def init_network(seed, layer_sizes=sizes):
    r = np.random.default_rng(seed)
    return [[r.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)] for a, b in zip(layer_sizes[:-1], layer_sizes[1:])]


def forward(net, x, edit=None):
    """Returns every layer's activations. `edit` maps a layer number to a function
    that changes that layer's activations before the next layer reads them."""
    acts = [x]
    for i, (W, b) in enumerate(net):
        z = acts[-1] @ W + b
        a = z if i == len(net) - 1 else np.maximum(z, 0)
        if edit and i + 1 in edit:
            a = edit[i + 1](a)
        acts.append(a)
    return acts


def train_network(net, x, y, steps=800, lr=0.01):
    """Mini-batch Adam on the two yes/no outputs (a sigmoid and cross-entropy for each)."""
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


net = train_network(init_network(0), X[train], Y[train])
answers = forward(net, X[test])[-1] > 0                        # a positive logit means "yes"
print(f"Accuracy on held-out images:  greater than 4: {(answers[:, 0] == Y[test][:, 0]).mean():.1%}"
      f"   odd or even: {(answers[:, 1] == Y[test][:, 1]).mean():.1%}")

# --- 1. The steering vector: a difference of two means --------------------------------
hidden = forward(net, X[train])[LAYER]                           # 1200 images x 32 units
is_high = Y[train][:, 0] == 1
steer = hidden[is_high].mean(axis=0) - hidden[~is_high].mean(axis=0)
random_dir = np.random.default_rng(3).normal(size=steer.shape)
random_dir *= np.linalg.norm(steer) / np.linalg.norm(random_dir)   # control: same length, random direction
print(f"\n1. Steering vector: length {np.linalg.norm(steer):.2f}. "
      f"A typical activation vector in this layer has length {np.linalg.norm(hidden, axis=1).mean():.2f}.")

# --- 2 and 3. Add it with increasing strength, next to the random control -------------
low = test[digit[test] <= 4]                                     # held-out images of 0, 1, 2, 3, 4


def steered_answers(images, direction, strength):
    out = forward(net, images, {LAYER: lambda a: a + strength * direction})[-1]
    return out > 0


print(f"\n2. Adding the vector to the hidden layer, on {len(low)} held-out images of digits 0 to 4")
print("              steering vector                      random direction, same length")
print("   strength   says 'greater than 4'   odd/even right   says 'greater than 4'   odd/even right")
for strength in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0):
    cells = ""
    for direction in (steer, random_dir):
        said = steered_answers(X[low], direction, strength)
        cells += f"{said[:, 0].mean():>14.1%}{(said[:, 1] == Y[low][:, 1]).mean():>20.1%}      "
    print(f"   {strength:>5}  {cells.rstrip()}")

said = steered_answers(X[low], steer, 0.5)
print("\n   At strength 0.5, share of each digit's images that now get 'greater than 4':")
print("   " + "   ".join(f"digit {d}: {said[digit[low] == d, 0].mean():.0%}" for d in range(5)))

high = test[digit[test] > 4]
said = steered_answers(X[high], steer, -1.0)
print(f"   The other way (strength -1.0 on digits 5 to 9): {said[:, 0].mean():.1%} still say 'greater than 4', "
      f"odd/even right {(said[:, 1] == Y[high][:, 1]).mean():.1%}")

# --- 4. Removing the direction ---------------------------------------------------------
unit = steer / np.linalg.norm(steer)
centre = hidden.mean(axis=0)


def remove(direction):
    """Give every input the SAME position along `direction` (the average one)."""
    return lambda a: a - ((a - centre) @ direction)[:, None] * direction


def least_squares_probe(acts_train, labels_train, acts_test, labels_test):
    """A linear probe fitted in one step: least squares to targets of -1 and +1."""
    with_bias = lambda a: np.column_stack([a, np.ones(len(a))])
    w = np.linalg.lstsq(with_bias(acts_train), 2 * labels_train - 1, rcond=None)[0]
    return ((with_bias(acts_test) @ w > 0) == labels_test).mean()


print("\n3. Removing a direction from the hidden layer (all held-out images)")
print("                                  the network's own answers       can 'greater than 4' still be read from the layer?")
print("                                  greater than 4   odd or even    by a new linear probe   by a new small network")
for label, direction in (("nothing removed", None), ("steering direction removed", unit),
                         ("random direction removed", random_dir / np.linalg.norm(random_dir))):
    edit = {LAYER: remove(direction)} if direction is not None else None
    acts_train, acts_test = forward(net, X[train], edit), forward(net, X[test], edit)
    right = (acts_test[-1] > 0) == Y[test]
    probe = least_squares_probe(acts_train[LAYER], Y[train][:, 0], acts_test[LAYER], Y[test][:, 0])
    reader = train_network(init_network(5, [32, 16, 2]), acts_train[LAYER], Y[train], steps=300)   # 32 -> 16 -> 2
    reads = ((forward(reader, acts_test[LAYER])[-1][:, 0] > 0) == Y[test][:, 0]).mean()
    print(f"   {label:<28}{right[:, 0].mean():>12.1%}{right[:, 1].mean():>15.1%}{probe:>20.1%}{reads:>24.1%}")

# --- 5. The same direction as a monitor -------------------------------------------------
# Reading instead of writing: project the hidden layer onto the direction and compare with a threshold.
projection = (forward(net, X[test])[LAYER] - centre) @ unit
threshold = ((hidden[is_high] - centre) @ unit).mean() / 2 + ((hidden[~is_high] - centre) @ unit).mean() / 2
print(f"\n4. As a monitor: 'projection above the threshold' agrees with the true label on "
      f"{((projection > threshold) == Y[test][:, 0]).mean():.1%} of held-out images")
