"""
Lesson 80 Example: Post-training quantisation in practice

Lesson 42 rounded the weights of a digit classifier to 8 bits with one scale
per matrix. This file goes further, on a network with two hidden layers:

  1. one scale per matrix  vs  one scale per output channel
  2. quantising the ACTIVATIONS too, which needs calibration data
  3. which layer is sensitive: lower one matrix at a time and measure
  4. mixed recipes, re-evaluated digit by digit

As in lesson 42, quantised values are turned back into floats before use, so
this measures the effect on accuracy and the storage needed, not speed.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

digits = load_digits()
X, y = digits.data / 16.0, digits.target
order = np.random.default_rng(0).permutation(len(X))
X_train, y_train = X[order[:1000]], y[order[:1000]]
X_test, y_test = X[order[1000:]], y[order[1000:]]

net = MLPClassifier(hidden_layer_sizes=(32, 16), learning_rate_init=0.01, max_iter=200,
                    random_state=0).fit(X_train, y_train)
weights = [w.copy() for w in net.coefs_]             # shapes (64, 32), (32, 16), (16, 10): (inputs, outputs)
biases = [b.copy() for b in net.intercepts_]
NAMES = ["layer 1 weights", "layer 2 weights", "layer 3 weights"]

# --- The two quantisers ------------------------------------------------------------------------
def quantise_weights(W, bits, per_channel=False):
    """Symmetric quantisation: integers from -levels to +levels, 0.0 stays exactly 0.
    per_channel=True gives every output unit (column of W) its own scale."""
    levels = 2 ** (bits - 1) - 1                                  # 127 for 8 bits, 7 for 4 bits
    largest = np.abs(W).max(axis=0, keepdims=True) if per_channel else np.abs(W).max()
    scale = largest / levels
    return np.round(W / scale) * scale                            # rounded, then back to floats

def quantise_activation(h, top, bits):
    """Activations after a ReLU are >= 0: map [0, top] onto the integers 0 .. 2**bits - 1.
    Anything above `top` is clipped to `top`."""
    levels = 2 ** bits - 1
    return np.round(np.clip(h, 0, top) / top * levels) / levels * top

def forward(weights, X, act_ranges=None, act_bits=(8, 8)):
    """Run the network. act_ranges = [top of hidden layer 1, top of hidden layer 2] or None."""
    h = X
    for i, (W, b) in enumerate(zip(weights, biases)):
        h = h @ W + b
        if i < 2:
            h = np.maximum(h, 0)
            if act_ranges is not None and act_bits[i] is not None:
                h = quantise_activation(h, act_ranges[i], act_bits[i])
    return h

def accuracy(weights, **kwargs):
    return float(np.mean(forward(weights, X_test, **kwargs).argmax(axis=1) == y_test))

baseline = accuracy(weights)
print(f"Network 64 -> 32 -> 16 -> 10, full precision: test accuracy {baseline:.3f}")

# --- 1. One scale per matrix, or one per output channel ----------------------------------------
ranges = np.abs(weights[0]).max(axis=0)                           # largest weight of each of 32 units
print("\n1. Weights. Largest |weight| per output unit in layer 1: "
      f"from {ranges.min():.2f} to {ranges.max():.2f}")
print("   bits   one scale per matrix   one scale per channel")
for bits in (8, 4, 3):
    per_matrix = accuracy([quantise_weights(W, bits) for W in weights])
    per_channel = accuracy([quantise_weights(W, bits, per_channel=True) for W in weights])
    print(f"   {bits:4d}   {per_matrix:20.3f}   {per_channel:21.3f}")

# --- 2. Activations: the range must come from data ----------------------------------------------
def hidden_activations(X):
    h1 = np.maximum(X @ weights[0] + biases[0], 0)
    h2 = np.maximum(h1 @ weights[1] + biases[1], 0)
    return [h1, h2]

calibration = X_train[:200]                                       # 200 ordinary images, no labels needed
acts = hidden_activations(calibration)
choices = {
    "largest value seen":             [a.max() for a in acts],
    "99th percentile":                [np.percentile(a, 99) for a in acts],
    "largest value, faint images":    [a.max() for a in hidden_activations(calibration * 0.3)],
}
print("\n2. Activations quantised (weights left alone). Range of each hidden layer from calibration:")
print("   how the range was chosen        range layer 1, 2    8 bits   4 bits   3 bits")
for name, tops in choices.items():
    row = [accuracy(weights, act_ranges=tops, act_bits=(b, b)) for b in (8, 4, 3)]
    print(f"   {name:<30}  {tops[0]:5.2f}, {tops[1]:5.2f}      " + "    ".join(f"{a:.3f}" for a in row))

# --- 3. Sensitivity: start from 4 bits everywhere, lower ONE matrix to 3 bits -------------------
def recipe(bits_per_layer):
    """Quantise each weight matrix with its own number of bits (per-channel scales)."""
    quantised = [quantise_weights(W, b, per_channel=True) for W, b in zip(weights, bits_per_layer)]
    n_weights = sum(W.size for W in weights)
    average_bits = sum(W.size * b for W, b in zip(weights, bits_per_layer)) / n_weights
    return forward(quantised, X_test).argmax(axis=1), average_bits

predictions, _ = recipe([4, 4, 4])
start = float(np.mean(predictions == y_test))
print(f"\n3. Sensitivity. All weights at 4 bits: accuracy {start:.3f}. Now lower one matrix to 3 bits:")
print("   matrix lowered     its share of all weights   average bits saved   accuracy   lost")
n_weights = sum(W.size for W in weights)
for i, name in enumerate(NAMES):
    bits = [3 if j == i else 4 for j in range(3)]
    predictions, average_bits = recipe(bits)
    acc = float(np.mean(predictions == y_test))
    print(f"   {name:<17}  {weights[i].size / n_weights:23.0%}   {4 - average_bits:18.2f}   {acc:8.3f}   "
          f"{start - acc:.3f}")
print(f"   (797 test images: a difference of 0.010 is 8 images, so read small gaps with care)")

# --- 4. Recipes compared, and a proper re-evaluation ----------------------------------------------
original = forward(weights, X_test).argmax(axis=1)
print("\n4. Weight recipes, re-evaluated against the full-precision network")
print("   bits for layers 1, 2, 3   average bits   accuracy   predictions changed   worst digit")
for bits in ([8, 8, 8], [4, 4, 4], [3, 4, 8], [3, 3, 3]):
    predictions, average_bits = recipe(bits)
    per_digit_before = np.array([np.mean(original[y_test == d] == d) for d in range(10)])
    per_digit_after = np.array([np.mean(predictions[y_test == d] == d) for d in range(10)])
    worst = int(np.argmax(per_digit_before - per_digit_after))
    print(f"   {str(bits):<24}  {average_bits:12.2f}   {np.mean(predictions == y_test):8.3f}   "
          f"{int(np.sum(predictions != original)):6d} of {len(y_test)}       "
          f"digit {worst}: {per_digit_before[worst]:.2f} -> {per_digit_after[worst]:.2f}")
print("   'worst digit' = the digit whose own accuracy fell most. The average hides it.")
