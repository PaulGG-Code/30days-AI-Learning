"""
Lesson 42 Example 2: Quantisation, storing weights in 8 bits instead of 32

A trained network's weights are usually stored as 32-bit floating-point numbers.
Quantisation stores each weight as a small integer instead, plus two numbers per
matrix (a scale and a zero-point) that say how to turn the integers back into weights.

  1. the idea on six numbers you can check by hand
  2. a real (small) network: train it, quantise its weight matrices, measure
     the memory saved and the accuracy lost
  3. how far can we push it? 8, 6, 4, 3 and 2 bits
"""
import warnings

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)
np.set_printoptions(precision=3, suppress=True)


def quantise(weights, bits=8):
    """Affine quantisation: map the range [min, max] onto the integers 0 .. 2**bits - 1."""
    levels = 2 ** bits - 1                                   # 255 for 8 bits
    scale = (weights.max() - weights.min()) / levels         # width of one integer step
    zero_point = np.round(-weights.min() / scale)            # the integer that stands for 0.0
    codes = np.clip(np.round(weights / scale) + zero_point, 0, levels).astype(np.uint8)
    return codes, scale, zero_point


def dequantise(codes, scale, zero_point):
    """Turn the integer codes back into (approximate) weights."""
    return ((codes.astype(np.float32) - zero_point) * scale).astype(np.float32)


# --- 1. The idea on six numbers ---------------------------------------------------------
w = np.array([-0.62, -0.20, 0.0, 0.05, 0.31, 0.90], dtype=np.float32)
codes, scale, zero_point = quantise(w, bits=8)
restored = dequantise(codes, scale, zero_point)
print("1. Six weights, quantised to 8 bits")
print(f"   original weights : {w}")
print(f"   scale = (max - min) / 255 = {scale:.5f}    zero-point = {int(zero_point)}")
print(f"   stored integers  : {codes}")
print(f"   restored weights : {restored}")
print(f"   largest error    : {np.abs(restored - w).max():.5f}  (rounding moves a weight by about "
      f"half a step at most: {scale / 2:.5f})")

# --- 2. A real small network ---------------------------------------------------------------
X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=200, random_state=0).fit(X_train, y_train)

# Take the weights out of scikit-learn as 32-bit floats: one matrix per layer.
W1, W2 = [m.T.astype(np.float32) for m in model.coefs_]         # (32, 64) and (10, 32)
b1, b2 = [b.astype(np.float32) for b in model.intercepts_]      # biases: few, left as they are


def accuracy(W1, W2):
    """The network's forward pass by hand, so we can swap in any weights we like."""
    hidden = np.maximum(0, X_test @ W1.T + b1)       # ReLU hidden layer
    logits = hidden @ W2.T + b2
    return (logits.argmax(axis=1) == y_test).mean()


print("\n2. A digit classifier: 64 pixels -> 32 hidden units -> 10 digits")
print(f"   weights in the two matrices: {W1.size} + {W2.size} = {W1.size + W2.size}")
print(f"   accuracy with the original 32-bit weights: {accuracy(W1, W2):.4f} "
      f"(scikit-learn itself reports {model.score(X_test, y_test):.4f})")

q1, q2 = quantise(W1), quantise(W2)
W1_8bit, W2_8bit = dequantise(*q1), dequantise(*q2)
bytes_float = W1.nbytes + W2.nbytes
bytes_8bit = q1[0].nbytes + q2[0].nbytes + 2 * 8           # the codes + a scale and zero-point per matrix
print(f"   memory, 32-bit floats : {bytes_float} bytes")
print(f"   memory, 8-bit integers: {bytes_8bit} bytes  ({bytes_float / bytes_8bit:.1f} times smaller)")
print(f"   largest change to any weight: {max(np.abs(W1_8bit - W1).max(), np.abs(W2_8bit - W2).max()):.4f} "
      f"(the weights range from {min(W1.min(), W2.min()):.2f} to {max(W1.max(), W2.max()):.2f})")
print(f"   accuracy with 8-bit weights: {accuracy(W1_8bit, W2_8bit):.4f}")
changed = (np.maximum(0, X_test @ W1_8bit.T + b1) @ W2_8bit.T + b2).argmax(axis=1) != model.predict(X_test)
print(f"   test images whose predicted digit changed: {int(changed.sum())} of {len(y_test)}")

# --- 3. Fewer bits ---------------------------------------------------------------------------
print("\n3. How low can we go with this simple scheme?")
print("   bits   levels   size if packed   accuracy")
bit_widths, accuracies = (8, 6, 4, 3, 2), []
for bits in bit_widths:
    W1_q = dequantise(*quantise(W1, bits))
    W2_q = dequantise(*quantise(W2, bits))
    accuracies.append(accuracy(W1_q, W2_q))
    packed_bytes = (W1.size + W2.size) * bits / 8
    print(f"   {bits:>4}   {2 ** bits:>6}   {packed_bytes:>8.0f} bytes   {accuracies[-1]:.4f}")
print("   8 bits cost nothing here. Around 4 bits the errors start to show, and at 2 bits")
print("   (four possible values per weight) this simple method breaks down.")

# --- Figure: the weights and the values 3 bits can represent ----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].hist(W1.ravel(), bins=60, color="tab:blue")
codes3, scale3, zero3 = quantise(W1, 3)
for level in range(2 ** 3):
    axes[0].axvline((level - zero3) * scale3, color="tab:red", linewidth=1)
axes[0].set_title("First-layer weights (blue) and the 8 values\n3 bits can store (red lines)")
axes[0].set_xlabel("weight value")
axes[1].bar([str(b) for b in bit_widths], accuracies, color="tab:green")
axes[1].axhline(accuracy(W1, W2), color="gray", linestyle="--", label="32-bit accuracy")
axes[1].set_ylim(0.5, 1.0)
axes[1].set_xlabel("bits per weight")
axes[1].set_ylabel("test accuracy")
axes[1].set_title("Accuracy after quantisation")
axes[1].legend(loc="lower left")
plt.tight_layout()
plt.show()
