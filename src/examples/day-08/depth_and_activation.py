"""
Day 8 Example: What Depth and Activation Functions Buy You
Part 1 shows that stacking layers only helps if each layer is non-linear.
Part 2 trains networks of different depth on small images of handwritten digits.
Runs in the browser: uses only scikit-learn and numpy (no TensorFlow needed).
"""
import warnings
import numpy as np
from sklearn.datasets import make_circles, load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def train_and_score(hidden_layers, activation, X_train, X_test, y_train, y_test):
    """Train a fully connected network and return (train accuracy, test accuracy)."""
    net = MLPClassifier(hidden_layer_sizes=hidden_layers, activation=activation,
                        max_iter=300, random_state=0)
    net.fit(X_train, y_train)
    return net.score(X_train, y_train), net.score(X_test, y_test)


# ---------------------------------------------------------------
# Part 1: two rings of points, one inside the other.
# No straight line can separate them, so the network must bend space.
# ---------------------------------------------------------------
X, y = make_circles(n_samples=600, noise=0.08, factor=0.5, random_state=0)
split = train_test_split(X, y, test_size=0.3, random_state=0)

print("Part 1: inner ring vs outer ring (a problem no straight line can solve)")
print(f"{'hidden layers':<16}{'activation':<12}{'test accuracy'}")
for hidden_layers in [(16,), (16, 16), (16, 16, 16)]:
    for activation in ["identity", "relu"]:
        _, test_acc = train_and_score(hidden_layers, activation, *split)
        print(f"{str(hidden_layers):<16}{activation:<12}{test_acc:.2f}")

print("\n'identity' means no activation function: each layer is just a weighted sum.")
print("A stack of weighted sums is still one weighted sum, so depth adds nothing")
print("and the network does little better than guessing. With ReLU it can bend the boundary.")

# ---------------------------------------------------------------
# Part 2: handwritten digits, 8x8 pixels = 64 input features, 10 classes.
# ---------------------------------------------------------------
digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data, digits.target, test_size=0.3, random_state=0, stratify=digits.target)

# Scale pixel values so every feature has mean 0 and similar spread
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

print("\nPart 2: handwritten digits (64 pixels in, 10 classes out), ReLU activation")
print(f"{'hidden layers':<16}{'weights':>9}{'train acc':>11}{'test acc':>10}")
for hidden_layers in [(4,), (4, 4), (32,), (32, 32), (64, 64, 64)]:
    train_acc, test_acc = train_and_score(hidden_layers, "relu",
                                          X_train, X_test, y_train, y_test)
    # Count the weights: (inputs + 1 bias) * outputs for every pair of layers
    sizes = [64, *hidden_layers, 10]
    n_weights = sum((a + 1) * b for a, b in zip(sizes[:-1], sizes[1:]))
    print(f"{str(hidden_layers):<16}{n_weights:>9}{train_acc:>11.3f}{test_acc:>10.3f}")

print("\nA network that is too small underfits. Once it is big enough, extra layers")
print("add many weights but little test accuracy on a problem this simple: the")
print("train accuracy hits 1.000 while the test accuracy stays about the same.")
print("Depth pays off on harder data (large photos, language), especially with")
print("specialised layers such as the convolutions in today's lesson.")
