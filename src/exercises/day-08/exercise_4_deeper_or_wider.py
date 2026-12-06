"""
Day 8, Exercise 4: Deeper or wider?

Train fully connected networks of different shapes on 8x8 images of
handwritten digits and compare them. Your job: count the weights of each
network and train it, then read the table.
"""
import warnings
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data, digits.target, test_size=0.3, random_state=0, stratify=digits.target)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)


def count_weights(hidden_layers, n_inputs=64, n_outputs=10):
    """Number of weights and biases in a fully connected network."""
    sizes = [n_inputs, *hidden_layers, n_outputs]
    # TODO: every pair of neighbouring layers with a and b neurons contributes
    # a * b weights plus b biases. Add them up over all pairs and return the total.
    return 0


def test_accuracy(hidden_layers):
    """Train a ReLU network with the given hidden layers; return test accuracy."""
    # TODO: create MLPClassifier(hidden_layer_sizes=hidden_layers, activation="relu",
    #       max_iter=300, random_state=0), fit it on the training data and
    #       return its score on the test data.
    return 0.0


print(f"{'hidden layers':<16}{'weights':>9}{'test acc':>10}")
for hidden_layers in [(8,), (8, 8, 8), (48,), (16, 16, 16)]:
    print(f"{str(hidden_layers):<16}{count_weights(hidden_layers):>9}"
          f"{test_accuracy(hidden_layers):>10.3f}")
