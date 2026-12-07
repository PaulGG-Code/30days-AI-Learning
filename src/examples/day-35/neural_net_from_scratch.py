"""
Lesson 35 Example: A Neural Network from Scratch, in numpy

We build a small multi-layer perceptron (64 inputs -> 32 hidden units -> 10 outputs)
with no machine learning library, and teach it to read 8x8 handwritten digits.

  1. data            5. backpropagation (the chain rule, array by array)
  2. initial weights 6. gradient check (is the backward pass correct?)
  3. forward pass    7. mini-batch training loop
  4. loss            8. accuracy on held-out digits, and a comparison with scikit-learn

Runs in the browser: only numpy, scikit-learn (for the data) and matplotlib.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

# --- 1. Data -----------------------------------------------------------------
digits = load_digits()
X = digits.data / 16.0            # 1797 images, 64 pixels each, scaled to 0..1
y = digits.target                 # the digit each image shows, 0..9
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y
)
print(f"Training images: {X_train.shape}   Test images: {X_test.shape}")


def one_hot(labels, n_classes=10):
    """Turn labels like [3, 0] into rows like [0,0,0,1,0,...], [1,0,0,...]."""
    out = np.zeros((len(labels), n_classes))
    out[np.arange(len(labels)), labels] = 1.0
    return out


# --- 2. Initial weights ------------------------------------------------------
def init_params(n_in=64, n_hidden=32, n_out=10, seed=0):
    """Small random weights, zero biases.

    Each weight matrix has shape (inputs, outputs). The scale sqrt(2 / inputs)
    ("He initialisation") keeps the signal about the same size from layer to layer
    when the activation is ReLU. All-zero weights would not work: every hidden
    unit would compute the same thing and receive the same update for ever.
    """
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)),
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out)),
        "b2": np.zeros(n_out),
    }


# --- 3. Forward pass ---------------------------------------------------------
def softmax(z):
    """Turn each row of scores into probabilities that add up to 1."""
    z = z - z.max(axis=1, keepdims=True)      # subtracting the row maximum avoids overflow
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward(params, X):
    """X has shape (N, 64). Returns probabilities (N, 10) and what backprop needs."""
    z1 = X @ params["W1"] + params["b1"]      # (N, 32) weighted sums of the hidden layer
    a1 = np.maximum(z1, 0)                    # (N, 32) ReLU: negative sums become 0
    z2 = a1 @ params["W2"] + params["b2"]     # (N, 10) one score per digit
    probs = softmax(z2)                       # (N, 10)
    return probs, (X, z1, a1)


# --- 4. Loss -----------------------------------------------------------------
def cross_entropy(probs, Y):
    """Average of -log(probability given to the correct class). Y is one-hot."""
    correct_class_prob = (probs * Y).sum(axis=1)
    return -np.mean(np.log(correct_class_prob + 1e-12))


# --- 5. Backpropagation ------------------------------------------------------
def backward(params, probs, Y, cache):
    """Gradient of the loss with respect to every parameter (same shapes as the parameters)."""
    X, z1, a1 = cache
    N = X.shape[0]
    dz2 = (probs - Y) / N                     # (N, 10) softmax + cross-entropy, averaged over the batch
    dW2 = a1.T @ dz2                          # (32, N) @ (N, 10) -> (32, 10), same shape as W2
    db2 = dz2.sum(axis=0)                     # (10,)
    da1 = dz2 @ params["W2"].T                # (N, 10) @ (10, 32) -> (N, 32): blame passed back
    dz1 = da1 * (z1 > 0)                      # ReLU passes gradient only where it was active
    dW1 = X.T @ dz1                           # (64, N) @ (N, 32) -> (64, 32), same shape as W1
    db1 = dz1.sum(axis=0)                     # (32,)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


# --- 6. Gradient check -------------------------------------------------------
# Nudge ONE weight up and down by a tiny amount, see how the loss changes, and
# compare that slope with the number backprop computed for the same weight.
params = init_params()
X_small, Y_small = X_train[:20], one_hot(y_train[:20])
probs, cache = forward(params, X_small)
grads = backward(params, probs, Y_small, cache)

print("\nGradient check (backprop vs finite differences):")
eps = 1e-5
for name, index in [("W1", (27, 3)), ("b1", (3,)), ("W2", (5, 7)), ("b2", (7,))]:
    original = params[name][index]
    params[name][index] = original + eps
    loss_plus = cross_entropy(forward(params, X_small)[0], Y_small)
    params[name][index] = original - eps
    loss_minus = cross_entropy(forward(params, X_small)[0], Y_small)
    params[name][index] = original            # put the weight back
    numeric = (loss_plus - loss_minus) / (2 * eps)
    print(f"  {name}{list(index)}: backprop {grads[name][index]:+.8f}   numeric {numeric:+.8f}")


# --- 7. Mini-batch gradient descent ------------------------------------------
def accuracy(params, X, y):
    probs, _ = forward(params, X)
    return np.mean(probs.argmax(axis=1) == y)


def train(learning_rate, epochs=30, batch_size=32, seed=0, verbose=True):
    params = init_params(seed=seed)
    rng = np.random.default_rng(seed)
    Y_train = one_hot(y_train)
    history = []                               # training loss after every epoch
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X_train))  # shuffle: a new order every epoch
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            probs, cache = forward(params, X_train[batch])
            grads = backward(params, probs, Y_train[batch], cache)
            for name in params:                # the gradient descent step
                params[name] -= learning_rate * grads[name]
        loss = cross_entropy(forward(params, X_train)[0], Y_train)
        history.append(loss)
        if verbose and (epoch <= 3 or epoch % 10 == 0):
            print(f"  epoch {epoch:2d}   training loss {loss:.4f}   "
                  f"test accuracy {accuracy(params, X_test, y_test):.3f}")
    return params, history


print("\nBefore training, the network guesses:")
print(f"  loss {cross_entropy(forward(params, X_train)[0], one_hot(y_train)):.4f} "
      f"(pure guessing among 10 classes would give {np.log(10):.4f}), "
      f"test accuracy {accuracy(params, X_test, y_test):.3f}")

print("\nTraining with learning rate 0.1:")
params, history = train(learning_rate=0.1)

# --- 8. Results --------------------------------------------------------------
print(f"\nFrom-scratch network: training accuracy {accuracy(params, X_train, y_train):.3f}, "
      f"test accuracy {accuracy(params, X_test, y_test):.3f}")

# The same idea in two lines of scikit-learn: same layer sizes, same kind of training.
sk_model = MLPClassifier(hidden_layer_sizes=(32,), solver="sgd", learning_rate_init=0.1,
                         batch_size=32, max_iter=200, random_state=0).fit(X_train, y_train)
print(f"scikit-learn MLPClassifier: test accuracy {sk_model.score(X_test, y_test):.3f} "
      f"(it chose to stop after {sk_model.n_iter_} epochs)")

# What a learning rate that is too high looks like.
print("\nThe same network with learning rate 3.0 (far too high):")
bad_params, bad_history = train(learning_rate=3.0, epochs=5, verbose=False)
print("  training loss per epoch:", "  ".join(f"{loss:.2f}" for loss in bad_history))
hidden = np.maximum(X_train @ bad_params["W1"] + bad_params["b1"], 0)
never_fire = int(np.sum(hidden.max(axis=0) == 0))
print(f"  test accuracy {accuracy(bad_params, X_test, y_test):.3f}; hidden units that "
      f"output 0 for every training image: {never_fire} of {hidden.shape[1]}")

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(history) + 1), history, label="learning rate 0.1")
plt.plot(range(1, len(bad_history) + 1), bad_history, label="learning rate 3.0")
plt.axhline(np.log(10), color="gray", linestyle=":", label="pure guessing")
plt.xlabel("Epoch")
plt.ylabel("Training loss (cross-entropy)")
plt.title("Loss curve of the from-scratch network")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
