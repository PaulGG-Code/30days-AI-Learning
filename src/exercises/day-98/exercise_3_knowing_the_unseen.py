"""
Lesson 98, Exercise 3: Does it know what it has never seen?

Another open problem from the lesson's map: a model that knows when it does
not know. The lesson's network was trained on the digits 0-4 only. Here you
show it three kinds of input: more 0-4 images, images of 5-9 (which it has
never seen and cannot possibly label correctly), and pure noise. Its only
way to express doubt is its confidence: its highest output probability.

The script trains the network and prints its accuracy; the measurements are TODO.
"""
import numpy as np
from sklearn.datasets import load_digits

# --- The lesson's data and network, in compact form -------------------------------------
digits = load_digits()
X, y = digits.data / 16.0, digits.target
order = np.random.default_rng(0).permutation(len(y))
train, test = order[:1300], order[1300:]
X_train, y_train, X_test, y_test = X[train], y[train], X[test], y[test]
XA, yA = X_train[y_train < 5], y_train[y_train < 5]                 # task A: digits 0-4
XA_test, yA_test = X_test[y_test < 5], y_test[y_test < 5]
XB_test = X_test[y_test >= 5]                                       # digits the network never saw
HIDDEN, LEARNING_RATE, BATCH, EPOCHS = 64, 0.1, 32, 20

rng = np.random.default_rng(0)
net = {"W1": rng.normal(0, np.sqrt(2 / 64), (64, HIDDEN)), "b1": np.zeros(HIDDEN),
       "W2": rng.normal(0, np.sqrt(1 / HIDDEN), (HIDDEN, 10)), "b2": np.zeros(10)}


def probabilities(X):
    """The network's ten output probabilities for each image (softmax of the scores)."""
    hidden = np.maximum(X @ net["W1"] + net["b1"], 0)
    logits = hidden @ net["W2"] + net["b2"]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return hidden, p / p.sum(axis=1, keepdims=True)


rng = np.random.default_rng(1)
for _ in range(EPOCHS):                                              # train on task A only
    shuffled = rng.permutation(len(yA))
    for start in range(0, len(yA), BATCH):
        rows = shuffled[start:start + BATCH]
        hidden, p = probabilities(XA[rows])
        p[np.arange(len(rows)), yA[rows]] -= 1
        p /= len(rows)
        d_hidden = (p @ net["W2"].T) * (hidden > 0)
        net["W2"] -= LEARNING_RATE * hidden.T @ p
        net["b2"] -= LEARNING_RATE * p.sum(axis=0)
        net["W1"] -= LEARNING_RATE * XA[rows].T @ d_hidden
        net["b1"] -= LEARNING_RATE * d_hidden.sum(axis=0)

# --- Three kinds of input ----------------------------------------------------------------
noise = np.random.default_rng(2).uniform(0, 1, size=(300, 64))       # images of nothing at all
groups = [("digits 0-4 (the kind it was trained on)", XA_test),
          ("digits 5-9 (never seen)", XB_test),
          ("random noise (not a digit)", noise)]

print("A network trained only on the digits 0-4. Its confidence = its highest output probability.")
print(f"Accuracy on test images of 0-4: {np.mean(probabilities(XA_test)[1].argmax(axis=1) == yA_test):.1%}")

# TODO 1: for each of the three groups, compute the network's confidence on every
#         image (probabilities(images)[1].max(axis=1)). Print the mean confidence
#         and the share of images answered with confidence above 0.9.

# TODO 2: what does the network answer for the 5-9 images? Count how often each
#         of the ten digits is its answer. (np.bincount needs plain integers here:
#         write np.bincount(answers.astype(int), minlength=10).)

# TODO 3: try to make it say "I do not know" by refusing to answer below a
#         confidence threshold. For thresholds 0.5, 0.7, 0.9 and 0.99 print the
#         share of real 0-4 images that would be refused, and the shares of 5-9
#         images and of noise images that would still be answered.
print("\nConfidence on the three kinds of input: not measured yet.")
