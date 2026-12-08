"""
Lesson 98 Example: An open problem you can hold in your hand: catastrophic forgetting

A person who learns to recognise the digits 5-9 does not thereby forget 0-4.
A neural network trained the ordinary way does. This file shows it for real:

  1. train a small network on task A (handwritten digits 0, 1, 2, 3, 4)
  2. go on training THE SAME network on task B (digits 5-9) and watch what it
     knew about task A disappear
  3. a simple mitigation, REPLAY: keep 25 stored examples of task A and mix
     a few into every batch of task B
  4. the reference nobody can beat: train on A and B together from the start

The data is scikit-learn's 8x8 digit images. The network is 64 inputs ->
64 hidden units (ReLU) -> 10 outputs (softmax), trained by gradient descent
on mini-batches, as in lesson 35.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

# --- Data: 1797 images, split into train/test, then into task A and task B -----------
digits = load_digits()
X, y = digits.data / 16.0, digits.target                  # pixel values scaled to 0..1
order = np.random.default_rng(0).permutation(len(y))
train, test = order[:1300], order[1300:]
X_train, y_train, X_test, y_test = X[train], y[train], X[test], y[test]
in_A_train, in_A_test = y_train < 5, y_test < 5           # task A = digits 0-4, task B = 5-9
XA, yA, XB, yB = X_train[in_A_train], y_train[in_A_train], X_train[~in_A_train], y_train[~in_A_train]
XA_test, yA_test, XB_test, yB_test = X_test[in_A_test], y_test[in_A_test], X_test[~in_A_test], y_test[~in_A_test]

HIDDEN, LEARNING_RATE, BATCH, EPOCHS = 64, 0.1, 32, 20


def new_network(seed=0):
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, np.sqrt(2 / 64), (64, HIDDEN)), "b1": np.zeros(HIDDEN),
            "W2": rng.normal(0, np.sqrt(1 / HIDDEN), (HIDDEN, 10)), "b2": np.zeros(10)}


def scores(net, X):
    hidden = np.maximum(X @ net["W1"] + net["b1"], 0)
    return hidden, hidden @ net["W2"] + net["b2"]


def train_step(net, X, y):
    """One step of gradient descent on the cross-entropy loss of a mini-batch."""
    hidden, logits = scores(net, X)
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    p[np.arange(len(y)), y] -= 1                           # gradient of the loss w.r.t. the logits
    p /= len(y)
    d_hidden = (p @ net["W2"].T) * (hidden > 0)
    net["W2"] -= LEARNING_RATE * hidden.T @ p
    net["b2"] -= LEARNING_RATE * p.sum(axis=0)
    net["W1"] -= LEARNING_RATE * X.T @ d_hidden
    net["b1"] -= LEARNING_RATE * d_hidden.sum(axis=0)


def accuracy(net, X, y, allowed=None):
    """Share correct. If `allowed` is given, the network may only answer with those digits."""
    logits = scores(net, X)[1]
    if allowed is not None:
        mask = np.full(10, -np.inf)
        mask[allowed] = 0
        logits = logits + mask
    return float(np.mean(logits.argmax(axis=1) == y))


def train(net, X, y, seed, replay=None, watch=None):
    """EPOCHS passes over (X, y). `replay` = (X, y) of stored old examples, 8 of
    which are added to every batch. `watch` collects task-A accuracy after each pass."""
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        shuffled = rng.permutation(len(y))
        for start in range(0, len(y), BATCH):
            rows = shuffled[start:start + BATCH]
            xb, yb = X[rows], y[rows]
            if replay is not None:
                old = rng.integers(0, len(replay[1]), size=8)
                xb, yb = np.vstack([xb, replay[0][old]]), np.concatenate([yb, replay[1][old]])
            train_step(net, xb, yb)
        if watch is not None:
            watch.append(accuracy(net, XA_test, yA_test))
    return net


def report(label, net):
    a, b = accuracy(net, XA_test, yA_test), accuracy(net, XB_test, yB_test)
    a_told = accuracy(net, XA_test, yA_test, allowed=[0, 1, 2, 3, 4])
    print(f"   {label:<34}{a:>8.1%}{b:>10.1%}{(a + b) / 2:>10.1%}{a_told:>16.1%}")
    return a


print(f"Task A: digits 0-4 ({len(yA)} training images). Task B: digits 5-9 ({len(yB)}).")
print("\n   accuracy on test images            task A    task B   average   A, told it is 0-4")

# --- 1. Learn task A -------------------------------------------------------------------
net = train(new_network(), XA, yA, seed=1)
after_A = {k: v.copy() for k, v in net.items()}            # keep a copy to restart from
report("1. after training on A", net)

# --- 2. Then learn task B, the ordinary way --------------------------------------------
curve_plain = [accuracy(net, XA_test, yA_test)]
train(net, XB, yB, seed=2, watch=curve_plain)
forgotten = report("2. then trained on B", net)

# --- 3. The same, but with 25 stored examples of A replayed ----------------------------
rng = np.random.default_rng(3)
keep = np.concatenate([rng.permutation(np.flatnonzero(yA == d))[:5] for d in range(5)])   # 5 per digit
net = {k: v.copy() for k, v in after_A.items()}
curve_replay = [accuracy(net, XA_test, yA_test)]
train(net, XB, yB, seed=2, replay=(XA[keep], yA[keep]), watch=curve_replay)
replayed = report("3. trained on B + 25 replayed", net)

# --- 4. The reference: both tasks together from the start ------------------------------
joint = report("4. trained on A and B together", train(new_network(), X_train, y_train, seed=1))

print("\nTask-A accuracy during the training on B, pass by pass:")
print("   pass            " + "".join(f"{i:>6}" for i in (0, 1, 2, 3, 5, 10, 20)))
print("   plain           " + "".join(f"{curve_plain[i]:>6.0%}" for i in (0, 1, 2, 3, 5, 10, 20)))
print("   with replay     " + "".join(f"{curve_replay[i]:>6.0%}" for i in (0, 1, 2, 3, 5, 10, 20)))

print(f"\nReplay stored {len(keep)} of {len(yA)} task-A images ({len(keep) / len(yA):.0%}) and made every "
      f"step {8 / BATCH:.0%} larger.")
print(f"It won back {100 * (replayed - forgotten):.0f} points of accuracy on A; the gap to training on "
      f"everything together is still {100 * (joint - replayed):.0f} points.")

plt.figure(figsize=(7, 4))
plt.plot(curve_plain, marker="o", label="plain training on B")
plt.plot(curve_replay, marker="s", label="with 25 replayed examples of A")
plt.axhline(joint, color="gray", linestyle=":", label="trained on A and B together")
plt.xlabel("passes over task B"); plt.ylabel("accuracy on task A (digits 0-4)")
plt.title("Catastrophic forgetting, and what replay buys back")
plt.ylim(-0.03, 1.03); plt.legend(); plt.tight_layout(); plt.show()
