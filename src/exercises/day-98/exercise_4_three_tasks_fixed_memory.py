"""
Lesson 98, Exercise 4: Three tasks and a fixed memory

Extends the lesson's example. The digits are now cut into THREE tasks learned
one after another (0-2, then 3-5, then 6-9), and the replay memory has a fixed
total size that all the old digits must share. As more is learned, each old
digit's share of the memory shrinks.

The script runs as it is, with no replay at all (make_buffer is a placeholder).
"""
import numpy as np
from sklearn.datasets import load_digits

# --- The lesson's data, now cut into THREE tasks learned one after another ---------------
digits = load_digits()
X, y = digits.data / 16.0, digits.target
order = np.random.default_rng(0).permutation(len(y))
train, test = order[:1300], order[1300:]
X_train, y_train, X_test, y_test = X[train], y[train], X[test], y[test]
TASKS = [[0, 1, 2], [3, 4, 5], [6, 7, 8, 9]]
HIDDEN, LEARNING_RATE, BATCH, EPOCHS, REPLAY_PER_BATCH = 64, 0.1, 32, 20, 8


def rows_of(labels, wanted):
    return np.flatnonzero(np.isin(labels, wanted))


def new_network(seed=0):
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, np.sqrt(2 / 64), (64, HIDDEN)), "b1": np.zeros(HIDDEN),
            "W2": rng.normal(0, np.sqrt(1 / HIDDEN), (HIDDEN, 10)), "b2": np.zeros(10)}


def train_step(net, X, y):
    hidden = np.maximum(X @ net["W1"] + net["b1"], 0)
    logits = hidden @ net["W2"] + net["b2"]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    p[np.arange(len(y)), y] -= 1
    p /= len(y)
    d_hidden = (p @ net["W2"].T) * (hidden > 0)
    net["W2"] -= LEARNING_RATE * hidden.T @ p
    net["b2"] -= LEARNING_RATE * p.sum(axis=0)
    net["W1"] -= LEARNING_RATE * X.T @ d_hidden
    net["b1"] -= LEARNING_RATE * d_hidden.sum(axis=0)


def accuracy(net, task):
    rows = rows_of(y_test, task)
    hidden = np.maximum(X_test[rows] @ net["W1"] + net["b1"], 0)
    return float(np.mean((hidden @ net["W2"] + net["b2"]).argmax(axis=1) == y_test[rows]))


def make_buffer(old_digits, budget, rng):
    """Row numbers of stored training images: `budget` in total, shared equally
    among all the digits learned so far."""
    # TODO 1: each old digit may keep  budget // len(old_digits)  images. For each
    #         digit d, take that many of rng.permutation(rows_of(y_train, [d]))
    #         and join the pieces with np.concatenate.
    return None                                       # placeholder: remember nothing


def learn_in_sequence(budget):
    """Train on the three tasks in turn. Returns accuracy on each task after each stage."""
    net, rng, table, old_digits = new_network(), np.random.default_rng(1), [], []
    for task in TASKS:
        rows = rows_of(y_train, task)
        buffer = make_buffer(old_digits, budget, rng) if old_digits and budget else None
        for _ in range(EPOCHS):
            shuffled = rng.permutation(rows)
            for start in range(0, len(rows), BATCH):
                batch = shuffled[start:start + BATCH]
                # TODO 2: if there is a buffer, add REPLAY_PER_BATCH stored rows, picked
                #         at random with rng.choice(buffer, size=...), to this batch.
                train_step(net, X_train[batch], y_train[batch])
        old_digits = old_digits + task
        table.append([accuracy(net, t) for t in TASKS])
    return table


print("Three tasks learned in turn: digits 0-2, then 3-5, then 6-9. Accuracy on test images.")
# TODO 3: once replay works, try budgets of 0, 30 and 300 stored images.
for budget in (0,):
    table = learn_in_sequence(budget)
    stored = "nothing stored" if budget == 0 else f"{budget} stored images in total, shared among all old digits"
    print(f"\nMemory budget: {stored}")
    print("   after learning   task 1 (0-2)   task 2 (3-5)   task 3 (6-9)")
    for stage, row in enumerate(table):
        cells = "".join(f"{a:>15.0%}" if t <= stage else f"{'-':>15}" for t, a in enumerate(row))
        print(f"   task {stage + 1}        {cells}")
    if budget:
        print(f"   images kept per old digit: {budget // 3} while learning task 2, {budget // 6} while learning task 3")

# TODO 4: read your tables. What happens to task 1 between "after task 2" and
#         "after task 3" when the budget is 30? Why?
