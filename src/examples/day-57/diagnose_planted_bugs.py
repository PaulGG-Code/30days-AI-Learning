"""
Lesson 57: plant five bugs in a small network and learn what each one looks like

The task: three rings of points in the plane, one class per ring (positions in
millimetres, so the raw numbers are in the hundreds). The network: 2 inputs ->
32 -> 32 -> 3 classes, with ReLU, trained by mini-batch gradient descent.

We train it once correctly, then five more times with ONE bug planted each
time, and run the same checks on every version:

  loss at start   should be log(3) = 1.099 for three classes
  grad check      backward pass against nudging weights (largest relative error)
  tiny batch      can it drive the loss to ~0 on just 12 examples?
  training        loss and accuracy after 600 steps, and accuracy on held-out data
  update/weight   size of one update relative to the size of the weights
  dead units      share of hidden units that output 0 for every training example
"""
import numpy as np

N_CLASSES, HIDDEN = 3, 32


def make_rings(n_per_class, rng):
    """Three noisy rings with radii 100, 200, 300 mm around the point (500, 300)."""
    labels = np.repeat(np.arange(N_CLASSES), n_per_class)
    radius = 100.0 * (labels + 1) + rng.normal(0, 18, len(labels))
    angle = rng.uniform(0, 2 * np.pi, len(labels))
    points = np.column_stack([500 + radius * np.cos(angle), 300 + radius * np.sin(angle)])
    order = rng.permutation(len(labels))
    return points[order], labels[order]


data_rng = np.random.default_rng(0)
raw_train, y_train = make_rings(200, data_rng)
raw_val, y_val = make_rings(100, data_rng)
mean, std = raw_train.mean(axis=0), raw_train.std(axis=0)


def init_params(rng):
    """Scaled initialisation (Lesson 56); the last layer starts near zero so that
    the first predictions are close to 1/3 each and the first loss is log(3)."""
    return {"W1": rng.normal(0, np.sqrt(2 / 2), (2, HIDDEN)), "b1": np.zeros(HIDDEN),
            "W2": rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, HIDDEN)), "b2": np.zeros(HIDDEN),
            "W3": rng.normal(0, 0.01, (HIDDEN, N_CLASSES)), "b3": np.zeros(N_CLASSES)}


def forward_backward(p, x, y, bug=None):
    """Returns loss, accuracy, gradients and the two hidden layers' outputs."""
    act = (lambda z: z) if bug == "no nonlinearity" else (lambda z: np.maximum(z, 0))
    h1 = act(x @ p["W1"] + p["b1"])
    h2 = act(h1 @ p["W2"] + p["b2"])
    logits = h2 @ p["W3"] + p["b3"]
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = float(-np.log(probs[rows, y] + 1e-300).mean())
    accuracy = float((probs.argmax(axis=1) == y).mean())

    d3 = probs.copy()
    d3[rows, y] -= 1
    d3 /= len(y)
    d2 = d3 @ p["W3"].T
    if bug not in ("no nonlinearity", "gradient bug"):
        d2 = d2 * (h2 > 0)             # "gradient bug": this line is forgotten
    d1 = (d2 @ p["W2"].T)
    if bug != "no nonlinearity":
        d1 = d1 * (h1 > 0)
    grads = {"W3": h2.T @ d3, "b3": d3.sum(axis=0), "W2": h1.T @ d2, "b2": d2.sum(axis=0),
             "W1": x.T @ d1, "b1": d1.sum(axis=0)}
    return loss, accuracy, grads, (h1, h2)


def gradient_check(p, x, y, bug, rng, eps=1e-5):
    """Largest relative error between backprop and finite differences, per layer."""
    grads = forward_backward(p, x, y, bug)[2]
    worst = {}
    for name in ("W1", "W2", "W3"):
        errors = []
        for _ in range(8):
            i, j = rng.integers(p[name].shape[0]), rng.integers(p[name].shape[1])
            old = p[name][i, j]
            p[name][i, j] = old + eps
            up = forward_backward(p, x, y, bug)[0]
            p[name][i, j] = old - eps
            down = forward_backward(p, x, y, bug)[0]
            p[name][i, j] = old
            numeric, analytic = (up - down) / (2 * eps), grads[name][i, j]
            errors.append(abs(numeric - analytic) / (abs(numeric) + abs(analytic) + 1e-12))
        worst[name] = max(errors)
    return worst


def sgd(p, x, y, bug, lr, steps, batch_size, rng):
    """Mini-batch gradient descent. Returns the update/weight ratio of the middle
    layer: the largest value seen in the first 20 steps."""
    ratios = []
    for _ in range(steps):
        batch = rng.choice(len(x), size=min(batch_size, len(x)), replace=False)
        grads = forward_backward(p, x[batch], y[batch], bug)[2]
        ratios.append(lr * np.linalg.norm(grads["W2"]) / np.linalg.norm(p["W2"]))
        for name in p:
            p[name] -= lr * grads[name]
    return float(np.max(ratios[:20]))


def diagnose(bug=None, lr=0.3):
    rng = np.random.default_rng(1)                   # same seed for every version
    # The data pipeline. Two of the bugs live here, not in the network.
    x_train = raw_train if bug == "inputs not scaled" else (raw_train - mean) / std
    x_val = raw_val if bug == "inputs not scaled" else (raw_val - mean) / std
    labels = rng.permutation(y_train) if bug == "labels shuffled" else y_train
    if bug == "too little data":                     # not a bug in the code at all
        x_train, labels = x_train[:15], labels[:15]
    if bug == "lr too high":
        lr = 30.0

    with np.errstate(all="ignore"):
        p = init_params(rng)
        start_loss = forward_backward(p, x_train, labels, bug)[0]
        check = gradient_check(p, x_train[:20], labels[:20], bug, rng)

        tiny = init_params(rng)                      # can it memorise 12 examples?
        sgd(tiny, x_train[:12], labels[:12], bug, lr, 1000, 12, rng)
        tiny_loss = forward_backward(tiny, x_train[:12], labels[:12], bug)[0]

        ratio = sgd(p, x_train, labels, bug, lr, 600, 64, rng)   # the real training run
        loss, train_acc, _, hidden = forward_backward(p, x_train, labels, bug)
        val_acc = forward_backward(p, x_val, y_val, bug)[1]
    dead = float(np.mean([(h <= 0).all(axis=0).mean() for h in hidden]))
    if not np.isfinite(loss):
        dead = float("nan")                          # nothing sensible to count
    return dict(start=start_loss, check=check, tiny=tiny_loss, loss=loss,
                train=train_acc, val=val_acc, ratio=ratio, dead=dead)


BUGS = [None, "labels shuffled", "no nonlinearity", "gradient bug", "lr too high",
        "inputs not scaled", "too little data"]
results = {bug: diagnose(bug) for bug in BUGS}

print(f"Expected loss at the start: log(3) = {np.log(3):.3f}\n")
print(f"{'':<20}{'loss at':>8}{'grad':>9}{'tiny':>8}{'final':>8}{'train':>7}{'val':>7}"
      f"{'update/':>10}{'dead':>7}")
print(f"{'planted bug':<20}{'start':>8}{'check':>9}{'batch':>8}{'loss':>8}{'acc':>7}{'acc':>7}"
      f"{'weight':>10}{'units':>7}")
for bug, r in results.items():
    print(f"{bug or 'none (healthy)':<20}{r['start']:>8.3f}{max(r['check'].values()):>9.0e}"
          f"{r['tiny']:>8.3f}{r['loss']:>8.3f}{r['train']:>7.2f}{r['val']:>7.2f}"
          f"{r['ratio']:>10.0e}{r['dead']:>7.0%}")



def first_failed_check(r):
    """Walk the checks in the order the lesson recommends; name the first that fails."""
    if abs(r["start"] - np.log(N_CLASSES)) > 0.1:
        return "loss at start is not log(3): look at the inputs and the output layer"
    if max(r["check"].values()) > 1e-3:
        return "gradient check: the backward pass does not match the forward pass"
    if not r["tiny"] < 0.2:
        return "cannot memorise 12 examples: model or optimiser is broken"
    if not r["loss"] < 0.5:
        return "memorises 12 examples but not the full set: look at the data and labels"
    if r["train"] - r["val"] > 0.1:
        return "fits training data, fails on new data: overfitting, not a bug"
    return "every check passes"


print("\nThe first check each version fails, taking the checks in order:")
for bug, r in results.items():
    print(f"   {bug or 'none (healthy)':<18} {first_failed_check(r)}")

print("\nThe gradient check, layer by layer, for the version that failed it:")
for bug in (None, "gradient bug"):
    row = "   ".join(f"{name} {err:.0e}" for name, err in results[bug]["check"].items())
    print(f"   {bug or 'none (healthy)':<16} {row}")
