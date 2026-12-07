"""
Lesson 36 Example: Training Well

Lesson 35's network (64 -> hidden -> 10, numpy only), rebuilt compactly with the
tools that make training work in practice:

  Part 1  input scaling, the learning rate, SGD vs momentum vs Adam, a schedule
  Part 2  overfitting on a small, noisy training set, and three cures:
          early stopping, weight decay (L2) and dropout

Every experiment is one call to train() with different switches.
Runs in the browser: only numpy, scikit-learn (for the data) and matplotlib.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# --- Data: training set (to learn), validation set (to decide), test set (final exam)
digits = load_digits()
X_rest, X_test, y_rest, y_test = train_test_split(
    digits.data, digits.target, test_size=0.2, random_state=0, stratify=digits.target)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.2, random_state=0, stratify=y_rest)
print(f"train {len(X_train)}, validation {len(X_val)}, test {len(X_test)} images; "
      f"raw pixel values run from {X_train.min():.0f} to {X_train.max():.0f}")


def forward(params, X, dropout=0.0, rng=None):
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.maximum(z1, 0)
    mask = None
    if dropout > 0:
        # TRAINING ONLY: switch each hidden unit off with probability `dropout`, and
        # scale the survivors up so the layer's average output stays the same.
        mask = (rng.random(a1.shape) >= dropout) / (1 - dropout)
        a1 = a1 * mask
    z2 = a1 @ params["W2"] + params["b2"]
    z2 = z2 - z2.max(axis=1, keepdims=True)
    probs = np.exp(z2) / np.exp(z2).sum(axis=1, keepdims=True)
    return probs, (X, z1, a1, mask)


def backward(params, probs, y, cache, weight_decay=0.0):
    X, z1, a1, mask = cache
    dz2 = probs.copy()
    dz2[np.arange(len(y)), y] -= 1            # probs - one_hot(y)
    dz2 /= len(y)
    da1 = dz2 @ params["W2"].T
    if mask is not None:
        da1 = da1 * mask                       # dropped units get no gradient
    dz1 = da1 * (z1 > 0)
    # Weight decay (L2): the extra term pulls every weight a little towards zero.
    return {"W1": X.T @ dz1 + weight_decay * params["W1"], "b1": dz1.sum(axis=0),
            "W2": a1.T @ dz2 + weight_decay * params["W2"], "b2": dz2.sum(axis=0)}


def evaluate(params, X, y):
    """Loss and accuracy in EVALUATION mode: no dropout, every unit switched on."""
    probs, _ = forward(params, X)
    return -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12)), np.mean(probs.argmax(axis=1) == y)


def train(X_tr, y_tr, X_va, y_va, optimiser="sgd", lr=0.1, epochs=15, hidden=32,
          weight_decay=0.0, dropout=0.0, cosine=False, patience=None, seed=0):
    rng = np.random.default_rng(seed)
    params = {"W1": rng.normal(0, np.sqrt(2 / 64), (64, hidden)), "b1": np.zeros(hidden),
              "W2": rng.normal(0, np.sqrt(2 / hidden), (hidden, 10)), "b2": np.zeros(10)}
    m = {k: np.zeros_like(v) for k, v in params.items()}   # running average of gradients
    v = {k: np.zeros_like(v) for k, v in params.items()}   # running average of squared gradients
    run = {"train_loss": [], "val_loss": [], "val_acc": [], "best_epoch": 0}
    best_val, step = np.inf, 0
    for epoch in range(epochs):
        # Schedule: optionally shrink the learning rate smoothly towards 0 (half a cosine wave).
        lr_now = lr * 0.5 * (1 + np.cos(np.pi * epoch / epochs)) if cosine else lr
        order = rng.permutation(len(X_tr))
        for start in range(0, len(order), 32):
            batch = order[start:start + 32]
            probs, cache = forward(params, X_tr[batch], dropout, rng)
            grads = backward(params, probs, y_tr[batch], cache, weight_decay)
            step += 1
            for k in params:
                if optimiser == "sgd":         # plain step downhill
                    params[k] -= lr_now * grads[k]
                elif optimiser == "momentum":  # keep a velocity: past gradients still push
                    m[k] = 0.9 * m[k] + grads[k]
                    params[k] -= lr_now * m[k]
                elif optimiser == "adam":      # momentum + a separate step size per parameter
                    m[k] = 0.9 * m[k] + 0.1 * grads[k]
                    v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                    m_hat = m[k] / (1 - 0.9 ** step)       # correct the averages' slow start
                    v_hat = v[k] / (1 - 0.999 ** step)
                    params[k] -= lr_now * m_hat / (np.sqrt(v_hat) + 1e-8)
        run["train_loss"].append(evaluate(params, X_tr, y_tr)[0])
        val_loss, val_acc = evaluate(params, X_va, y_va)
        run["val_loss"].append(val_loss)
        run["val_acc"].append(val_acc)
        if val_loss < best_val:                # remember the best weights seen so far
            best_val, run["best_epoch"] = val_loss, epoch + 1
            run["best_params"] = {k: p.copy() for k, p in params.items()}
        if patience and epoch + 1 - run["best_epoch"] >= patience:
            break                              # early stopping: no improvement for `patience` epochs
    run["params"] = run["best_params"] if patience else params
    return run


def summary(run):
    return (f"train loss {run['train_loss'][-1]:.3f}   val loss {run['val_loss'][-1]:.3f}   "
            f"val accuracy {run['val_acc'][-1]:.3f}")


# ============================ Part 1: making the loss go down ==================
Xs_train, Xs_val, Xs_test = X_train / 16, X_val / 16, X_test / 16   # pixels scaled to 0..1

print("\n1. Input scaling (SGD, learning rate 0.1, 15 epochs)")
print("   raw pixels 0..16 :", summary(train(X_train, y_train, X_val, y_val)))
sgd_01 = train(Xs_train, y_train, Xs_val, y_val)
print("   scaled to 0..1   :", summary(sgd_01))

print("\n2. Learning rate (SGD on scaled inputs, 15 epochs)")
for lr in [0.001, 0.01, 0.1, 1.0]:
    run = sgd_01 if lr == 0.1 else train(Xs_train, y_train, Xs_val, y_val, lr=lr)
    print(f"   lr {lr:<5} : {summary(run)}")

print("\n3. Optimisers, all with the SAME learning rate 0.01")
optimiser_runs = {}
for name in ["sgd", "momentum", "adam"]:
    optimiser_runs[name] = train(Xs_train, y_train, Xs_val, y_val, optimiser=name, lr=0.01)
    losses = optimiser_runs[name]["train_loss"]
    print(f"   {name:<8} : train loss after epoch 1: {losses[0]:.3f}, epoch 5: {losses[4]:.3f}, "
          f"epoch 15: {losses[-1]:.3f}   val accuracy {optimiser_runs[name]['val_acc'][-1]:.3f}")

print("\n4. A schedule: SGD starting at lr 1.0, constant vs cosine decay")
for label, cosine in [("constant", False), ("cosine", True)]:
    run = train(Xs_train, y_train, Xs_val, y_val, lr=1.0, cosine=cosine)
    print(f"   {label:<8} : {summary(run)}   "
          f"val loss over the last 5 epochs: {min(run['val_loss'][-5:]):.3f} to {max(run['val_loss'][-5:]):.3f}")

# ============================ Part 2: not fooling ourselves ====================
# A harder, more realistic situation: only 400 training images, and about one
# label in six is wrong. A network can memorise wrong labels, which hurts it.
rng = np.random.default_rng(1)
X_small, y_small = Xs_train[:400], y_train[:400].copy()
wrong = rng.random(400) < 0.2
y_small[wrong] = rng.integers(0, 10, wrong.sum())
print(f"\n5. Small noisy training set: 400 images, {np.mean(y_small != y_train[:400]):.0%} with a wrong label")

settings = {
    "no regularisation": dict(),
    "early stopping": dict(patience=8),
    "weight decay 0.01": dict(weight_decay=0.01),
    "dropout 0.5": dict(dropout=0.5),
    "dropout + weight decay": dict(dropout=0.5, weight_decay=0.01),
}
runs = {}
print(f"   {'setting':<24}{'epochs':>6}{'train loss':>12}{'val loss':>10}{'val acc':>9}")
for name, options in settings.items():
    run = train(X_small, y_small, Xs_val, y_val, optimiser="adam", lr=0.01,
                epochs=60, hidden=64, **options)
    runs[name] = run
    val_loss, val_acc = evaluate(run["params"], Xs_val, y_val)
    train_loss = evaluate(run["params"], X_small, y_small)[0]
    print(f"   {name:<24}{len(run['val_loss']):>6}{train_loss:>12.3f}{val_loss:>10.3f}{val_acc:>9.3f}")

plain = runs["no regularisation"]
print(f"\n   Without regularisation the validation loss was lowest at epoch {plain['best_epoch']} "
      f"({min(plain['val_loss']):.3f}) and then rose to {plain['val_loss'][-1]:.3f},")
print(f"   while the training loss kept falling to {plain['train_loss'][-1]:.3f}: the network was memorising.")

# The validation set made the choice; the test set is opened once, for the chosen setting.
chosen = max(runs, key=lambda name: evaluate(runs[name]["params"], Xs_val, y_val)[1])
print(f"\n6. Chosen on validation accuracy: {chosen}")
print(f"   test accuracy of that model:        {evaluate(runs[chosen]['params'], Xs_test, y_test)[1]:.3f}")
print(f"   (for comparison, no regularisation: {evaluate(plain['params'], Xs_test, y_test)[1]:.3f})")

# --- Figures ---------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for name, run in optimiser_runs.items():
    axes[0].plot(range(1, 16), run["train_loss"], marker="o", markersize=3, label=name)
axes[0].set_title("Same learning rate (0.01), three optimisers")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Training loss")
axes[0].set_yscale("log")
axes[0].legend()

epochs = range(1, 61)
axes[1].plot(epochs, plain["train_loss"], label="train, no regularisation")
axes[1].plot(epochs, plain["val_loss"], label="validation, no regularisation")
axes[1].plot(epochs, runs["dropout + weight decay"]["val_loss"], linestyle="--",
             label="validation, dropout + weight decay")
axes[1].axvline(plain["best_epoch"], color="gray", linestyle=":", label="best epoch (early stopping)")
axes[1].set_title("Small noisy training set: reading the curves")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
for ax in axes:
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
