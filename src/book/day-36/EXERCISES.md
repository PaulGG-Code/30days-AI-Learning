These exercises practise diagnosing a training run from its numbers and adding two of the lesson's tools, momentum and early stopping, to a network yourself.

## Exercise 1: Three runs, three diagnoses

Three people train the lesson's network and each sends you the numbers after their last epoch.

- Run A: training loss 1.183, validation loss 1.181, both still falling steadily.
- Run B: training loss 0.049, validation loss 0.803; the validation loss was 0.408 at epoch 11 and has risen since.
- Run C: training loss 1.702, validation loss 1.771, jumping up and down from epoch to epoch (the training loss was 2.30 at epoch 9 and 1.63 at epoch 10).

For each run, say whether the problem is underfitting, overfitting or something else, and name the first thing you would change. For each, also name one change that would *not* help.

<details>
<summary>Show answer</summary>

**Run A is underfitting, or more precisely under-trained.** Both losses are high and almost equal, so the network is not memorising anything; it just has not learned enough yet. Because both are still falling, the model is capable of more. First change: make optimisation faster, with a larger learning rate, momentum or Adam, or simply more epochs. (These are the numbers of the lesson's plain SGD run at learning rate 0.01; switching to momentum took it to a training loss of 0.133.) What would not help: dropout or weight decay. They hold the training loss *up*, which is the opposite of what this run needs.

**Run B is overfitting.** The training loss is near zero while the validation loss is sixteen times higher and rising. The network is fitting details of its training set, in the lesson's case wrong labels, that do not carry over. First change: early stopping, which would have kept the weights from epoch 11 at no cost. Then weight decay, dropout, or more and cleaner data. What would not help: training longer or raising the learning rate. The training loss is already as low as it can usefully go.

**Run C is neither: it is an optimisation failure.** The losses are high, as in underfitting, but they are not falling steadily; they lurch up and down. That is the signature of steps that are too large. These are the numbers of the lesson's run on unscaled pixels with learning rate 0.1. First change: scale the inputs, or lower the learning rate by a factor of ten. What would not help: a bigger network, more epochs or regularisation. The model is not too small and not too flexible; it is being thrown around.

The general order of questions: is the training loss going down smoothly? If not, fix optimisation. Is it low enough? If not, train more or enlarge the model. Only then: is the validation loss keeping up? If not, regularise.

</details>

## Exercise 2: Dropout at the wrong time

A hidden layer has 64 neurons, and for a particular image every one of them outputs 1.0. A single output neuron adds them up with all its weights equal to 0.1, so without dropout its weighted sum is 6.4. (a) With dropout 0.5 applied *without* the division by `1 - dropout`, what is the weighted sum during training, on average? (b) With the division, as in the lesson? (c) A colleague measures validation accuracy with dropout still switched on. They notice that the number changes every time they run it on the same weights and the same images, and that it is lower than expected. Explain both observations.

<details>
<summary>Show answer</summary>

(a) On average half of the 64 neurons are switched off, so about 32 remain, each contributing 1.0 × 0.1. The sum is about 3.2 during training. At evaluation time all 64 are on and the sum is 6.4. The output neuron was trained on sums around 3.2 and is then handed sums twice as large: its weights and bias are tuned for the wrong scale.

(b) With the division, each surviving neuron's output is multiplied by 1 / (1 - 0.5) = 2. About 32 neurons contribute 2.0 × 0.1 each, so the sum is 6.4 on average, the same as at evaluation time. The individual batches still vary (sometimes 28 neurons survive, sometimes 36), and that variation is the useful noise; but the *average* matches, so nothing needs adjusting when dropout is turned off.

(c) The number changes between runs because dropout is random: each run switches off a different half of the neurons, so each run is effectively testing a different, damaged copy of the network. It is lower than expected because each of those copies is working with half its hidden layer missing. Evaluation must use the whole network, with dropout off. That is what the lesson's `evaluate` does by calling `forward` without a dropout argument, and what a framework's "eval mode" does.

</details>

## Exercise 3: Add momentum

Open the "Run it" tab and pick `exercise_3_add_momentum.py` from the file list. It trains the network on the scaled digits with plain SGD and a learning rate of 0.01, which the lesson showed is too small: after 15 epochs validation accuracy is 0.792. Without changing the learning rate, replace the update with SGD with momentum (the TODO in the training loop). You are done when validation accuracy after 15 epochs is above 0.95 and the last line no longer reports a velocity of 0.0000.

<details>
<summary>Show answer</summary>

Only the two lines inside `for name in params:` change.

```python
"""
Lesson 36, Exercise 3 (solution): Add momentum
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X_rest, X_test, y_rest, y_test = train_test_split(
    digits.data / 16, digits.target, test_size=0.2, random_state=0, stratify=digits.target)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.2, random_state=0, stratify=y_rest)


def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.maximum(z1, 0)
    z2 = a1 @ params["W2"] + params["b2"]
    z2 = z2 - z2.max(axis=1, keepdims=True)
    probs = np.exp(z2) / np.exp(z2).sum(axis=1, keepdims=True)
    return probs, (X, z1, a1)


def backward(params, probs, y, cache):
    X, z1, a1 = cache
    dz2 = probs.copy()
    dz2[np.arange(len(y)), y] -= 1
    dz2 /= len(y)
    dz1 = (dz2 @ params["W2"].T) * (z1 > 0)
    return {"W1": X.T @ dz1, "b1": dz1.sum(axis=0), "W2": a1.T @ dz2, "b2": dz2.sum(axis=0)}


def evaluate(params, X, y):
    probs, _ = forward(params, X)
    return -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12)), np.mean(probs.argmax(axis=1) == y)


learning_rate = 0.01     # do not change this
beta = 0.9               # how much of the old velocity survives each step

rng = np.random.default_rng(0)
params = {"W1": rng.normal(0, np.sqrt(2 / 64), (64, 32)), "b1": np.zeros(32),
          "W2": rng.normal(0, np.sqrt(2 / 32), (32, 10)), "b2": np.zeros(10)}

# One velocity array per parameter array, same shapes, all zeros to begin with.
velocity = {name: np.zeros_like(value) for name, value in params.items()}

for epoch in range(1, 16):
    order = rng.permutation(len(X_train))
    for start in range(0, len(order), 32):
        batch = order[start:start + 32]
        probs, cache = forward(params, X_train[batch])
        grads = backward(params, probs, y_train[batch], cache)
        for name in params:
            velocity[name] = beta * velocity[name] + grads[name]   # remember past gradients
            params[name] -= learning_rate * velocity[name]          # step along the velocity
    if epoch in (1, 5, 10, 15):
        train_loss = evaluate(params, X_train, y_train)[0]
        val_loss, val_acc = evaluate(params, X_val, y_val)
        print(f"epoch {epoch:2d}   train loss {train_loss:.3f}   val loss {val_loss:.3f}   val accuracy {val_acc:.3f}")

biggest = max(np.abs(v).max() for v in velocity.values())
print(f"\nLargest entry in any velocity array: {biggest:.4f}  (0.0000 means momentum is not being used)")
```

Output:

```text
epoch  1   train loss 1.764   val loss 1.757   val accuracy 0.549
epoch  5   train loss 0.387   val loss 0.408   val accuracy 0.910
epoch 10   train loss 0.191   val loss 0.235   val accuracy 0.938
epoch 15   train loss 0.133   val loss 0.188   val accuracy 0.955

Largest entry in any velocity array: 0.3051  (0.0000 means momentum is not being used)
```

Validation accuracy after 15 epochs goes from 0.792 to 0.955 with the learning rate untouched. Compare the first epoch too: plain SGD ended it with a training loss of 2.201, momentum with 1.764. Once several batches agree on a direction, the velocity carries about ten gradients' worth of push (1 + 0.9 + 0.81 + ... approaches 10), which is why this run lands almost exactly where the lesson's plain SGD run with learning rate 0.1 did (training loss 0.136, validation accuracy 0.955).

</details>

## Exercise 4: Early stopping with patience

Open the "Run it" tab and pick `exercise_4_early_stopping.py`. This is the lesson's small noisy training set (400 images, about one label in six wrong) trained with Adam for 60 epochs. As it stands the script keeps the last weights and reports a validation accuracy of 0.816. Add early stopping to `train` (TODOs 1 to 3): remember the best weights, stop after `patience` epochs without improvement, and return the best weights. You are done when the run with patience 8 stops after 19 epochs and reports a validation accuracy of 0.906. Then do TODO 4: try patience 2, 8 and 20 and compare.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 36, Exercise 4 (solution): Early stopping with patience
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X_rest, X_test, y_rest, y_test = train_test_split(
    digits.data / 16, digits.target, test_size=0.2, random_state=0, stratify=digits.target)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.2, random_state=0, stratify=y_rest)

# The small noisy training set, built exactly as in the lesson's example.
noise_rng = np.random.default_rng(1)
X_small, y_small = X_train[:400], y_train[:400].copy()
wrong = noise_rng.random(400) < 0.2
y_small[wrong] = noise_rng.integers(0, 10, wrong.sum())


def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.maximum(z1, 0)
    z2 = a1 @ params["W2"] + params["b2"]
    z2 = z2 - z2.max(axis=1, keepdims=True)
    probs = np.exp(z2) / np.exp(z2).sum(axis=1, keepdims=True)
    return probs, (X, z1, a1)


def backward(params, probs, y, cache):
    X, z1, a1 = cache
    dz2 = probs.copy()
    dz2[np.arange(len(y)), y] -= 1
    dz2 /= len(y)
    dz1 = (dz2 @ params["W2"].T) * (z1 > 0)
    return {"W1": X.T @ dz1, "b1": dz1.sum(axis=0), "W2": a1.T @ dz2, "b2": dz2.sum(axis=0)}


def evaluate(params, X, y):
    probs, _ = forward(params, X)
    return -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12)), np.mean(probs.argmax(axis=1) == y)


def train(patience, max_epochs=60, seed=0):
    rng = np.random.default_rng(seed)
    params = {"W1": rng.normal(0, np.sqrt(2 / 64), (64, 64)), "b1": np.zeros(64),
              "W2": rng.normal(0, np.sqrt(2 / 64), (64, 10)), "b2": np.zeros(10)}
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    step = 0
    best_val_loss, best_epoch, best_params = np.inf, 0, None
    epochs_run = 0
    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(len(X_small))
        for start in range(0, len(order), 32):
            batch = order[start:start + 32]
            probs, cache = forward(params, X_small[batch])
            grads = backward(params, probs, y_small[batch], cache)
            step += 1
            for k in params:                   # Adam, as in the lesson
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                params[k] -= 0.01 * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
        epochs_run = epoch
        val_loss, _ = evaluate(params, X_val, y_val)

        if val_loss < best_val_loss:           # a new best: remember it
            best_val_loss, best_epoch = val_loss, epoch
            best_params = {k: p.copy() for k, p in params.items()}
        if epoch - best_epoch >= patience:     # no improvement for `patience` epochs
            break

    return best_params, epochs_run, best_epoch


for patience in [2, 8, 20]:
    final_params, epochs_run, best_epoch = train(patience)
    val_loss, val_acc = evaluate(final_params, X_val, y_val)
    print(f"patience {patience:2d}: ran {epochs_run} epochs, best epoch {best_epoch}, "
          f"val loss {val_loss:.3f}, val accuracy {val_acc:.3f}")
```

Output:

```text
patience  2: ran 13 epochs, best epoch 11, val loss 0.408, val accuracy 0.906
patience  8: ran 19 epochs, best epoch 11, val loss 0.408, val accuracy 0.906
patience 20: ran 31 epochs, best epoch 11, val loss 0.408, val accuracy 0.906
```

All three settings return the weights from epoch 11, where the validation loss was lowest (0.408), and validation accuracy rises from 0.816 to 0.906. Patience only changes how long the run keeps looking before giving up: 2, 8 or 20 extra epochs. Here even a patience of 2 was enough, because this validation curve falls smoothly and then rises smoothly. That is not always so. When the validation loss is bumpy, a small patience can stop at a temporary bump long before the real minimum, so a moderate value (5 to 10 epochs is common) is the safer habit; the extra epochs cost a little time and cannot make the result worse, since the best weights are already saved.

The `.copy()` matters. Without it, `best_params` would hold references to the very arrays that training keeps changing, and "the best weights" would silently become the last weights.

</details>
