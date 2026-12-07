These exercises are about diagnosis: reading a row of symptoms and naming the fault, then writing the checks yourself and using them on networks with something wrong.

## Exercise 1: Three rows, three faults

Three more faulty versions of the lesson's network were run through the lesson's checks. Each has exactly one thing wrong. The healthy row is repeated for comparison; the expected loss at the start is `log(3) = 1.099`.

```text
                     loss at     grad    tiny   final  train    val   update/   dead
version                start    check   batch    loss    acc    acc    weight  units
none (healthy)         1.097    3e-06   0.001   0.020   0.99   0.99     7e-03     0%
version X              1.097    4e-06   0.945   1.058   0.33   0.33     1e-06     2%
version Y              1.097    9e-01   1.040   3.646   0.34   0.32     1e+02    77%
version Z              1.099    0e+00   1.040   1.100   0.33   0.33     0e+00   100%
```

For version Y, the gradient check was run on 20 examples, its error was 0.90 in all three layers, and the backward pass's numbers were exactly 20 times the nudged-weight numbers. For each version, name the most likely fault, say which columns told you, and say what you would change.

<details>
<summary>Show answer</summary>

**Version X: the learning rate is far too low.** The loss at the start and the gradient check are both fine, so the inputs and the backward pass are right. The tiny-batch test fails, but look at how: the loss went from 1.097 to 0.945 and the full run from 1.097 to 1.058. It is falling, very slowly. The update/weight column settles it: 1e-06, several thousand times smaller than the healthy run's 7e-03. Each step changes the weights by one part in a million. Nothing is dead (2%). The fix is a larger learning rate; this version used 0.0003 where the healthy one used 0.3.

**Version Y: the gradient is not averaged over the batch.** The gradient check fails in every layer, including the last, so the mistake is at the very start of the backward pass, before any layer. The extra clue gives it away: backprop is exactly 20 times the true gradient on a batch of 20 examples, so the code sums the per-example gradients and forgets to divide by the batch size. (A relative error of `(20 - 1) / (20 + 1) = 0.90` is what a factor of 20 produces.) Lesson 35 listed this among its four classic mistakes. In training it acts like a learning rate 64 times too high on batches of 64, and the rest of the row looks like the lesson's "lr too high" version: an update/weight ratio of 1e+02, a final loss above the starting loss, 77% of units dead. The fix is the missing `/ len(y)`. Note the order of the checks at work: without the gradient check you would have blamed the learning rate, lowered it, and left the bug in place.

**Version Z: every unit is dead from the start.** The loss at the start is exactly `log(3)`, the gradient check reports an error of zero, the update/weight ratio is zero, and 100% of units are dead. Zero error in the gradient check looks like a pass, but it is the sign of something else: both the backward pass and the nudged-weight measurement are zero, because no weight in the hidden layers affects the loss at all. All hidden units output zero for every input, so the network's output does not depend on its input and no gradient flows. Something in the initialisation pushes every unit of the first layer below zero (in this version, the first layer's biases were set to -10). The fix is in the initialisation, and no change of learning rate would help. The lesson for the procedure: a check that reports exactly zero deserves as much suspicion as one that reports a large number.

</details>

## Exercise 2: Perfect on training data, a coin flip on validation

A team trains a network to label customer reviews as positive or negative. The loss at the start is 0.69. The tiny-batch test passes. The training loss falls smoothly to 0.03 and training accuracy reaches 99%. Validation accuracy is 50.3%, on a validation set with equal numbers of positive and negative reviews. The team concludes the model is overfitting and plans to add dropout and collect more data. Why is that probably the wrong conclusion? Give two faults that would produce these numbers, and one quick experiment that tells them apart from real overfitting.

<details>
<summary>Show answer</summary>

Start with what the numbers say. A loss of 0.69 at the start is `log(2)`, correct for two classes. The tiny-batch test and the falling training loss show that the model, the gradients and the optimiser work, and that the training inputs and training labels belong together: shuffled labels could not be driven to 0.03 on a full training set without the model simply memorising it.

Now the validation score. Overfitting means the model has learned something that holds less well on new data. In the lesson's "too little data" row, a network that had memorised fifteen examples still scored 0.63 on three classes, well above the 0.33 of guessing, because some of what it memorised was true. A score of 50.3% on two balanced classes is not "worse than training". It is no information at all. A model that learned anything real about reviews should beat a coin. Exactly chance points to a fault in how validation is done, not to the model.

Two faults that produce this:

*   **Validation inputs and labels are misaligned.** For example, the reviews were shuffled or sorted and the labels were not, or the labels were loaded from a file in a different order. This is the lesson's "labels shuffled" fault, in the validation set only.
*   **Validation data goes through a different pipeline.** For example, training text is lower-cased and converted to token numbers with one vocabulary, and validation text with another, or a scaling step fitted on the training data is not applied to the validation data. The model then sees inputs unlike anything it was trained on.

The quick experiment: take a few hundred training examples, on which the model is known to score 99%, and push them through the validation code path, the same loading, preprocessing and scoring functions the validation set uses. If the score on them collapses, the validation pipeline is at fault. If it stays at 99%, the pipeline is sound, and the next step is to print twenty validation reviews beside their labels and read them. Only if both of those look right is it time to think about overfitting, and even then 50.3% would be surprising.

Adding dropout and more data would cost days and change nothing, because neither fault is in the model.

</details>

## Exercise 3: Find the bug with a gradient check

Open the "Run it" tab and pick `exercise_3_find_the_bug.py` from the file list. It is the lesson's network on the lesson's rings, with one wrong line in the backward pass. As it stands the loss at the start is right and the network reaches 0.99 accuracy, so nothing looks wrong, and the gradient check prints `nan` because it is not written yet. Write the check (TODOs 1 and 2), use it to see which weight matrices have wrong gradients, then find and fix the line (TODO 3). You are done when all three errors are below 1e-6.

<details>
<summary>Show answer</summary>

```python
import numpy as np

N_CLASSES, HIDDEN = 3, 32

# --- The lesson's data: three noisy rings, one class per ring ---------------------------
def make_rings(n_per_class, rng):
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
x_train, x_val = (raw_train - mean) / std, (raw_val - mean) / std

def init_params(rng):
    return {"W1": rng.normal(0, np.sqrt(2 / 2), (2, HIDDEN)), "b1": np.zeros(HIDDEN),
            "W2": rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, HIDDEN)), "b2": np.zeros(HIDDEN),
            "W3": rng.normal(0, 0.01, (HIDDEN, N_CLASSES)), "b3": np.zeros(N_CLASSES)}

# --- The network. One line of the backward pass is wrong. -------------------------------
def forward_backward(p, x, y):
    h1 = np.maximum(x @ p["W1"] + p["b1"], 0)
    h2 = np.maximum(h1 @ p["W2"] + p["b2"], 0)
    logits = h2 @ p["W3"] + p["b3"]
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = float(-np.log(probs[rows, y] + 1e-300).mean())
    accuracy = float((probs.argmax(axis=1) == y).mean())

    d3 = probs.copy()
    d3[rows, y] -= 1
    d3 /= len(y)
    d2 = (d3 @ p["W3"].T) * (h2 > 0)
    d1 = (d2 @ p["W2"].T) * (h1 > 0)       # fixed: the mask of layer 1 is (h1 > 0), not (h2 > 0)
    grads = {"W3": h2.T @ d3, "b3": d3.sum(axis=0), "W2": h1.T @ d2, "b2": d2.sum(axis=0),
             "W1": x.T @ d1, "b1": d1.sum(axis=0)}
    return loss, accuracy, grads

def gradient_check(p, x, y, rng, eps=1e-5, n_entries=8):
    """Largest relative error between backprop and finite differences, per weight matrix."""
    grads = forward_backward(p, x, y)[2]
    worst = {}
    for name in ("W1", "W2", "W3"):
        errors = []
        for _ in range(n_entries):
            i, j = rng.integers(p[name].shape[0]), rng.integers(p[name].shape[1])
            old = p[name][i, j]
            p[name][i, j] = old + eps
            up = forward_backward(p, x, y)[0]
            p[name][i, j] = old - eps
            down = forward_backward(p, x, y)[0]
            p[name][i, j] = old                      # put the weight back
            numeric, analytic = (up - down) / (2 * eps), grads[name][i, j]
            errors.append(abs(numeric - analytic) / (abs(numeric) + abs(analytic) + 1e-12))
        worst[name] = max(errors)
    return worst

def train(p, lr=0.3, steps=600, batch_size=64, seed=2):
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        batch = rng.choice(len(x_train), size=batch_size, replace=False)
        grads = forward_backward(p, x_train[batch], y_train[batch])[2]
        for name in p:
            p[name] -= lr * grads[name]

p = init_params(np.random.default_rng(1))
print(f"loss at start: {forward_backward(p, x_train, y_train)[0]:.3f}   (log(3) = {np.log(3):.3f})")
check = gradient_check(p, x_train[:20], y_train[:20], np.random.default_rng(3))
print("gradient check, largest relative error:  "
      + "   ".join(f"{name} {err:.0e}" for name, err in check.items()))
train(p)
loss, train_acc, _ = forward_backward(p, x_train, y_train)
print(f"after 600 steps: training loss {loss:.3f}, training accuracy {train_acc:.2f}, "
      f"validation accuracy {forward_backward(p, x_val, y_val)[1]:.2f}")
```

Output:

```text
loss at start: 1.097   (log(3) = 1.099)
gradient check, largest relative error:  W1 5e-08   W2 4e-08   W3 3e-09
after 600 steps: training loss 0.015, training accuracy 0.99, validation accuracy 0.99
```

With the check written and the bug still in place, the middle line reads `W1 1e+00   W2 4e-08   W3 3e-09`. `W3` and `W2` are right and `W1` is wrong, so the mistake is in the step from layer 2 back to layer 1. That step multiplied by `(h2 > 0)`, the mask of the wrong layer. Both hidden layers have 32 units, so the shapes fit and numpy raised no error. The correct mask is `(h1 > 0)`: the gradient passes back through the ReLU of the layer it is entering.

The important part is what did not change. The buggy network also started at a loss of 1.097 and also reached 0.99 accuracy; only its final training loss was a little worse (0.030 against 0.015). Gradient descent tolerated a wrong gradient for the first layer, because the other two layers were being trained correctly and could compensate. On a harder problem the cost would be larger and just as invisible. A gradient check is the only test in the lesson that would have found it.

</details>

## Exercise 4: Two runs stuck at the same loss

Open the "Run it" tab and pick `exercise_4_monitor_training.py` from the file list. It extends the lesson's example by printing the monitors during training instead of once at the end. Three runs are trained: a healthy one, and runs A and B, which both stay near the starting loss of 1.099. As it stands the two monitors return 0, so the tables show only the loss. Write `update_ratio` (TODO 1) and `dead_share` (TODO 2), then use the tables to decide which run has a learning rate that is far too low and which has dead units (TODO 3). You are done when the healthy run shows update/weight ratios around 1e-03 to 1e-02 after the first step and no dead units, and runs A and B show clearly different patterns from each other.

<details>
<summary>Show answer</summary>

```python
import numpy as np

N_CLASSES, HIDDEN = 3, 32

# --- The lesson's data: three noisy rings, one class per ring ---------------------------
def make_rings(n_per_class, rng):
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
x_train, x_val = (raw_train - mean) / std, (raw_val - mean) / std

def init_params(rng):
    return {"W1": rng.normal(0, np.sqrt(2 / 2), (2, HIDDEN)), "b1": np.zeros(HIDDEN),
            "W2": rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, HIDDEN)), "b2": np.zeros(HIDDEN),
            "W3": rng.normal(0, 0.01, (HIDDEN, N_CLASSES)), "b3": np.zeros(N_CLASSES)}

def forward_backward(p, x, y):
    h1 = np.maximum(x @ p["W1"] + p["b1"], 0)
    h2 = np.maximum(h1 @ p["W2"] + p["b2"], 0)
    logits = h2 @ p["W3"] + p["b3"]
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = float(-np.log(probs[rows, y] + 1e-300).mean())
    d3 = probs.copy()
    d3[rows, y] -= 1
    d3 /= len(y)
    d2 = (d3 @ p["W3"].T) * (h2 > 0)
    d1 = (d2 @ p["W2"].T) * (h1 > 0)
    grads = {"W3": h2.T @ d3, "b3": d3.sum(axis=0), "W2": h1.T @ d2, "b2": d2.sum(axis=0),
             "W1": x.T @ d1, "b1": d1.sum(axis=0)}
    return loss, grads, (h1, h2)

# --- Your part: two monitors ----------------------------------------------------------------
def update_ratio(p, grads, lr, name):
    """Size of the update to one weight matrix, relative to the size of the matrix."""
    return float(lr * np.linalg.norm(grads[name]) / np.linalg.norm(p[name]))

def dead_share(h):
    """Share of the units in one hidden layer that output 0 for EVERY example."""
    return float((h <= 0).all(axis=0).mean())

# --- Three runs. Two of them are stuck, for different reasons. ---------------------------
RUNS = {"healthy": dict(lr=0.3, first_bias=0.0),
        "run A": dict(lr=0.0003, first_bias=0.0),
        "run B": dict(lr=0.3, first_bias=-10.0)}

for run_name, setting in RUNS.items():
    p = init_params(np.random.default_rng(1))
    p["b1"] += setting["first_bias"]
    rng = np.random.default_rng(2)
    print(f"{run_name}")
    print(f"   {'step':>5}{'loss':>8}{'update/weight W1':>19}{'W2':>9}{'W3':>9}{'dead L1':>10}{'dead L2':>9}")
    for step in range(601):
        batch = rng.choice(len(x_train), size=64, replace=False)
        loss, grads, _ = forward_backward(p, x_train[batch], y_train[batch])
        if step % 200 == 0:
            full_loss, _, (h1, h2) = forward_backward(p, x_train, y_train)
            ratios = [update_ratio(p, grads, setting["lr"], name) for name in ("W1", "W2", "W3")]
            print(f"   {step:>5}{full_loss:>8.3f}{ratios[0]:>19.0e}{ratios[1]:>9.0e}{ratios[2]:>9.0e}"
                  f"{dead_share(h1):>10.0%}{dead_share(h2):>9.0%}")
        for name in p:
            p[name] -= setting["lr"] * grads[name]
    print()
```

Output:

```text
healthy
    step    loss   update/weight W1       W2       W3   dead L1  dead L2
       0   1.097              4e-04    1e-03    2e+00        0%       3%
     200   0.075              4e-03    5e-03    1e-02        0%       0%
     400   0.040              2e-02    2e-02    3e-02        0%       0%
     600   0.015              2e-03    2e-03    2e-03        0%       0%

run A
    step    loss   update/weight W1       W2       W3   dead L1  dead L2
       0   1.097              4e-07    1e-06    2e-03        0%       3%
     200   1.080              7e-07    2e-06    3e-03        0%       3%
     400   1.067              7e-07    2e-06    2e-03        0%       3%
     600   1.059              8e-07    2e-06    1e-03        0%       3%

run B
    step    loss   update/weight W1       W2       W3   dead L1  dead L2
       0   1.099              0e+00    0e+00    0e+00      100%     100%
     200   1.099              0e+00    0e+00    0e+00      100%     100%
     400   1.099              0e+00    0e+00    0e+00      100%     100%
     600   1.100              0e+00    0e+00    0e+00      100%     100%
```

Judged by the loss column alone, runs A and B are the same failure: both sit near 1.1 for 600 steps. The monitors separate them at step 0, before any training time is spent.

**Run A has a learning rate far too low.** Its units are alive (0% and 3% dead) and its gradients are fine, but each step changes `W1` and `W2` by about one part in a million, thousands of times less than the healthy run once it is under way. The loss is falling, from 1.097 to 1.059, at a rate that would need hundreds of thousands of steps. The fix is a larger learning rate.

**Run B has dead units.** All units in both hidden layers output zero for every example from the first step, so every update is exactly zero and the loss never moves. The first layer's biases were set to -10, which pushes every unit below zero for inputs of ordinary size. No learning rate can fix this, because zero times any learning rate is zero. The fix is the initialisation.

One detail in the healthy table: the ratio for `W3` at step 0 is 2e+00, which looks alarming. `W3` starts very close to zero (so that the first loss is `log(3)`), and any update is large compared with almost nothing. By step 200 it is 1e-02. A ratio is only as meaningful as its denominator; read it after the first few steps.

</details>
