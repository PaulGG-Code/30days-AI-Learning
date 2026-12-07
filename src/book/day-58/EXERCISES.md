These exercises practise judging results: deciding from a handful of numbers whether an improvement is real, spotting what is wrong with an experiment's design, and then running a fair comparison and a confirmed search yourself.

## Exercise 1: "Our method improves accuracy by 2.5 points"

A team reports that their new training method improves accuracy by 2.5 points. When asked, they share every run. Baseline, five seeds: 81.2, 80.1, 82.0, 80.6, 81.1. New method, five seeds: 81.9, 80.8, 82.6, 81.0, 82.2. (a) Where does "2.5 points" come from? (b) Compute the two means and the difference. (c) The sample standard deviations are 0.71 and 0.77. Compute the standard error of the difference and say what you conclude. (d) Roughly how many seeds per side would it take to settle the question, if the true difference is what they measured?

<details>
<summary>Show answer</summary>

**(a)** From the best run of the new method (82.6) minus the worst run of the baseline (80.1). That is a comparison between luck and bad luck. Any two sets of numbers with some spread will yield a flattering figure this way, including two sets from the same method.

**(b)** Baseline mean: `(81.2 + 80.1 + 82.0 + 80.6 + 81.1) / 5 = 81.0`. New method mean: `(81.9 + 80.8 + 82.6 + 81.0 + 82.2) / 5 = 81.7`. The difference is +0.7 points, not 2.5.

**(c)** The standard error of a difference between two means of five runs each is `sqrt(0.71**2 / 5 + 0.77**2 / 5) = sqrt(0.101 + 0.119) = 0.47`. The difference of 0.7 is about 1.5 standard errors. By the lesson's rough rule (two standard errors) this is not yet convincing: a gap of this size would appear fairly often between two sets of five runs of the same method. It is not evidence of no effect either. The honest summary is "+0.7 points, with a standard error of 0.47, on five seeds each: suggestive, not established".

**(d)** We need two standard errors to be no more than 0.7. With a spread of about 0.74 per run, two standard errors for `n` seeds per side is `2 * 0.74 * sqrt(2 / n)`. For `n = 5` that is 0.94; for `n = 10` it is 0.66. So about ten seeds per side, twice what they ran. If the true effect is smaller than the 0.7 they happened to measure, it will take more.

One more thing to ask them: were both methods tuned with the same effort, and given the same number of training steps? A fair seed count does not rescue an unfair comparison.

</details>

## Exercise 2: Three changes and two hundred tries

A team's report reads: "We replaced the optimiser, doubled the model's width and added data augmentation. We tried 200 configurations of the new system and report the best: 91.3% on the validation set, against 88.0% for the old system, which we ran once with its original settings. The new optimiser is therefore a clear improvement." List what is wrong with the design, and describe the experiment you would run in its place.

<details>
<summary>Show answer</summary>

What is wrong:

*   **Three changes at once, one of them credited.** The 3.3 points could come from the optimiser, the width, the augmentation, or a combination. Doubling the width alone often helps. Nothing here supports the sentence about the optimiser.
*   **Unequal tuning.** The new system got 200 tries and the old one got one. In the lesson, a learning rate picked from a poorly placed grid scored 90.8 and a better-placed one 96.4 on the same model: tuning effort alone can be worth more than 3.3 points. The baseline is not one to trust.
*   **Best of 200 on the validation set.** The reported 91.3 is the maximum of 200 noisy numbers, measured on the data used to choose it. In the lesson, the best of only 30 identical runs led the average by 1.73 points on validation and by 0.69 on test. With 200 tries the flattery is larger. The 88.0 was not selected this way, so the two numbers are not comparable even before the other problems.
*   **One seed each.** There is no measure of run-to-run spread, so no way to say whether any difference is larger than noise.
*   **No test set.** Nothing in the report was measured on data that played no part in the choices.
*   Possibly **unequal budgets**: a model twice as wide costs more to train and run. That may be acceptable, but it must be stated.

The experiment to run instead:

1.  Tune the old system with the same search budget as the new one, on the same validation set. This is now the baseline.
2.  Measure the baseline's run-to-run spread with five to ten seeds, and decide from it how many seeds each comparison needs.
3.  Starting from the baseline, add the three changes one at a time, each with the same seeds: baseline, baseline plus optimiser, baseline plus width, baseline plus augmentation. Then the full system, and an ablation that removes each change from the full system in turn, since changes can interact.
4.  Report means, standard deviations and the number of seeds for every row, and the cost of each configuration.
5.  Log every run with its full configuration.
6.  At the very end, evaluate only the final baseline and the final system on a test set that nobody has looked at, once.

The conclusion about the optimiser comes from the row where the optimiser is the only thing that differs.

</details>

## Exercise 3: Is it real, or is it the seed?

Open the "Run it" tab and pick `exercise_3_is_it_real.py` from the file list. It contains the lesson's network and four proposed changes to the baseline. As it stands every row of the table says "not decided yet". Complete `compare` (TODOs 1 to 3): run the changed configuration on the same ten seeds as the baseline, and return the difference of the means and its standard error. Complete `verdict` (TODO 4) with the two-standard-error rule. You are done when each of the four changes has a verdict, and you can say which verdicts you would stake something on.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

digits = load_digits()
order = np.random.default_rng(0).permutation(len(digits.data))      # ONE fixed split
X_all, y_all = digits.data[order], digits.target[order]
X_train, y_train = X_all[:800], y_all[:800]
X_val, y_val = X_all[800:1300], y_all[800:1300]
X_test, y_test = X_all[1300:], y_all[1300:]

BASELINE = dict(hidden=32, learning_rate=0.1, momentum=0.9, weight_decay=1e-4,
                scale_inputs=True, steps=100)


def run(config, seed):
    """The lesson's small network, unchanged. Returns validation and test accuracy."""
    c = {**BASELINE, **config}
    rng = np.random.default_rng(seed)
    scale = 16.0 if c["scale_inputs"] else 1.0
    W1 = rng.normal(0, np.sqrt(2 / 64), (64, c["hidden"]))
    W2 = rng.normal(0, 0.01, (c["hidden"], 10))
    b1, b2 = np.zeros(c["hidden"]), np.zeros(10)
    params = [W1, b1, W2, b2]
    velocity = [np.zeros_like(p) for p in params]
    for _ in range(c["steps"]):
        batch = rng.integers(0, len(X_train), 64)
        x, y = X_train[batch] / scale, y_train[batch]
        h = np.maximum(x @ W1 + b1, 0)
        logits = h @ W2 + b2
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        d2 = probs
        d2[np.arange(64), y] -= 1
        d2 /= 64
        d1 = (d2 @ W2.T) * (h > 0)
        grads = [x.T @ d1 + c["weight_decay"] * W1, d1.sum(axis=0),
                 h.T @ d2 + c["weight_decay"] * W2, d2.sum(axis=0)]
        for p, v, g in zip(params, velocity, grads):
            v *= c["momentum"]
            v -= c["learning_rate"] * g
            p += v

    def accuracy(X, y):
        scores = np.maximum(X / scale @ W1 + b1, 0) @ W2 + b2
        return float((scores.argmax(axis=1) == y).mean())
    return accuracy(X_val, y_val), accuracy(X_test, y_test)


# --- Your part ------------------------------------------------------------------------------
N_SEEDS = 10
baseline = np.array([100 * run({}, seed)[0] for seed in range(N_SEEDS)])   # in points


def compare(change):
    """Train the changed configuration on the same seeds as the baseline.
    Returns (difference of mean validation accuracy, standard error of it), in points."""
    changed = np.array([100 * run(change, seed)[0] for seed in range(N_SEEDS)])
    difference = changed.mean() - baseline.mean()
    error = np.sqrt(baseline.var(ddof=1) / N_SEEDS + changed.var(ddof=1) / N_SEEDS)
    return difference, error


def verdict(difference, error):
    if abs(difference) < 2 * error:
        return "inside the noise"
    return "probably real: better" if difference > 0 else "probably real: worse"


CANDIDATES = {"momentum 0.9 -> 0.95": dict(momentum=0.95),
              "weight decay 1e-4 -> 1e-3": dict(weight_decay=1e-3),
              "hidden units 32 -> 64": dict(hidden=64),
              "learning rate 0.1 -> 0.03": dict(learning_rate=0.03)}

print(f"baseline: mean {baseline.mean():.2f}, standard deviation {baseline.std(ddof=1):.2f} "
      f"over {N_SEEDS} seeds\n")
print(f"{'change':<28}{'difference':>11}{'std error':>11}{'ratio':>7}   verdict")
for name, change in CANDIDATES.items():
    difference, error = compare(change)
    print(f"{name:<28}{difference:>+11.2f}{error:>11.2f}{abs(difference) / error:>7.1f}   "
          f"{verdict(difference, error)}")
```

Output:

```text
baseline: mean 93.88, standard deviation 1.25 over 10 seeds

change                       difference  std error  ratio   verdict
momentum 0.9 -> 0.95              -0.18       0.50    0.4   inside the noise
weight decay 1e-4 -> 1e-3         -0.02       0.62    0.0   inside the noise
hidden units 32 -> 64             +0.66       0.45    1.5   inside the noise
learning rate 0.1 -> 0.03         -3.00       0.54    5.5   probably real: worse
```

Only one verdict is firm. Lowering the learning rate to 0.03 costs three points, 5.5 standard errors: with only 100 steps, the smaller steps do not get far enough. The changes to momentum and weight decay are as close to nothing as this experiment can measure (ratios of 0.4 and 0.0).

The interesting row is the wider layer. Sixty-four units give +0.66 at 1.5 standard errors, which the rule files under "inside the noise". But in the lesson 48 units gave +1.56 at 3.2 standard errors. It would be odd if 48 units helped and 64 did not. The sensible reading is that widening the layer probably helps by something like a point, and that ten seeds are too few to pin a one-point effect down: the lesson's table says ten seeds per side can only resolve differences above about 1.1 points. "Inside the noise" means "this experiment cannot tell", not "there is no effect". To decide, run more seeds; the lesson's table says how many.

</details>

## Exercise 4: Search, then confirm, then report

Open the "Run it" tab and pick `exercise_4_search_then_confirm.py` from the file list. It extends exercise 3. A random search over learning rate, width and momentum is already written: 20 runs with one seed each, and the best validation score wins. As it stands nothing is logged and nothing is confirmed. Make `record` append a complete row to the log for every run (TODO 1); confirm the winner and the baseline on five fresh seeds each and print the difference with its standard error (TODO 2); then build a table from the log and print the mean validation and test accuracy of the two confirmed configurations (TODO 3). You are done when the output shows what the search promised, what the confirmation found, and a log of 30 runs.

<details>
<summary>Show answer</summary>

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits

digits = load_digits()
order = np.random.default_rng(0).permutation(len(digits.data))      # ONE fixed split
X_all, y_all = digits.data[order], digits.target[order]
X_train, y_train = X_all[:800], y_all[:800]
X_val, y_val = X_all[800:1300], y_all[800:1300]
X_test, y_test = X_all[1300:], y_all[1300:]

BASELINE = dict(hidden=32, learning_rate=0.1, momentum=0.9, weight_decay=1e-4,
                scale_inputs=True, steps=100)


def run(config, seed):
    """The lesson's small network, unchanged. Returns validation and test accuracy."""
    c = {**BASELINE, **config}
    rng = np.random.default_rng(seed)
    scale = 16.0 if c["scale_inputs"] else 1.0
    W1 = rng.normal(0, np.sqrt(2 / 64), (64, c["hidden"]))
    W2 = rng.normal(0, 0.01, (c["hidden"], 10))
    b1, b2 = np.zeros(c["hidden"]), np.zeros(10)
    params = [W1, b1, W2, b2]
    velocity = [np.zeros_like(p) for p in params]
    for _ in range(c["steps"]):
        batch = rng.integers(0, len(X_train), 64)
        x, y = X_train[batch] / scale, y_train[batch]
        h = np.maximum(x @ W1 + b1, 0)
        logits = h @ W2 + b2
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        d2 = probs
        d2[np.arange(64), y] -= 1
        d2 /= 64
        d1 = (d2 @ W2.T) * (h > 0)
        grads = [x.T @ d1 + c["weight_decay"] * W1, d1.sum(axis=0),
                 h.T @ d2 + c["weight_decay"] * W2, d2.sum(axis=0)]
        for p, v, g in zip(params, velocity, grads):
            v *= c["momentum"]
            v -= c["learning_rate"] * g
            p += v

    def accuracy(X, y):
        scores = np.maximum(X / scale @ W1 + b1, 0) @ W2 + b2
        return float((scores.argmax(axis=1) == y).mean())
    return accuracy(X_val, y_val), accuracy(X_test, y_test)


# --- Your part ------------------------------------------------------------------------------
log = []                                             # one dictionary per run, always


def record(stage, config, seed):
    val, test = run(config, seed)
    log.append({"stage": stage, **BASELINE, **config, "seed": seed,
                "val": 100 * val, "test": 100 * test})
    return 100 * val


# Stage 1: random search, 20 runs, one seed each. Learning rate on a log scale.
rng = np.random.default_rng(7)
candidates = []
for _ in range(20):
    config = dict(learning_rate=float(10 ** rng.uniform(-2, 0)),
                  hidden=int(rng.choice([16, 32, 48, 64])),
                  momentum=float(rng.choice([0.8, 0.9, 0.95])))
    candidates.append((record("search", config, seed=0), config))
search_score, winner = max(candidates, key=lambda pair: pair[0])
print(f"search: best of 20 runs scored {search_score:.1f} on validation with "
      f"lr {winner['learning_rate']:.3f}, hidden {winner['hidden']}, momentum {winner['momentum']}")

# Stage 2: confirm. Fresh seeds for the winner AND for the baseline.
fresh_seeds = range(1, 6)
winner_scores = np.array([record("confirm winner", winner, seed) for seed in fresh_seeds])
baseline_scores = np.array([record("confirm baseline", {}, seed) for seed in fresh_seeds])
difference = winner_scores.mean() - baseline_scores.mean()
error = np.sqrt(winner_scores.var(ddof=1) / 5 + baseline_scores.var(ddof=1) / 5)
print(f"confirm: winner {winner_scores.mean():.2f} on 5 fresh seeds "
      f"(the search had promised {search_score:.1f}); baseline {baseline_scores.mean():.2f}")
print(f"         difference {difference:+.2f}, standard error {error:.2f}, "
      f"ratio {abs(difference) / error:.1f}")

# Stage 3: the test set, looked at once, for the two configurations we are reporting.
table = pd.DataFrame(log)
final = table[table["stage"] != "search"].groupby("stage")[["val", "test"]].mean()
print("\nfinal report (means over the 5 confirmation seeds):")
print(final.round(2).to_string())
print(f"\nruns logged: {len(table)}")
```

Output:

```text
search: best of 20 runs scored 96.4 on validation with lr 0.181, hidden 32, momentum 0.9
confirm: winner 93.48 on 5 fresh seeds (the search had promised 96.4); baseline 93.24
         difference +0.24, standard error 0.85, ratio 0.3

final report (means over the 5 confirmation seeds):
                    val   test
stage                         
confirm baseline  93.24  94.81
confirm winner    93.48  95.17

runs logged: 30
```

The search's winner scored 96.4 with seed 0. On five fresh seeds the same configuration averages 93.48, three points lower, and the baseline on the same seeds averages 93.24. The difference, +0.24 with a standard error of 0.85, is nothing. Look at what the winner is: a hidden layer of 32 and momentum of 0.9, which are the baseline's own settings, with a learning rate of 0.18 instead of 0.1. The lesson already showed that a learning rate of 0.2 makes no measurable difference. The search did not find a better model. It found the luckiest of twenty runs, and its score of 96.4 was mostly that luck.

This is the validation set wearing out, at small scale: twenty looks at it were enough to produce a three-point illusion. The confirmation step costs ten more runs and removes it. Notice also the order of events. The test set is consulted once, after every decision has been made, for the two configurations being reported, and the log holds all 30 runs, including the 19 that lost, so that anyone can check how the winner was chosen.

</details>
