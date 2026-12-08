These exercises practise reading a claim critically and testing it yourself: two papers to judge from their evidence, and two published follow-ups to double descent to reproduce at toy scale.

## Exercise 1: Ten minutes with a results table

A paper proposes a new learning-rate schedule. Its abstract says the schedule "consistently improves accuracy". Its main table shows the new schedule against a standard one on three image benchmarks: 94.1 against 93.6, 76.9 against 76.2, and 81.3 against 81.0. A footnote says: "Baseline numbers are taken from the original papers. All our results are from a single run." The appendix mentions that the peak learning rate of the new schedule was "selected per dataset". You have ten minutes. What do you check, and what is your verdict?

<details>
<summary>Show answer</summary>

Apply the list of places where weaknesses hide.

*   **The baseline was not run by the authors, and not tuned.** "Taken from the original papers" means different code, possibly different data preparation and training length, and settings chosen years ago. Meanwhile the new method's peak learning rate was selected per dataset. One side was tuned on these exact benchmarks and the other was not tuned at all. This alone could produce gains of half a point.
*   **A single run.** The gains are 0.5, 0.7 and 0.3 points. Lesson 58 measured a spread of more than a point between identical runs of a small network. Without the spread for these benchmarks, none of the three differences can be told from noise, and "consistently" rests on three coin tosses that happened to land the same way.
*   **How the learning rate was "selected".** If it was selected using test accuracy, the test set has been used for tuning and the reported numbers are optimistic. The paper should say it used a validation set.
*   **Which benchmarks, and which are missing.** Three is not many. Were others tried?
*   **No ablation and one scale.** Is the gain from the schedule's shape, or just from a better peak learning rate, which the baseline could have had too?

Verdict: the claim may be true, but this table does not show it. The experiment that would is cheap to describe: run the baseline in the same code, search its learning rate over the same range with the same budget, run five or more seeds of each, and report means with their spread. If the paper is otherwise interesting, that is also the smallest reproduction worth doing. If the gains survive it, they are worth building on. Until then, treat the result as a hypothesis.

</details>

## Exercise 2: Planning a reproduction you cannot afford

A paper reports that adding one extra normalisation step to a transformer makes training stable at learning rates three times higher, which in turn reaches the same loss in 30% fewer steps. Its experiments use a model with several hundred million parameters, trained for a week on many accelerators. You have a laptop and the small GPT from lesson 41. Plan a reproduction: what is the smallest experiment, what is the baseline, which details matter, and what will you write down before you start?

<details>
<summary>Show answer</summary>

**The one claim.** There are two claims chained together: (1) with the extra step, training survives higher learning rates; (2) therefore it reaches a given loss sooner. The first is the mechanism and the cheaper one to test, so start there.

**Smallest experiment.** The small GPT on its small corpus, trained for a fixed, short number of steps. For each of perhaps six learning rates spaced evenly on a log scale, from one that is clearly too low to one that clearly diverges, train with and without the extra step, on three to five seeds. Record the final validation loss and whether the run diverged.

**Baseline first.** Before adding anything, sweep the learning rate for the unmodified model and find where it is best and where it breaks. If the baseline's best learning rate is not inside your grid, widen the grid. The paper's "three times higher" is relative to the baseline's limit, so you need that limit in your own code.

**Details that matter.** Exactly where the normalisation goes (the claim is about a specific position); the warm-up schedule, because warm-up also buys stability and could mask or mimic the effect; gradient clipping, for the same reason; and the same seeds and data order for both arms so the comparison is paired. Details that probably do not matter at this scale: the exact dataset and the tokeniser.

**Written down in advance.** For example: "Reproduced if the highest learning rate at which at least four of five seeds finish without diverging is at least twice as high with the extra step, and if at each arm's best learning rate the modified model reaches the baseline's final loss in at least 15% fewer steps." The thresholds are looser than the paper's, because a small model is a different setting, but they are fixed before the first run.

**What to report.** That the model is hundreds of times smaller and trained for minutes; stability problems often appear only at scale, so a null result here would not refute the paper, and a positive one would not prove the claim at the paper's scale. Say which arm was tuned how, and list every run, including the ones that diverged.

</details>

## Exercise 3: Reproduce "more data can hurt"

The lesson grew the model while the training set stayed at 40 points. A companion claim, published by Nakkiran and colleagues in 2019, turns it round: keep the model fixed and grow the training set, and near the point where the two sizes meet, more data makes the model worse before it makes it better.

Open the "Run it" tab and pick `exercise_3_more_data_hurts.py` from the file list. It fixes the model at 40 random features and prints the test error for several training-set sizes, but the fit is a placeholder, there is one seed, and the sizes skip the interesting region. Complete the TODOs: fit by minimum-norm least squares, write your criteria as comments before you run, add training sizes near 40, use 20 seeds and report the median. You are done when the script prints a yes or NO for each of your criteria, and when you can say in how many of the 20 seeds doubling the data from 20 to 40 points made the model worse.

<details>
<summary>Show answer</summary>

```python
import numpy as np

# --- The lesson's problem, in compact form ------------------------------------------
N_INPUTS, NOISE, N_TEST, P = 5, 0.2, 300, 40        # P = 40 features, fixed throughout


def make_problem(seed, n_train):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=N_INPUTS) / np.sqrt(N_INPUTS)
    v = rng.normal(size=N_INPUTS) / np.sqrt(N_INPUTS)
    target = lambda X: np.tanh(2 * X @ w) + 0.5 * np.abs(X @ v)
    X_train = rng.normal(size=(n_train, N_INPUTS))
    X_test = rng.normal(size=(N_TEST, N_INPUTS))
    y_train = target(X_train) + NOISE * rng.normal(size=n_train)
    directions = rng.normal(size=(P, N_INPUTS)) * 0.5
    shifts = rng.uniform(0, 2 * np.pi, size=P)
    features = lambda X: np.cos(X @ directions.T + shifts)
    return features(X_train), y_train, features(X_test), target(X_test)


def test_error(seed, n_train):
    F_train, y_train, F_test, y_test = make_problem(seed, n_train)
    weights = np.linalg.lstsq(F_train, y_train, rcond=None)[0]      # minimum-norm fit
    return np.mean((F_test @ weights - y_test) ** 2)


# Written down BEFORE running:
#   reproduced if (1) the median test error is highest at n = 40 = P,
#                 (2) that peak is at least 10 times the error at n = 20,
#                 (3) the error at n = 160 is below the error at n = 20.
train_sizes = [10, 20, 30, 36, 40, 44, 50, 60, 80, 160]
N_SEEDS = 20
errors = np.array([[test_error(seed, n) for n in train_sizes] for seed in range(N_SEEDS)])
median = np.median(errors, axis=0)

print(f"Model fixed at {P} features. Test error as the TRAINING SET grows:")
print("   training points   median of 20 seeds   seed 0")
for i, n in enumerate(train_sizes):
    mark = "   <-- n = p" if n == P else ""
    print(f"   {n:>15}   {median[i]:>18.3f}   {errors[0, i]:>6.3g}{mark}")

at = {n: median[train_sizes.index(n)] for n in (20, 40, 160)}
print("\nAgainst the criteria written down first:")
print(f"   1. highest at n = p:              {'yes' if train_sizes[int(median.argmax())] == P else 'NO'}")
print(f"   2. peak at least 10x error at 20: {'yes' if at[40] > 10 * at[20] else 'NO'}"
      f" ({at[40]:.3g} against {at[20]:.3f})")
print(f"   3. error at 160 below error at 20: {'yes' if at[160] < at[20] else 'NO'}"
      f" ({at[160]:.3f} against {at[20]:.3f})")
worse = int(np.sum(errors[:, train_sizes.index(40)] > errors[:, train_sizes.index(20)]))
print(f"   seeds in which doubling the data from 20 to 40 made the model worse: {worse} of {N_SEEDS}")
```

```text
Model fixed at 40 features. Test error as the TRAINING SET grows:
   training points   median of 20 seeds   seed 0
                10                0.472    0.302
                20                0.895    0.541
                30                1.354    0.362
                36                7.145      4.3
                40               29.879      112   <-- n = p
                44                3.770     1.03
                50                1.211      1.3
                60                0.531    0.282
                80                0.384    0.226
               160                0.159    0.042

Against the criteria written down first:
   1. highest at n = p:              yes
   2. peak at least 10x error at 20: yes (29.9 against 0.895)
   3. error at 160 below error at 20: yes (0.159 against 0.895)
   seeds in which doubling the data from 20 to 40 made the model worse: 20 of 20
```

All three criteria are met. With the model fixed at 40 features, going from 20 training points to 40 multiplies the median test error by more than 30, and the error rose in every one of the 20 seeds. Only at 60 points has more data started to pay, and by 160 the error is far below where it began.

The mechanism is the lesson's, seen from the other side. With 20 points and 40 features there are many exact fits and the minimum-norm rule picks a gentle one. With 40 points there is exactly one, however contorted. The extra 20 points did not carry bad information; they removed the model's room to be gentle. Note what this does not say: it does not say data is harmful. It says that an unregularised model sitting exactly at its interpolation threshold is in the worst place it can be, whichever way it got there.

</details>

## Exercise 4: Does a penalty remove the peak?

A widely reproduced follow-up says the peak belongs to the unregularised fit: add a penalty on the size of the weights (ridge regression, the weight decay of earlier lessons) and it shrinks or disappears.

Open the "Run it" tab and pick `exercise_4_ridge_removes_the_peak.py` from the file list. It repeats the lesson's experiment and prints the unpenalised curve. Complete the TODOs: implement the penalised fit, write down beforehand what "the peak is removed" will mean and what would count as the penalty doing harm, then try penalties of 0.001, 0.1 and 1.0. You are done when the script prints, for each penalty, whether your criteria are met. Then compare the best number in your table with the lesson's straight-line baseline of 0.213.

<details>
<summary>Show answer</summary>

```python
import numpy as np

# --- The lesson's problem, in compact form ------------------------------------------
N_INPUTS, NOISE, N_TEST, N, N_SEEDS = 5, 0.2, 300, 40, 20
SIZES = [5, 10, 20, 30, 36, 40, 44, 50, 80, 160, 640]


def make_problem(seed):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=N_INPUTS) / np.sqrt(N_INPUTS)
    v = rng.normal(size=N_INPUTS) / np.sqrt(N_INPUTS)
    target = lambda X: np.tanh(2 * X @ w) + 0.5 * np.abs(X @ v)
    X_train = rng.normal(size=(N, N_INPUTS))
    X_test = rng.normal(size=(N_TEST, N_INPUTS))
    y_train = target(X_train) + NOISE * rng.normal(size=N)
    directions = rng.normal(size=(max(SIZES), N_INPUTS)) * 0.5
    shifts = rng.uniform(0, 2 * np.pi, size=max(SIZES))
    features = lambda X: np.cos(X @ directions.T + shifts)
    return features(X_train), y_train, features(X_test), target(X_test)


def fit(F, y, penalty):
    """Least squares with a penalty on the size of the weights (ridge).
    penalty = 0 gives the lesson's minimum-norm fit."""
    if penalty == 0:
        return np.linalg.lstsq(F, y, rcond=None)[0]
    # Minimises  sum((F @ w - y)**2) + penalty * sum(w**2).
    # Written with an n-by-n matrix so it costs the same for any number of features.
    return F.T @ np.linalg.solve(F @ F.T + penalty * np.eye(len(y)), y)


# Written down BEFORE running:
#   "a penalty removes the peak" counts as reproduced if, for some penalty,
#   (1) the error at p = n is at most twice the best error on that curve, and
#   (2) the penalised curve is nowhere more than 10% worse than the unpenalised one.
PENALTIES = [0.0, 0.001, 0.1, 1.0]
problems = [make_problem(seed) for seed in range(N_SEEDS)]
median = {}
for penalty in PENALTIES:
    errors = np.zeros((N_SEEDS, len(SIZES)))
    for s, (F_train, y_train, F_test, y_test) in enumerate(problems):
        for i, p in enumerate(SIZES):
            weights = fit(F_train[:, :p], y_train, penalty)
            errors[s, i] = np.mean((F_test[:, :p] @ weights - y_test) ** 2)
    median[penalty] = np.median(errors, axis=0)

print(f"Median test error over {N_SEEDS} seeds, n = {N} training points")
print("   features p " + "".join(f"   penalty {q:<6}" for q in PENALTIES))
for i, p in enumerate(SIZES):
    mark = "   <-- p = n" if p == N else ""
    print(f"   {p:>10} " + "".join(f"   {median[q][i]:>14.3f}" for q in PENALTIES) + mark)

print("\nAgainst the criteria written down first:")
at_n = SIZES.index(N)
for penalty in PENALTIES[1:]:
    curve = median[penalty]
    flat = curve[at_n] <= 2 * curve.min()
    no_worse = np.all(curve <= 1.1 * median[0.0])
    print(f"   penalty {penalty:<6} error at p = n is {curve[at_n] / curve.min():5.1f}x the curve's best"
          f" -> peak removed: {'yes' if flat else 'NO '}   never >10% worse than no penalty: "
          f"{'yes' if no_worse else 'NO'}")
```

```text
Median test error over 20 seeds, n = 40 training points
   features p    penalty 0.0      penalty 0.001    penalty 0.1      penalty 1.0   
            5             0.625            0.625            0.625            0.623
           10             0.506            0.506            0.503            0.465
           20             0.476            0.474            0.437            0.334
           30             0.746            0.646            0.349            0.263
           36             4.071            2.008            0.326            0.262
           40            59.495            2.217            0.337            0.237   <-- p = n
           44             7.134            2.086            0.361            0.239
           50             3.678            1.815            0.356            0.216
           80             1.282            1.213            0.339            0.210
          160             0.740            0.737            0.427            0.214
          640             0.425            0.424            0.349            0.227

Against the criteria written down first:
   penalty 0.001  error at p = n is   5.2x the curve's best -> peak removed: NO    never >10% worse than no penalty: yes
   penalty 0.1    error at p = n is   1.0x the curve's best -> peak removed: yes   never >10% worse than no penalty: yes
   penalty 1.0    error at p = n is   1.1x the curve's best -> peak removed: yes   never >10% worse than no penalty: yes
```

Reproduced, for penalties of 0.1 and 1.0: the curve is nearly flat through `p = n`, and the penalised fit is never worse than the unpenalised one. A penalty of 0.001 is too weak: it cuts the peak from 59 to about 2, but that is still five times the curve's best. So "a penalty removes the peak" needs the words "if it is large enough", and the honest report includes the row where it was not.

Two further things the table shows. First, with a penalty of 1.0 the error keeps improving as the model grows, with no sign of either the U or the peak: the classical advice to stop at the sweet spot was advice about unregularised models. Second, the best number in the whole table is 0.210, and the lesson's straight-line baseline scored 0.213. Tuned with care, eighty random cosine features and a penalty draw level with five raw inputs and a ruler. The reproduction succeeded and the method still did not beat the baseline: those are separate questions, and a careful reader keeps them apart.

</details>
