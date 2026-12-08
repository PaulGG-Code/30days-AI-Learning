These exercises practise planning with numbers: costing a training run before it starts, judging an extrapolation someone else has made, and doing the fit and the budget split yourself.

## Exercise 1: Three plans, one budget

A team has been given a compute budget of `3 * 10^19` FLOPs for one training run. Three plans are proposed: (a) a model of 500 million parameters trained on 10 billion tokens; (b) a model of 2 billion parameters on the same 10 billion tokens; (c) the 500-million-parameter model on 100 billion tokens. Use the rule of thumb to say which plans fit. Then the budget is raised to four times as much: if parameters and tokens should grow in roughly equal proportion, what would you train? Finally, estimate the memory each of your two chosen models needs for its weights while training with Adam at 32 bits, and when it is later run at 16 bits.

<details>
<summary>Show answer</summary>

The rule is `compute = 6 * N * D`.

*   **(a)** `6 * 5e8 * 1e10 = 3e19`. Exactly the budget.
*   **(b)** `6 * 2e9 * 1e10 = 1.2e20`. Four times over.
*   **(c)** `6 * 5e8 * 1e11 = 3e20`. Ten times over.

Only (a) fits. Plans (b) and (c) are the two tempting ways of asking for more, a bigger model or more data, and each multiplies the bill by the same factor as the thing it multiplies.

**With four times the budget** (`1.2e20`): plan (b) now fits, but it spends the whole increase on parameters and leaves the data unchanged, so the larger model would be short of data, like the bottom-left corner of the lesson's grid: a large model that has seen few tokens. Growing both in equal proportion means each grows by the square root of 4: a model of 1 billion parameters on 20 billion tokens, `6 * 1e9 * 2e10 = 1.2e20`. That is the starting point; whether it is really the best split for this data is something only a few smaller trial runs can show.

**Memory for the weights.** Training with Adam holds four numbers per weight (weight, gradient, two running averages), at 4 bytes each: 16 bytes per parameter. The 500-million model needs about 8 GB and the 1-billion model about 16 GB, before the activations, which can be as large again or larger depending on batch size and sequence length. For running at 16 bits, 2 bytes per parameter: 1 GB and 2 GB, plus the key-value cache of lesson 65.

Remember what the rule leaves out. It counts operations, not hours: the hours depend on the hardware and on how well the software uses it (lesson 67). And for long sequences attention's score tables add to the count.

</details>

## Exercise 2: The line that promises too much

A colleague trains four models of 1, 2, 4 and 8 million parameters, each on the same dataset of 50 million tokens, and measures held-out losses of 3.90, 3.60, 3.32 and 3.07. On log-log axes the four points lie almost exactly on a straight line: each doubling multiplies the loss by about 0.92. They extend the line to 800 million parameters and announce that such a model, trained on the same data, will reach a loss of about 1.8. Give at least three reasons to doubt the forecast, and describe the experiments you would run before believing any forecast at all.

<details>
<summary>Show answer</summary>

The arithmetic of the forecast is right: from 8 to 800 million is 6.6 doublings, and `3.07 * 0.92 ** 6.6` is about 1.8. The trouble is everything the line does not know.

1.  **The distance.** The fit covers a factor of 8 in model size. The forecast is a factor of 100 beyond the largest model measured. In the lesson's toy, a line fitted over a factor of 8 was already off two doublings out.
2.  **The data is fixed.** The four models had between 50 and 6 tokens of training data per parameter. The proposed model would have one sixteenth of a token per parameter. It would run out of data long before it ran out of capacity: trained for one pass it would barely have started, and trained for many passes over the same text it would memorise it, and the held-out loss would stop falling or rise (lesson 36). The line was fitted where data was not the limit and is being extended to where it is the only limit.
3.  **The floor.** The line was fitted to the loss itself, so it heads towards zero. Text has an unknown loss below which no model can go, and a line through the raw loss will eventually promise less than that. Fitting `loss - floor` instead, with the floor as a third unknown, gives a curve that flattens, and a much less exciting forecast.
4.  **Tuning and noise.** Four runs, presumably one seed each and one set of training settings. A larger model usually needs its own learning rate, and a single run's loss carries noise that a fit on four points has no way to average out.

What to run first: hold back the 8-million model, fit on the other three and see how well it is predicted. Then train one or two larger models (16 and 32 million) with the data grown in proportion, and check them against the line before anyone quotes a forecast. Fit with a floor as well as without and report both. Repeat at least the smaller runs with different seeds to see how much the points move. Only then extrapolate, and then only a modest factor beyond the largest model, stating the range the fit was made on.

</details>

## Exercise 3: Fit, hold back, and check

Open the "Run it" tab and pick `exercise_3_fit_and_extrapolate.py` from the file list. It contains the compute and held-out loss of eight training runs, each with four times the compute of the last (invented from a hidden rule plus a little noise). Write `fit_power_law`, and then `fit_with_floor`, which tries candidate floors and keeps the one whose line fits best. Both are fitted on the first five runs only. You are done when the script prints both fits next to the measurements for all eight runs, and the fitted floor is within 0.05 of the hidden rule's 1.40. Which fit would you trust for a run with 1,000 times more compute, and how far?

<details>
<summary>Show answer</summary>

```python
import numpy as np

# --- Measurements: compute (FLOPs) and held-out loss of eight training runs ------------------
# Invented for this exercise from a hidden rule: loss = floor + a * compute ** (-b), plus a
# little noise, as if each run had been done once with one random seed.
rng = np.random.default_rng(0)
compute = 1e9 * 4.0 ** np.arange(8)                       # each run has 4 times the compute of the last
TRUE_FLOOR = 1.40
loss = TRUE_FLOOR + 900.0 * compute ** -0.30 * np.exp(rng.normal(0, 0.02, len(compute)))

N_FIT = 5                                                 # fit on the first 5 runs, predict the last 3


def fit_power_law(x, y):
    """Least-squares line through (log x, log y). Returns a function x -> prediction, and the slope."""
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    return (lambda new_x: np.exp(intercept) * np.asarray(new_x, dtype=float) ** slope), slope


def fit_with_floor(x, y):
    """Try many candidate floors; keep the one whose line fits the points best on log-log axes."""
    best = None
    for floor in np.arange(0.0, y.min(), 0.01):           # the floor must lie below every measurement
        predict, slope = fit_power_law(x, y - floor)
        error = np.sum((np.log(predict(x)) - np.log(y - floor)) ** 2)
        if best is None or error < best[0]:
            best = (error, floor, predict, slope)
    _, floor, predict, slope = best
    return (lambda new_x: predict(new_x) + floor), slope, floor


naive, slope_naive = fit_power_law(compute[:N_FIT], loss[:N_FIT])
floored, slope_floored, floor = fit_with_floor(compute[:N_FIT], loss[:N_FIT])

print(f"line through the loss itself: slope {slope_naive:.3f}")
print(f"line through loss - floor   : slope {slope_floored:.3f}, fitted floor {floor:.2f}"
      f" (the hidden rule used {TRUE_FLOOR:.2f} and slope -0.300)")
print("\n   compute   measured   naive fit   fit with floor")
for i in range(len(compute)):
    tag = "" if i < N_FIT else "   <- not used in the fit"
    print(f"   {compute[i]:.1e}   {loss[i]:>8.3f}   {naive(compute[i]):>9.3f}   {floored(compute[i]):>14.3f}{tag}")

far = compute[-1] * 1000
print(f"\n1000 times more compute than the largest run ({far:.1e} FLOPs):")
print(f"   naive fit predicts {naive(far):.3f}, the fit with a floor predicts {floored(far):.3f},"
      f" the hidden rule gives {TRUE_FLOOR + 900.0 * far ** -0.30:.3f}")
```

Output:

```text
line through the loss itself: slope -0.110
line through loss - floor   : slope -0.289, fitted floor 1.37 (the hidden rule used 1.40 and slope -0.300)

   compute   measured   naive fit   fit with floor
   1.0e+09      3.200       3.077            3.194
   4.0e+09      2.582       2.643            2.591
   1.6e+10      2.192       2.270            2.188
   6.4e+10      1.917       1.950            1.917
   2.6e+11      1.737       1.675            1.737
   1.0e+12      1.626       1.439            1.615   <- not used in the fit
   4.1e+12      1.552       1.236            1.534   <- not used in the fit
   1.6e+13      1.500       1.061            1.480   <- not used in the fit

1000 times more compute than the largest run (1.6e+16 FLOPs):
   naive fit predicts 0.498, the fit with a floor predicts 1.385, the hidden rule gives 1.412
```

On the five runs used for fitting, both lines look acceptable: the naive one is off by 0.12 at worst. The held-back runs separate them. The naive line predicts 1.061 for the largest run, which measured 1.500, and it gets worse with every step, because a line through the raw loss keeps falling towards zero. The fit with a floor predicts 1.480.

The floor it found is 1.37, close to the true 1.40 but not equal to it, and the slope is -0.289 instead of -0.300. Five noisy points do not pin three numbers down exactly. That matters for the long forecast. At 1,000 times the compute of the largest run, the naive fit promises 0.498, which is far below the lowest loss the hidden rule allows. The fit with a floor says 1.385 where the truth is 1.412: the right shape, but it has already drifted below the true floor, because its own floor is slightly too low.

So: trust the floor-aware fit for the next few steps, where it was within about 0.02, and treat anything a thousand times out as a rough guide to the shape of the curve. In real work the floor is not printed anywhere, different candidate floors fit the measured points almost equally well, and they disagree most exactly where you want the forecast.

</details>

## Exercise 4: Spend a compute budget with a fitted law

Open the "Run it" tab and pick `exercise_4_spend_a_compute_budget.py`. This extends exercise 3 from one input to two. Published scaling studies fit a law of the form `loss = floor + A * N ** (-alpha) + B * D ** (-beta)`, with one term that shrinks as the model grows and one that shrinks as the data grows. The file contains such a law with invented numbers. Write `best_split`, which, for a compute budget, tries model sizes from `10^5` to `10^12` parameters, spends the rest of the budget on tokens (`D = compute / (6 * N)`), and returns the split with the lowest predicted loss. You are done when the script prints the best split for budgets from `10^17` to `10^23` FLOPs, for two pairs of exponents. How does the best model size grow with the budget in each case, and what does the last table say about getting the split wrong?

<details>
<summary>Show answer</summary>

```python
import numpy as np


def predicted_loss(n_params, n_tokens, alpha, beta):
    """A fitted law of the published form: floor + (a term that shrinks with model size)
    + (a term that shrinks with data). The numbers are invented for this exercise."""
    return 1.70 + 400.0 * n_params ** -alpha + 900.0 * n_tokens ** -beta


def best_split(compute, alpha, beta):
    """Among model sizes from 10^5 to 10^12 parameters, the one with the lowest predicted loss
    when the rest of the budget is spent on tokens: n_tokens = compute / (6 * n_params)."""
    candidates = 10 ** np.arange(5.0, 12.0001, 0.01)
    tokens = compute / (6 * candidates)
    losses = predicted_loss(candidates, tokens, alpha, beta)
    i = int(np.argmin(losses))
    return candidates[i], tokens[i], losses[i]


budgets = 10.0 ** np.arange(17, 24)                       # 10^17 ... 10^23 FLOPs
for alpha, beta in ((0.35, 0.35), (0.35, 0.30)):
    print(f"model-size exponent {alpha}, data exponent {beta}")
    print("   compute   best parameters   best tokens   tokens per parameter   predicted loss")
    best_n = []
    for compute in budgets:
        n, d, loss = best_split(compute, alpha, beta)
        best_n.append(n)
        print(f"   {compute:.0e}   {n:>15.2e}   {d:>11.2e}   {d / n:>20.1f}   {loss:>14.3f}")
    slope = np.polyfit(np.log(budgets), np.log(best_n), 1)[0]
    print(f"   best model size grows as compute ** {slope:.2f}"
          f"   (theory: beta / (alpha + beta) = {beta / (alpha + beta):.2f})\n")

# What a lopsided choice costs at one budget.
compute, alpha, beta = 1e21, 0.35, 0.35
n_best, d_best, loss_best = best_split(compute, alpha, beta)
print("One budget of 1e+21 FLOPs, spent three ways (exponents 0.35 and 0.35):")
for label, n in (("best split", n_best), ("model 10 times too big", 10 * n_best),
                 ("model 10 times too small", n_best / 10)):
    d = compute / (6 * n)
    print(f"   {label:<25} {n:.1e} parameters, {d:.1e} tokens: loss {predicted_loss(n, d, alpha, beta):.3f}")
```

Output:

```text
model-size exponent 0.35, data exponent 0.35
   compute   best parameters   best tokens   tokens per parameter   predicted loss
   1e+17          4.07e+07      4.09e+08                   10.0            3.439
   1e+18          1.29e+08      1.29e+09                   10.0            2.862
   1e+19          4.07e+08      4.09e+09                   10.0            2.477
   1e+20          1.29e+09      1.29e+10                   10.0            2.219
   1e+21          4.07e+09      4.09e+10                   10.0            2.047
   1e+22          1.29e+10      1.29e+11                   10.0            1.932
   1e+23          4.07e+10      4.09e+11                   10.0            1.855
   best model size grows as compute ** 0.50   (theory: beta / (alpha + beta) = 0.50)

model-size exponent 0.35, data exponent 0.3
   compute   best parameters   best tokens   tokens per parameter   predicted loss
   1e+17          1.12e+07      1.49e+09                  132.4            4.658
   1e+18          3.24e+07      5.15e+09                  159.2            3.739
   1e+19          9.33e+07      1.79e+10                  191.4            3.106
   1e+20          2.69e+08      6.19e+10                  230.1            2.669
   1e+21          7.76e+08      2.15e+11                  276.6            2.368
   1e+22          2.29e+09      7.28e+11                  317.6            2.161
   1e+23          6.61e+09      2.52e+12                  381.8            2.018
   best model size grows as compute ** 0.46   (theory: beta / (alpha + beta) = 0.46)

One budget of 1e+21 FLOPs, spent three ways (exponents 0.35 and 0.35):
   best split                4.1e+09 parameters, 4.1e+10 tokens: loss 2.047
   model 10 times too big    4.1e+10 parameters, 4.1e+09 tokens: loss 2.166
   model 10 times too small  4.1e+08 parameters, 4.1e+11 tokens: loss 2.165
```

**Equal exponents.** When the model term and the data term shrink at the same rate, the best split keeps the same number of tokens per parameter at every budget (here 10, a consequence of the invented constants). Parameters and tokens both grow as the square root of the compute: a hundred times the budget, ten times the model, ten times the data. This is the "equal proportion" rule of the lesson, and here you can see where it comes from: it is what a law with equal exponents implies.

**Unequal exponents.** With a data exponent of 0.30, each doubling of the data helps a little less than each doubling of the model, and yet the best split uses *more* data per parameter as the budget grows: the model grows as compute to the power 0.46, the data as compute to the power 0.54. The slowly shrinking term needs more of the budget to keep pace. The general result, which the search confirms, is that the best model size grows as `compute ** (beta / (alpha + beta))`. So the right balance is not a fixed truth. It depends on two fitted exponents, and a small change in them moves the answer, which is one reason published recommendations have changed over time.

**Getting it wrong.** At `10^21` FLOPs the best split reaches 2.047. A model ten times too large, or ten times too small, reaches about 2.166. From the first table, the best split would have reached that loss with roughly a fifth of the budget. A lopsided choice by a factor of ten wastes most of the compute, in either direction, and the two mistakes cost about the same. The curve near the best split is fairly flat, though: being wrong by a factor of two costs little, which is why a rough rule is good enough to start from.

All of this is only as good as the fitted law. The exercise's law is invented, and a real one is fitted to a limited range of runs, with the uncertainties of exercise 3.

</details>
