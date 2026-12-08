
# Lesson 96: Designing an experiment: hypotheses, ablations and honest statistics

## A hunch at the trailhead

Our explorer has a hunch: a gentler start to training, a longer warm-up, would make the small model a little better. A hunch costs nothing. The expensive mistake is the one that follows, when a single run comes back half a point higher, the hunch is promoted to a finding, and the next month of work is built on it.

Lesson 58 taught the housekeeping of experiments: fix the seeds, record every run, measure the spread between runs before believing a difference. This lesson is about design. How do you set up a comparison so that it could prove you wrong, and how do you read the result without fooling yourself? The person easiest to fool is the one who wants the hunch to be true.

## A hypothesis that could fail

"Warm-up helps" is not yet a hypothesis, because no result could contradict it. A usable **hypothesis** names three things: the change, the measurement, and the size of effect you expect. For example:

*With a 500-step warm-up, validation accuracy at the end of training will be at least 0.3 points higher than without it, averaged over seeds, with every other setting unchanged.*

Now a result can disagree. The size matters as much as the direction: it says what you would consider worth having, and, as we will see, it decides how many runs you need.

The hypothesis also fixes the **control**: the run that differs from the new one in exactly the one thing being tested. Same code, same data, same number of steps, same evaluation. If the warm-up run also trained longer, you have tested two changes and can credit neither.

## A world where the truth is known

To study methods of comparison we need to know the right answer, which real training never tells us. So this lesson's example trains nothing. It simulates training runs:

```python
def run(true_quality, seed, recipe_id=0):
    """One simulated training run. Same seed -> same seed contribution."""
    seed_part = np.random.default_rng(1000 + seed).normal(0, SEED_SD)
    leftover = np.random.default_rng([recipe_id, seed]).normal(0, NOISE_SD)
    return true_quality + seed_part + leftover
```

A run's score is the recipe's true quality, plus something the seed contributes that is the same for every recipe run on that seed (think of the data order, the starting weights, which examples landed in the validation set), plus leftover noise that differs for every run. We choose the true qualities, so we can see when a method gets the answer right.

```text
1. The same recipe, ten seeds
   baseline     69.72  70.96  69.93  68.89  70.04  69.26  71.03  68.74  69.55  70.49
   mean 69.86, standard deviation 0.80: two single runs can easily differ by 2.3
```

This is lesson 58's picture: identical runs spread over more than two points. Against that, we are looking for 0.4.

## Paired and unpaired comparisons

Give the new recipe a true quality 0.4 above the baseline, and compare the two the usual way: eight runs of each, on whatever seeds came to hand.

```text
2. A recipe that really is 0.4 better, eight runs each
   baseline     69.72  70.96  69.93  68.89  70.04  69.26  71.03  68.74   (seeds 0-7)
   new          69.76  70.90  68.81  70.00  69.86  71.18  70.08  69.38   (seeds 8-15)
   UNPAIRED: difference of the two means +0.17, standard error 0.41 (0.4 standard errors)
```

The **standard error** (lesson 58) is the uncertainty of an average: the spread divided by the square root of the number of runs. A difference of 0.4 standard errors is nothing. The improvement is real, and sixteen runs could not see it.

Now run the new recipe on the same seeds as the baseline, and look at each seed's difference:

```python
differences = new_same_seeds - base                         # one difference per seed
```

```text
   new          70.18  71.49  70.15  69.35  70.35  69.76  71.62  69.80   (seeds 0-7 again)
   difference    0.47   0.53   0.22   0.45   0.32   0.50   0.58   1.06
   PAIRED:   mean of the differences    +0.52, standard error 0.09 (5.8 standard errors)
```

Every one of the eight differences is positive. The scores still wander between 69 and 72, but the two recipes wander together, because the seed's contribution is in both and cancels when we subtract. This is a **paired comparison**: each run of the new recipe is matched with a run of the baseline that shares everything except the change. The **unpaired** comparison had to see 0.4 through noise of about 1; the paired one sees it through noise of a few tenths.

How much pairing helps depends on how much of the noise the pair shares, and here the simulation is generous. In real training, two recipes started from the same seed can drift apart quickly, and pairing by seed sometimes buys little. Pairing on the evaluation side, both models answering the same questions, nearly always buys a great deal (exercise 3). You can measure it: if the differences spread much less than the scores do, pairing is working.

## The bootstrap: a confidence interval from scratch

"+0.52" is an estimate. How far might the truth be from it? A **confidence interval** is a range computed from the data by a procedure that, across many repeated experiments, would contain the true value in a stated share of them, usually 95%.

Textbook formulas for it assume the data follow a bell curve. The **bootstrap**, introduced by the statistician Bradley Efron in 1979, assumes almost nothing and needs only a loop. The idea: we cannot repeat the experiment thousands of times to see how the average varies, but we can imitate that using the data itself. Draw eight values from our eight differences at random, **with replacement** (so some appear twice and some not at all), and take their mean. Do it ten thousand times. The middle 95% of those means is the interval.

```python
def bootstrap_interval(values, n_resamples=10000, seed=0):
    """95% interval for the mean of `values`. Draw len(values) of them at random
    WITH replacement, take the mean, repeat; report the middle 95% of those means."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(values), size=(n_resamples, len(values)))
    means = values[picks].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])
```

```text
3. Bootstrap 95% confidence interval for the improvement
   paired differences (8 seeds): +0.52, interval [+0.37, +0.69] -> excludes zero
   a true gain of 0.1, 1000 seeds:  +0.08, interval [+0.05, +0.10] -> excludes zero. Whether 0.1 matters is not a statistical question.
```

The interval runs from 0.37 to 0.69. It excludes zero, and it contains the true 0.4. One caution: with as few as eight values the bootstrap tends to give an interval that is somewhat too narrow, because eight values cannot show the full range of what might have happened. Treat it as the least uncertainty you have.

## Effect size is not significance

The second line of that output is a warning. A result is called **statistically significant** when it would be unlikely to arise from noise alone; an interval that excludes zero is one way of saying so. The **effect size** is how big the difference is. They are different questions, and they come apart in both directions.

With a thousand runs, a gain of 0.1 is unmistakably not zero. Whether 0.1 is worth a more complicated recipe is a judgement about cost and benefit that no statistic can make. In the other direction, the unpaired comparison above found "no significant difference" for a real gain of 0.4. That was the experiment's failure, not evidence of no effect. Always report the size and its interval, not just a verdict.

## How many runs? Power

**Power** is the chance that your experiment detects an effect of the size you care about, if it is really there. It can be worked out before spending anything, by simulating the experiment many times:

```text
4. Out of 4000 simulated experiments, how often does 'gain > 2 standard errors' fire?
   seeds    real +0.4, unpaired   real +0.4, paired   NO real gain, paired (false alarm)
       3                   12%                 47%                  9.4%
       5                   12%                 59%                  6.6%
       8                   12%                 75%                  4.5%
      20                   22%                 98%                  3.8%
      50                   48%                100%                  2.3%
```

With three paired seeds, a real 0.4 is caught less than half the time. Eight seeds give 75%, twenty give 98%. The unpaired design needs fifty seeds per side to reach a coin toss. A common target is 80%: an experiment with less power than that will often miss what it was built to find, and the miss will be mistaken for "it does not work".

The last column is the other kind of error. When there is no gain at all, the rule "more than two standard errors" should fire about 2% of the time. With three seeds it fires 9% of the time, because a standard error estimated from three numbers is itself unreliable. Very few runs make you both blind and jumpy.

## The garden of forking paths

Now the most common way honest researchers produce false results. Suppose our explorer tries twenty variants of the recipe, and suppose none of them makes any real difference.

```python
for variant in range(1, 21):                      # every variant has the baseline's true quality
    d = runs(BASELINE, search_seeds, recipe_id=variant) - base5
    results.append((d.mean() / (d.std(ddof=1) / np.sqrt(5)), d.mean(), variant))
```

```text
5. Twenty variants with NO real difference, five paired seeds each. The top three:
   variant 20: +0.40 (3.9 standard errors)
   variant 15: +0.25 (3.4 standard errors)
   variant 16: +0.43 (3.3 standard errors)
   variants that scored above the baseline: 18 of 20 (they all share the same five baseline runs)
   variant 20 again, on five FRESH seeds: +0.06 (0.6 standard errors)
   searches whose best variant clears 2 standard errors: 41%
   bar the best of 20 must clear to be wrong only 5% of the time: 5.1 standard errors
```

Variant 20 shows a gain of 0.40 at 3.9 standard errors, paired: by every rule so far, a finding. It is the size of the real improvement in section 2, and it is pure noise. Run again on seeds that played no part in choosing it, the gain is 0.06.

Nothing dishonest happened. Each comparison was done properly. The fault is in the selection: the best of twenty noisy numbers is not a typical noisy number. The seeds for this illustration were picked to show a bad case, and the next line says how ordinary it is: in 41% of such searches the winner clears two standard errors. Notice also that 18 of 20 variants "beat" the baseline. They all share the same five baseline runs, which happened to come out low. When nearly everything beats the baseline, suspect the baseline's luck.

The statisticians Andrew Gelman and Eric Loken named the wider problem the **garden of forking paths**. It is not only variants. Every choice made after seeing results is a fork: which metric to report, which checkpoint, which subset of the test set, when to stop adding seeds. Take the fork that looks best at each one and you have run many experiments while reporting one.

There are three remedies, in order of usefulness.

*   **A confirmation run.** Choose the winner on one set of seeds, then test only that winner on fresh seeds (and fresh evaluation data, if that was part of the choosing). One planned test needs no correction.
*   **Correct for the number of things tried.** If you tried twenty, each one must clear a higher bar. The simplest rule, the **Bonferroni correction**, divides the false-alarm rate you will accept by the number of tries. The last line of the output finds the bar by simulation: 5.1 standard errors, not 2.
*   **Decide the analysis beforehand.** Write down the metric, the comparison and the number of seeds before running. What is fixed in advance cannot fork.

## Tune the baseline as hard as the method

A special fork deserves its own heading because it is so common: the new method is tuned and the baseline is not. Every hour spent adjusting the new recipe's learning rate is a search, and a search finds gains whether or not they are there. The fair comparison gives both sides the same search: the same settings explored, the same number of trials, chosen on the same validation data. If the baseline improves by as much when it is tuned, the finding was "tuning helps".

## Ablations, and what they cannot tell you when parts interact

An **ablation** (lesson 58) removes one part of a recipe to see what that part contributes. Suppose the full recipe has two parts, warm-up and a higher learning rate, and the truth in our simulated world is that they need each other: a higher learning rate alone makes training unstable and costs a point, warm-up alone adds little, and together they add two points.

```text
6. A recipe with two parts, every combination measured on the same eight seeds
                       learning rate as before   higher learning rate
   no warm-up                            69.82                  69.02
   warm-up                               69.99                  71.84
   full recipe against baseline:           +2.02
   ablation, remove warm-up from full:     -2.82
   ablation, remove higher rate from full: -1.85   (the two losses add up to 4.67, not 2.02)
   add warm-up alone to baseline:          +0.18
   add higher rate alone to baseline:      -0.80
   interaction (full - both singles + baseline): +2.65
```

Remove either part from the full recipe and most or all of the gain goes: each ablation says "this part is essential", and the two losses add up to more than twice the gain there was to lose. Add either part alone to the baseline and it looks useless or harmful. Both readings are correct, and neither answers "how much does warm-up contribute?", because the question has no answer when parts **interact**: the effect of one depends on whether the other is present.

So read one-at-a-time ablations as statements about the full recipe ("it needs this part"), not as a budget of contributions. When you suspect two parts interact, measure all four combinations, as the table does. With many parts the combinations multiply beyond any budget, and you have to choose which interactions are worth checking.

## Negative results, common mistakes, and scale

Write down what did not work, with the same care as what did: the hypothesis, the runs, the interval. A **negative result** with good power ("eight paired seeds, 75% power for 0.4, interval from -0.1 to +0.2") saves the next person a month. One with poor power says only that you did not look hard enough, and should say so.

The mistakes to watch for:

*   **Comparing one run with one run.** The most common, and lesson 58's subject.
*   **Choosing after looking.** The metric, the checkpoint, the subset, the winner.
*   **Reporting the search as the test.** The number that picked the winner is not the number to publish.
*   **Stopping when it looks good.** Adding seeds until the interval excludes zero, then stopping, is another fork.
*   **Reading "not significant" as "no effect".**

You know a design is sound when you can say, before running it, what result would make you drop the hunch.

When is all this too much? When the effect is far larger than the noise (a change that takes accuracy from 60 to 85 needs no bootstrap) and for quick exploration, provided you treat what you find as a hunch to confirm, not a result.

At the scale of a large model the arithmetic changes and the logic does not. A training run that costs weeks cannot be repeated twenty times, so laboratories test ideas on smaller models and shorter runs, accept that an effect seen small may not hold at full size, and lean on what is cheap to repeat: evaluation on many examples with paired comparisons and intervals over those examples. A simulated world like ours is also kinder than a real one. Real noise is not bell-shaped, is not the same size for every recipe, and does not announce which part of it the seed controls.

## Where this leads

Our explorer can now set a trap for their own hunch and read the result honestly. The next question is one of scale. Lesson 97 takes out the calculator and asks, from the reader's own arithmetic, what building a large frontier model takes in compute, data, people and money, and what remains open to someone with none of those.

---

*"Decide what would change your mind before you look; afterwards, everything looks like confirmation."*

**End of Lesson 96**

---
