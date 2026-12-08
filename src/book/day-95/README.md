
# Lesson 95: Reading a research paper and reproducing it

## A map drawn by someone else

Our explorer has reached the edge of the charted country. Beyond this point the only maps are the ones other travellers have drawn, and travellers differ: some surveyed every ridge twice, some sketched a valley from one clear afternoon, and a few drew the mountain they hoped to find. A research paper is such a map. This lesson is about reading one the way a practitioner does, and then about the only test of a map that settles anything: walking the ground yourself.

The second half does that for real. We take a well-known published result, build the smallest experiment that could show it, and report honestly which parts came out and which did not.

## Three passes, not one reading

Reading a paper from the first word to the last, once, is the slowest way to understand it. Practitioners read in passes, and each pass answers one question.

**Pass one: what is claimed?** Ten minutes. Read the title, the abstract, the figures with their captions, and the conclusion. Then write one sentence of the form "they show that X improves Y by about Z, measured on W". If you cannot write it, the paper has no single claim, or you have not found it yet. Most papers contain one claim that matters and several that decorate it.

**Pass two: what is the evidence?** Go to the figures and tables before the prose. The prose is the authors' account of what the evidence means; the tables are the evidence. For each one, ask four things. What is on the axes or in the columns? What is being compared with what? How many runs stand behind each number, and is there any sign of the spread between them (lesson 58)? And how large is the difference next to that spread? Only then read the text, to see whether its words claim more than its tables hold.

**Pass three: would I believe it?** Rebuild the argument yourself. Imagine running the experiment: what would you need to know that the paper does not say? What else could have produced the same table? This pass is slow, and most papers do not deserve it. Give it to the few you intend to build on.

## Where weaknesses hide

Weak papers are seldom dishonest. They are optimistic in the same few places, and you can learn to look there first.

*   **An untuned baseline.** The new method was tuned for weeks; the method it beats was run once with default settings. Look for a sentence saying the baseline's settings were searched as carefully. If it is missing, the gain may measure effort, not the idea.
*   **A single seed.** Lesson 58 showed identical runs differing by several points. A gain smaller than that spread, reported from one run, is a coin toss with a table around it.
*   **A chosen subset of benchmarks.** Ask which standard tests are absent. Results are sometimes reported where the method wins.
*   **Missing ablations.** The method has five parts and the paper shows only all five together. Which part does the work? Often one, and often the least novel.
*   **One scale.** The effect is shown at one model size or one dataset size. Many effects shrink, vanish or reverse as models grow, and a few appear only then.
*   **A leaky test.** The test data, or something close to it, was available during training or tuning (lesson 61 called this contamination).

What marks a result worth building on? The effect is large next to the noise. It holds across several settings, not one. The mechanism is simple enough to state. The authors say what did not work. And, above all, someone else has reproduced it.

## Reproduction: the real test of understanding

**Reproducing** a paper means obtaining its result again with your own hands. It is the strongest test of two things at once: whether the claim is true, and whether you understood it. A description you cannot turn into code was not a description. The routine has five steps.

1.  **Choose the smallest experiment that would show the claim.** Not the paper's largest table: the cheapest setting in which the claim, if true, must appear.
2.  **Build the baseline first.** Until the plain version gives sensible numbers in your code, a strange result from the new method tells you nothing.
3.  **Match the details that matter.** You cannot match everything. Decide which details the claim depends on and get those right.
4.  **Decide in advance what counts as "reproduced".** You will not match the paper's numbers, and you should not expect to. Write down beforehand the pattern that must appear, with sizes, so that you cannot talk yourself into it afterwards.
5.  **Write down what differed.** Your data, your scale, your shortcuts, and every place your result departs from theirs.

## The claim we will reproduce

Day 5 taught a rule: as a model gets more adjustable numbers, its error on new data first falls and then rises, because a large model starts fitting noise. In 2019 Belkin, Hsu, Ma and Mandal published a paper arguing that this U shape is only the left half of the picture. Keep enlarging the model and the test error **peaks** at the point where the model is just large enough to fit the training data exactly, called the **interpolation threshold**, and beyond it the error **falls again**. They named the curve **double descent**, and reported that the second descent typically ends below the best point of the first. Peaks of this kind had been noticed before in simple models; this paper gave the picture its name, and later work by others found the same shape in deep networks.

One sentence, as pass one demands: test error is highest where the number of parameters equals the number of training points, and falls on both sides.

## The smallest experiment that could show it

One of the paper's demonstrations used **random features**: pass the inputs through a fixed, random, never-trained layer, and fit only the output weights. That is cheap enough for us. We use 40 noisy training points from a hidden function of five inputs, and `p` random cosine features:

```python
    directions = rng.normal(size=(n_features, N_INPUTS)) * bandwidth
    shifts = rng.uniform(0, 2 * np.pi, size=n_features)
    F_train = np.cos(X_train @ directions.T + shifts)
```

The output weights are fitted by **least squares**: choose the weights that make the sum of squared errors on the training points as small as possible. It is the linear regression of Day 3 with `p` input columns. With fewer features than training points there is one best fit. With more features than points there are infinitely many weight vectors that fit every training point exactly, and a detail starts to matter: which one? The paper's choice, and ours, is the **minimum-norm** solution: of all the exact fits, the one whose weights have the smallest length.

```python
def fit_min_norm(F, y):
    """Least squares. With more features than rows, lstsq returns the
    solution of smallest length among all that fit the rows exactly."""
    return np.linalg.lstsq(F, y, rcond=None)[0]
```

This is one of the details that matter. A different rule for choosing among exact fits gives a different curve. The whole experiment is then one loop, using the first `p` features of a larger bank:

```python
    for p in sizes:
        weights = fit_min_norm(F_train[:, :p], y_train)
        train.append(np.mean((F_train[:, :p] @ weights - y_train) ** 2))
        test.append(np.mean((F_test[:, :p] @ weights - y_test) ** 2))
```

Before the first run, the criteria went into the file's opening comment. With `n` training points:

*   A. training error reaches zero at `p = n` and stays there;
*   B. test error is highest at `p = n`, at least 10 times its best earlier value;
*   C. past the peak, test error falls every time `p` grows;
*   D. the peak follows `n`: with 20 points it sits at `p = 20`, with 80 at `p = 80`;
*   E. the largest model ends clearly below the best small model, by at least a fifth.

D is there because of the "one scale" weakness above. If the peak stayed at 40 when the data changed, we would have found a quirk of our setup, not the paper's effect.

## Baseline first

```text
1. Baselines (test error = mean squared error, median of 20 seeds)
   always predict the training mean      0.751
   straight-line fit on the 5 raw inputs 0.213
```

Two numbers to hold everything else against. A model scoring near 0.75 has learned nothing. And keep the second line in mind; it comes back at the end.

## The result

Each row below is the same experiment at a different model size, repeated on 20 seeds. A seed here changes everything random: the hidden function, the data, the noise and the features.

```text
2. Test error against number of features p, with n = 40 training points
   features p   train error   test: median of 20   mean of 20    seed 0    seed 1
            2         0.654                0.764          0.8     0.428     0.578
            5         0.495                0.625        0.647     0.359     0.588
           10         0.275                0.506        0.581     0.179      0.75
           20         0.068                0.476        0.588    0.0894     0.324
           30         0.022                0.746         1.03     0.333     0.831
           36         0.006                4.071         4.42       1.2      4.25
           40         0.000               59.495          263      69.6      27.5   <-- p = n
           44         0.000                7.134         10.2      5.95      5.41
           50         0.000                3.678         5.04      2.02      3.42
           60         0.000                2.155         2.62      1.25      1.95
           80         0.000                1.282         1.51     0.629     0.973
          120         0.000                0.779        0.997     0.545     0.598
          160         0.000                0.740        0.844     0.428     0.559
          320         0.000                0.473        0.575     0.289     0.485
          640         0.000                0.425        0.487     0.279      0.43
```

Read the median column downwards. From 2 to 20 features the error falls, and by 30 it has begun to rise: the classical U. Then, at exactly 40 features, it leaps to more than a hundred times its best value. Past 40 it falls at every step, and at 640 features, sixteen times as many adjustable numbers as training points, it is back level with the best small model.

Why a peak there? At `p = n` there is exactly one weight vector that passes through all 40 noisy points, and the model must take it however contorted it is. Fitting the noise exactly with no room to spare needs very large weights, and large weights swing wildly between the training points. With more features there are many exact fits, and the minimum-norm rule picks the gentlest one. The more features, the gentler it can be.

Notice the mean column at the peak: 263, against a median of 59. A few seeds with enormous errors dominate an average. That is why the table reports the median, and it is something to check in any paper that reports means of a quantity that can explode.

## One seed, and another scale

```text
3. One seed at a time
   seeds whose highest test error is at p = n: 19 of 20
   height of that peak across seeds: lowest 3.38, median 59.5, highest 1.85e+03
   seeds where the largest model beats that seed's best small model: 10 of 20
```

A single seed would nearly always have shown the peak in the right place, so the existence of the peak is robust. Its height is not: it ranges from 3 to nearly 2,000. Anyone quoting "the error rises to 70 at the threshold" from seed 0 would be quoting an accident. And on the question of whether the large model beats the small one, a single seed would have said yes ten times in twenty: a coin toss.

```text
4. Change the number of training points: where is the peak now?
   n = 20: median test error is highest at p = 20 (23.2)
   n = 80: median test error is highest at p = 80 (450)
```

The peak moves with the data, as the claim says it must.

## The verdict, and what differed

```text
5. Checked against what we wrote down in advance
   A. train error zero from p = n on:        yes
   B. peak at p = n, 10x best small model:   yes (peak 59.5 against 0.476)
   C. falls every step past the peak:        yes
   D. peak follows n:                        yes
   E. largest model clearly below best small: NO (0.425 against 0.476)
```

Four of five. The shape of the curve reproduces completely. The stronger statement, that the far end beats the classical sweet spot, does not: here the far end is only slightly ahead. Having written E down first, we cannot now call 0.425 against 0.476 a clear win: it is a gain of about a tenth, and we asked for a fifth. But a failed criterion is a question, not a verdict, so the file changes one detail it had fixed without much thought, the width of the random features:

```text
6. Criterion E again, for three feature bandwidths (median of 20 seeds)
   bandwidth   best small model   largest model (p = 640)
         0.3              0.337           1.387
         0.5              0.476           0.425
         0.7              0.753           0.279
```

The answer to E runs from a clear no to a clear yes depending on a setting the one-sentence claim never mentions. Look also at where the large model wins: at bandwidth 0.7 the best small model scores 0.753, no better than predicting the mean, so the large model's victory there is over a weak opponent. That is what a result which is real but conditional looks like. It also shows how a careless reproduction goes wrong in either direction: stop at bandwidth 0.7 and report "confirmed", or at 0.3 and report "refuted".

Now the baseline's second line. A straight-line fit scored 0.213. Not one random-feature model in either table, small or large, matches it. Double descent is a claim about the shape of a curve, and we reproduced the shape. It was never a claim that these models are good for this problem, and without the baseline we might have left believing they were.

**What differed**, for the record. The paper used real datasets with thousands of examples and several model families; we used synthetic data, 40 points, regression with squared error, and one family. Our test set is 300 noise-free points. Our criteria and thresholds are our own. We fixed the bandwidth before looking and then found it matters.

## Common mistakes, and how to know you have understood

*   **Starting with the full system.** If the claim cannot be made to appear in a small setting, a large one will only hide why.
*   **Skipping the baseline.** Every number above needed the two baseline lines to mean anything.
*   **Deciding what counts after seeing the result.** With no criteria written down, 0.425 against 0.476 becomes "confirmed".
*   **Tuning until it matches.** Trying settings until the paper's number appears, then reporting only that one, reproduces nothing. Our bandwidth table reports all three.
*   **Treating a failure to match as a refutation.** First suspect your own code, then the details you did not match, and only then the paper.

You have understood a paper when you can state its claim in a sentence, name the experiment that would embarrass it, and predict roughly what happens when one detail changes.

When not to reproduce: when you only need to use a method that is already released, widely replicated and not the foundation of your own work. And when the full result is beyond your budget, reproduce a small version or one key ablation instead of nothing.

Here the toy and the real thing part. A laboratory reproducing a result about large models cannot run twenty seeds of anything. It starts from released code and weights where they exist, reproduces the baseline's published number in its own code before changing anything, and uses small models as stand-ins, knowing that an effect seen small may not survive at scale. The five steps are the same. The cost of each is not.

## Where this leads

Our explorer can now test someone else's map against the ground. The next map will be their own. Lesson 96 turns a hunch into an experiment that could prove it wrong: a hypothesis with a size attached, the right control, and statistics honest enough to survive the twenty variants that every researcher is tempted to try.

---

*"Trust the map as far as you have walked it, and mark in your own hand where the ground disagreed."*

**End of Lesson 95**

---
