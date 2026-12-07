
# Lesson 58: Running experiments: reproducibility, tracking and ablations

## Two notebooks from the same mountain

Two explorers climb the same peak by two routes and come down arguing about which was faster. One timed a single ascent on a fine day. The other climbed each route five times, in whatever weather came, and wrote down every time, including the bad ones. Only one of them knows anything about the routes. The other knows about one day's weather.

Machine learning has the same weather. Train the same model twice with different random numbers and you get two different scores. Until you know how far apart those scores usually are, you cannot say whether a change you made helped. Lesson 57 was about getting a network to work. This lesson is about what comes next: finding out, honestly, whether one version is better than another, and keeping records good enough that you can still answer that question a month later.

## The model, and what a seed is

One small network is used throughout: the 8 by 8 digits again, 64 inputs, one hidden layer of 32 ReLU units, 10 outputs, trained for 100 steps of gradient descent with momentum (Lesson 36). The data is split once into 800 training examples, 500 for validation and 497 for a final test, and the split never changes. Everything about a run is described by a small dictionary of settings, its **configuration**, and one more number:

```python
BASELINE = dict(hidden=32, learning_rate=0.1, momentum=0.9, weight_decay=1e-4,
                scale_inputs=True, steps=100)


def run(config, seed):
    """Train one small network. The seed decides the starting weights and the order
    of the batches, and nothing else. Returns validation and test accuracy."""
    c = {**BASELINE, **config}
    rng = np.random.default_rng(seed)
```

The numbers a computer calls random come from a formula that produces a long, scrambled sequence. The **seed** is where the sequence starts. The same seed gives the same sequence, so the same starting weights and the same batches in the same order, so the same result:

```text
1. Reproducibility: the same seed gives exactly the same result
   seed 0: 0.9540   seed 0 again: 0.9540   seed 1: 0.9440
```

## Why results still vary

Fixing the seed makes a run **reproducible**: you, or someone else, can get the same number again. That is essential for debugging, where a bug that appears one run in five is far harder to catch. Two cautions go with it.

First, a seed controls less than you would hope outside a toy. In a framework there are usually several random number generators (Python's, numpy's, the framework's own, one per data-loading process), and each needs its seed. On a GPU some operations add up numbers in an order that can differ from run to run, and floating-point addition gives slightly different answers in different orders. Those tiny differences grow over thousands of training steps. A change of hardware or library version can change results too. Frameworks offer a deterministic mode that removes much of this, at some cost in speed. Expect identical results on the same machine with the same software, and be pleased, not surprised, if you get them elsewhere.

Second, and more important: a fixed seed makes a result repeatable. It does not make it representative. Seed 0 gave 95.4% and seed 1 gave 94.4%. Neither is "the" accuracy of this model.

## Run-to-run variance: ten seeds

So run it ten times, changing nothing but the seed.

```text
2. Ten seeds, nothing else changed (validation accuracy, %)
    95.4   94.4   91.6   93.2   92.4   94.6   95.0   94.6   94.6   93.0
   mean 93.88, standard deviation 1.25, lowest 91.6, highest 95.4
   for scale: measuring ANY fixed model on 500 examples is uncertain by about 1.07 points
```

Identical code, identical data, identical settings, and the results span almost four points. The **standard deviation**, 1.25 points, is the typical distance of one run from the average. This is **run-to-run variance**, and it is the weather of our mountain.

The last line is a second source of doubt. Even one fixed model, with no training randomness at all, is being measured on only 500 examples, and a different 500 would give a different score. For an accuracy `p` measured on `n` examples that uncertainty is about `sqrt(p * (1 - p) / n)`, here about one point. Small validation sets are blunt rulers.

## An improvement inside the noise, and one outside it

A colleague reports: "I raised the learning rate from 0.1 to 0.2 and accuracy went up by two points." Here is the same comparison on ten seeds.

```text
3. A claimed improvement: raise the learning rate from 0.1 to 0.2
   baseline    95.4   94.4   91.6   93.2   92.4   94.6   95.0   94.6   94.6   93.0
   lr 0.2      95.4   92.8   93.4   93.8   91.8   94.8   95.2   95.0   94.6   95.0
   difference   0.0   -1.6    1.8    0.6   -0.6    0.2    0.2    0.4    0.0    2.0
   one run each, seed 9: +2.0 points.   One run each, seed 1: -1.6 points.
   ten runs each: 93.88 -> 94.18, a difference of +0.30 with standard error 0.55 (0.6 standard errors)
```

The colleague was telling the truth. With seed 9 the change is worth two points. With seed 1 it costs 1.6. Whoever ran one seed got a story, and which story depended on the seed.

To judge the averages we need to know how uncertain they are. The mean of `n` runs is steadier than a single run: its uncertainty, the **standard error**, is the standard deviation divided by `sqrt(n)`. For the difference between two means the two uncertainties combine:

```python
    difference = changed.mean() - baseline.mean()
    # Standard error of a difference between two means of n runs each.
    error = np.sqrt(baseline.var(ddof=1) / len(baseline) + changed.var(ddof=1) / len(changed))
```

A common rough rule: do not believe a difference smaller than about two standard errors. Here the difference is +0.30 and its standard error is 0.55. This "improvement" is well inside the noise. Compare a second claim:

```text
4. Another claimed improvement: widen the hidden layer from 32 to 48 units
   baseline    95.4   94.4   91.6   93.2   92.4   94.6   95.0   94.6   94.6   93.0
   hidden 48   96.2   96.0   95.8   93.2   95.8   95.8   95.8   96.0   95.0   94.8
   difference   0.8    1.6    4.2    0.0    3.4    1.2    0.8    1.4    0.4    1.8
   one run each, seed 2: +4.2 points.   One run each, seed 3: +0.0 points.
   ten runs each: 93.88 -> 95.44, a difference of +1.56 with standard error 0.49 (3.2 standard errors)
```

This one is 3.2 standard errors, and not one of the ten differences is negative. It is probably real. Notice that even here a single pair of runs could have reported anything from no gain to 4.2 points. The size of an effect needs several seeds just as much as its existence does. The two-standard-error rule is a guide, not a law: it assumes the runs are independent and roughly bell-shaped, and it will be wrong some of the time.

## How many seeds do you need?

It depends on how small a difference you are trying to see. The file turns the measured spread into a table:

```text
5. How many seeds? Smallest difference you can trust (2 standard errors),
   if each side's runs spread by 1.25 points:
     2 seeds per side: 2.50 points
     3 seeds per side: 2.04 points
     5 seeds per side: 1.58 points
    10 seeds per side: 1.12 points
    20 seeds per side: 0.79 points
    50 seeds per side: 0.50 points
```

A five-point effect shows up with two or three seeds. A half-point effect needs about fifty per side, because the uncertainty shrinks only with the square root of the number of runs: four times the runs for half the noise. So measure the spread first, with five or ten runs of your baseline, and then decide which differences are worth chasing. The answer is often that the effect you hoped to detect is too small to see at a price you can pay, which is useful to know before you start.

## One change at a time: baselines and ablations

A comparison has two sides, and the other side is the **baseline**: the simplest reasonable version, which every new idea must beat. A baseline you can trust is one you ran yourself, in the same code, on the same data, with the same number of seeds, and tuned with as much care as the new method. A new method tuned for a week against a baseline run once with default settings will usually win, and the win will mean nothing.

Then change one thing at a time. If you change the learning rate, the width and the number of steps together and the score rises, you have learned that some mixture of three things helped, and you do not know which.

An **ablation** applies the same rule in reverse. Take the full recipe, remove one ingredient, and measure what is lost. The second file, `ablations_and_search.py`, does it for five ingredients:

```python
ABLATIONS = {"full recipe": {},
             "no momentum": dict(momentum=0.0),
             "no input scaling": dict(scale_inputs=False),
             "no weight decay": dict(weight_decay=0.0),
             "8 hidden units, not 32": dict(hidden=8),
             "50 steps, not 100": dict(steps=50)}
```

```text
2. Ablation: validation accuracy (%) over 5 seeds, one ingredient removed per row
                         mean    std   min   max  change
name
full recipe             93.40   1.52  91.6  95.4    0.00
no momentum             80.36   4.52  75.2  86.6  -13.04
no input scaling        32.12  23.38   8.4  62.0  -61.28
no weight decay         93.36   1.65  91.2  95.4   -0.04
8 hidden units, not 32  88.84   3.28  84.2  92.0   -4.56
50 steps, not 100       91.20   1.51  89.4  92.8   -2.20
```

Input scaling is worth 61 points, momentum 13, the width 4.6. Weight decay is worth nothing measurable: -0.04, in a table whose rows spread by 1.5. It was in the recipe by habit. That is the most common finding of an honest ablation, and the reason to run one: recipes collect ingredients that nobody has tested, and each one is a setting somebody will later waste time tuning. One limit: an ablation measures what each ingredient adds given all the others. Two ingredients that only help together would each look essential, and two that do the same job would each look useless.

## Write every run down

You will run far more experiments than you remember. The habit that saves you is mechanical: no run happens without one row being added to a log, holding everything needed to repeat it and everything that came out.

```python
def record(experiment, name, config, seed):
    """Run once and append ONE row to the log: what was run, and what came out."""
    val, test = run(config, seed)
    log.append({"experiment": experiment, "name": name, **BASELINE, **config,
                "seed": seed, "val": round(100 * val, 2), "test": round(100 * test, 2)})
    return val
```

```text
1. The log is a table: one row per run (first three rows)
experiment        name  hidden  learning_rate  momentum  weight_decay  scale_inputs  steps  seed  val  test
  ablation full recipe      32            0.1       0.9        0.0001          True    100     0 95.4 96.78
  ablation full recipe      32            0.1       0.9        0.0001          True    100     1 94.4 96.18
  ablation full recipe      32            0.1       0.9        0.0001          True    100     2 91.6 93.96
```

The row stores the complete configuration, not only what was changed, so it still makes sense after the defaults change. A list of dictionaries and a pandas table (Lesson 31) are enough to learn the habit. The ablation table above is one `groupby` on this log, and a question you did not think of at the time can be asked of it later. A real log also records the version of the code (the commit), the version of the data, and the date. Teams use experiment-tracking tools that do this automatically and add charts of every measurement during training; they are a more convenient form of the same table. The discipline matters more than the tool.

## Searching for hyperparameters: grid, random, and the log scale

The settings you choose, as opposed to the weights the model learns, are **hyperparameters**. Suppose we can afford nine runs to choose a learning rate and a weight decay.

A **grid search** takes three values of each and tries all nine combinations. A **random search** draws nine pairs at random from the same ranges.

```text
3. Search for learning rate and weight decay with 9 runs
   grid, lr in 0.001, 0.03, 1     best 90.8 at lr 0.032, decay 1e-02   (3 learning rates tried)
   grid, lr in 0.003, 0.03, 0.3   best 96.4 at lr 0.300, decay 1e-04   (3 learning rates tried)
   random, log scale (draw 1)     best 95.8 at lr 0.116, decay 6e-06   (9 learning rates tried)
   random, log scale (draw 2)     best 95.2 at lr 0.261, decay 5e-04   (9 learning rates tried)
   random, log scale (draw 3)     best 95.8 at lr 0.218, decay 1e-04   (9 learning rates tried)
   random, log scale (draw 4)     best 96.4 at lr 0.374, decay 3e-06   (9 learning rates tried)
```

The ablation told us that weight decay hardly matters here and, from Lesson 36, the learning rate matters most. A grid spends its nine runs on only three learning rates, each repeated with three weight decays that make little difference. If none of the three lands in the good region, as in the first grid, the search fails. If one does, as in the second, it succeeds. Random search tries nine different learning rates with the same budget, and all four draws came within about a point of the best score found. This is the argument of a well-known 2012 paper by James Bergstra and Yoshua Bengio: when only some hyperparameters matter, and you do not know which, random search covers the important ones better. It is not that a grid can never win. A well-placed grid won here. It is that a grid has to be lucky about where you put it.

The learning rates were drawn on a **log scale**: the exponent was drawn evenly, so that 0.001 to 0.01 gets as many draws as 0.1 to 1.

```python
    draws = [(10 ** rng.uniform(-3, 0), 10 ** rng.uniform(-6, -2)) for _ in range(9)]
```

```text
4. Share of 1,000 draws that fall below 0.1:  linear scale 9%,  log scale 68%
```

Drawn evenly between 0.001 and 1, nine values in ten are above 0.1, and the two lower factors of ten are almost never tried. Use a log scale for any setting whose sensible values span several factors of ten.

One warning: each configuration in these searches was run with one seed. The winning score is the highest of nine noisy numbers. Exercise 4 confirms a search winner on fresh seeds, and finds that a promised 96.4 becomes 93.5.

## The validation set wears out

That warning is a general law. Train the baseline 30 times, pick the run with the best validation score, and look at how the winner does on the test set, which played no part in choosing.

```text
6. Pick the best of 30 identical runs by validation accuracy, then check the test set
   average run:     validation 94.27   test 95.29
   winner (seed 27): validation 96.00   test 95.98
   the winner's lead over the average: +1.73 on validation, +0.69 on test
```

The winner leads the average by 1.73 points on validation and by 0.69 on test. Part of its lead was real: it was a slightly better-trained model. More than half was luck with those particular 500 validation examples, and luck does not carry over. (The test set also happens to be about a point easier than the validation set. That is the blunt ruler again.)

Every choice made by looking at the validation score, a learning rate, a stopping epoch, a seed, an architecture, uses it up a little in this way. After hundreds of choices the best validation score you have ever seen is an optimistic estimate of real performance. That is what Lesson 36's three sets are for: the test set is looked at once, at the end, for the few results you will report. If you find yourself choosing between models by their test scores, it has become a second validation set and you need a new test set.

## Common mistakes, and what changes at scale

*   **Reporting the best seed.** Report the mean and the spread over all the seeds you ran, and say how many there were.
*   **Comparing against a weak baseline**, or against a number copied from somewhere else, measured on other data with other code.
*   **Changing several things at once**, then crediting the one you care about.
*   **Unequal budgets.** A new method given twice the training steps or ten times the tuning has not been compared; it has been favoured.
*   **No record.** If you cannot say which settings produced a number, you do not have a result.

When is all this unnecessary? When the effect is enormous: nobody needs ten seeds to see that removing input scaling cost 61 points. And in early exploration, where single runs are fine for deciding what to look at next, as long as nothing is claimed until it has been repeated.

You know the practice is working when you can regenerate any number in your report from the log, when a colleague's "improvement" comes with its number of seeds attached, and when your test score at the end is close to what validation led you to expect.

At scale the arithmetic is the same and the prices are not. A large language model may take weeks on many machines, so ten seeds of the full run are out of reach. Published work copes in several ways: measuring seed variance on smaller models and shorter runs, using evaluation sets large enough that the measurement itself is steady, running ablations at reduced size, and treating small differences between single large runs with caution. The log matters even more, since no one can afford to repeat a run to find out what its settings were.

## Where this leads

With this lesson the explorer has the working methods of a deep learning engineer: a framework, an understanding of why deep networks train, a way to debug them and a way to compare them. The next stretch of the journey builds a language model's parts one at a time, beginning with the first thing that touches the text. Lesson 59 builds a tokeniser from scratch, using byte-pair encoding.

---

*"One ascent tells you about the weather; ten tell you about the mountain."*

**End of Lesson 58**

---
