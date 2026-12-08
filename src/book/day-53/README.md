
# Lesson 53: Probability and statistics for machine learning: uncertainty, likelihood and estimation

## Fifty soundings of the lake

Our explorer wants to know how deep a lake is, and has rope enough for fifty soundings. Fifty numbers come back. A second explorer, on another day, drops the rope in fifty other places and gets a slightly different average. Neither is lying. The lake has one depth profile; each of them saw a sample of it.

Machine learning lives in exactly this position. A model is trained on a sample of text, not on all text. It is tested on a few hundred questions, not on every question. Its output is a probability for each possible next token, and what it writes is a draw from those probabilities. To reason about any of this we need the mathematics of uncertainty: **probability**, which runs from a known process to the data it might produce, and **statistics**, which runs backwards from data to the process.

This lesson builds both by simulation, in `probability_and_estimation.py`. One thread runs through it: a model answers a question correctly with probability 0.8, and we see only 50 graded answers. What can we say about the model?

## Random variables and distributions

A **random variable** is a quantity whose value is decided by chance: whether the next answer is correct, which token comes next, how tall the next person through the door is. A **distribution** says which values are possible and how probable each is. Probabilities are numbers from 0 to 1, and over all possible values they add up to 1. Three distributions cover most of this course.

*   **Bernoulli.** Two outcomes, with one number `p` for the probability of the first. A graded answer is a Bernoulli variable: correct with probability 0.8.
*   **Categorical.** One of `K` outcomes, with a probability for each. This is the output of every classifier and every language model: the softmax of Lesson 39 produces a categorical distribution over the vocabulary, and sampling in Lesson 41 draws from it.
*   **Gaussian** (or normal). A continuous quantity that clusters around a **mean**, with a spread set by its **standard deviation**. It is the bell curve, and we will see below why it turns up so often.

To **sample** is to draw a value according to the distribution. Sampling many times and counting is the simplest way to see what a distribution means:

```python
P_CORRECT = 0.8                                    # the truth, which in real life we never see
answers = rng.random(50) < P_CORRECT               # 50 graded answers: True = correct (Bernoulli)
```

```text
   Bernoulli(0.8), 50 draws: 11110011100101110111111111001111111110011111101110  (38 correct)
   categorical [0.5  0.25 0.15 0.1 ], 10,000 draws: frequencies [0.499  0.25   0.1531 0.0979]
   Gaussian(170, 10), 10,000 draws: within 1 standard deviation 68.8%, within 2: 95.7%
```

The second and third lines show probability as a long-run frequency: over 10,000 draws the observed shares sit close to the probabilities, and a Gaussian puts about 68% of its draws within one standard deviation of the mean and about 95% within two. The first line is the one to remember. The true rate is 0.8, and our 50 answers contain 38 correct ones, which is 0.76. Those 50 answers are all we will be given.

## Expectation and variance

Two numbers summarise a distribution. The **expectation** (or expected value, or mean) is the average you would get over endlessly many draws. You compute it as a weighted sum: each possible value times its probability. The **variance** is the expected squared distance from the expectation, a measure of spread, and its square root is the **standard deviation**, which has the same units as the values themselves.

```python
lengths = np.array([len(t) for t in tokens])       # a number attached to each outcome: 3, 1, 3, 5
expected = (token_probs * lengths).sum()           # expectation = sum of probability * value
variance = (token_probs * (lengths - expected) ** 2).sum()
```

```text
   Bernoulli: expectation p = 0.8, variance p * (1 - p) = 0.16; from 100,000 samples: 0.802 and 0.159
   word length under the categorical: expectation 2.70, variance 1.31; from the 10,000 draws: 2.70 and 1.30
```

For a Bernoulli variable scored as 1 or 0, the expectation is `p` and the variance is `p * (1 - p)`. The second line shows a pattern that matters more than it looks: attach a number to each outcome (here, the length of each word) and take the probability-weighted sum. A training loss is an expectation of this kind, the expected surprise over the data, and Lesson 54 is built on that.

## Conditional probability and Bayes' rule

The **conditional probability** `P(A | B)`, read "the probability of A given B", is the probability of A among only those cases where B happened. It is not the same as `P(B | A)`, and confusing the two is the most common error in all of probability.

An honest example. A filter screens messages for harmful content. It catches 90% of harmful messages, and it wrongly flags 5% of harmless ones. One message in a hundred is harmful. A message has just been flagged. How likely is it to be harmful? Most people say about 90%.

**Bayes' rule** gives the answer: `P(harmful | flagged) = P(flagged | harmful) * P(harmful) / P(flagged)`. The number `P(harmful)`, 1% here, is the **base rate**: how common the thing is before any evidence.

```python
def posterior(base_rate, hit_rate=0.90, false_alarm_rate=0.05):
    """P(harmful | flagged) = P(flagged | harmful) * P(harmful) / P(flagged)"""
    flagged = hit_rate * base_rate + false_alarm_rate * (1 - base_rate)
    return hit_rate * base_rate / flagged
```

```text
   of 1,000,000 simulated messages: 9,948 harmful, 58,456 flagged, 8,923 both
   P(harmful | flagged): by counting 0.153, by Bayes' rule 0.154
   same filter, other base rates:  0.1% -> 0.018   20% -> 0.818
```

About 15%. The counts explain it with no formula. Of a million messages, about 10,000 are harmful and the filter catches roughly 9,000 of them. But 990,000 are harmless, and 5% of those is nearly 50,000 false alarms. The flagged pile holds about 58,000 messages, and only about 9,000 belong there.

The filter is not bad. The harmful messages are rare, so even a small false-alarm rate, applied to the huge harmless majority, swamps the true catches. The last line shows the same filter in other settings: at a base rate of 0.1% a flag means under 2%, and at 20% it means 82%. A classifier's precision is a property of the classifier *and* of where it is used. This is the same arithmetic as medical screening, and it returns whenever a later lesson tests for something rare.

## Independence, and why text is not independent

Two events are **independent** when knowing one tells you nothing about the other: `P(B | A) = P(B)`. Then, and only then, the probability of both is the product `P(A) * P(B)`.

```text
   two separate answers:  P(both correct) 0.640   P(a) * P(b) 0.641   P(b | a correct) 0.799   P(b) 0.800
   characters in a sentence:  P(next is 'h') 0.177   P(next is 'h' | previous is 't') 0.765   not independent
```

Answers to two unrelated questions are independent. Characters in a sentence are emphatically not: in the example's sentence, an "h" follows about one character in six overall, and three in four after a "t". That dependence is the whole subject of language modelling. When events are dependent, the probability of a sequence is still a product, but of conditional probabilities: the first token, times the second given the first, times the third given the first two, and so on. This is an identity, with no assumption in it, and it is what a language model computes: one conditional distribution at a time.

Independence is also an assumption that statistics leans on. Formulas for how uncertain a measurement is, including the ones below, assume that the examples were drawn independently. Fifty questions about the same paragraph are not fifty independent pieces of evidence.

## Likelihood: turning the question around

So far we knew the distribution and asked about data. Now turn it around. We have the data, 38 correct out of 50, and want the unknown `p`.

For any candidate `p`, we can compute the probability that this `p` would have produced exactly the answers we saw. Viewed as a function of `p`, with the data held fixed, that probability is called the **likelihood**. The **maximum likelihood estimate** (MLE) is the value of `p` that makes the observed data most probable.

Because the answers are independent, the likelihood is a product of 50 terms: `p` for each correct answer, `1 - p` for each wrong one. We always work with its logarithm, which turns the product into a sum:

```python
log_likelihood = k * np.log(grid) + (n - k) * np.log(1 - grid)          # log P(these 50 answers | p)
```

```text
   coin: log-likelihood at p = 0.5: -34.66   at p = 0.8: -27.79   highest at p = 0.76   correct / total = 0.76
   why logs: the likelihood itself is 1.1e-12 for 50 answers, and the product of 2,000 probabilities of 0.5 is 0.0
```

Trying 99 values of `p`, the log-likelihood peaks at 0.76, which is simply 38 / 50. Maximum likelihood has reproduced the obvious estimate, and that is the point: it is a general principle that gives the sensible answer in the simple case and still works when no obvious answer exists.

The second line shows why logs are not optional. The probability of any particular long sequence is astronomically small. Multiply 2,000 probabilities and a computer's floating-point number underflows to exactly 0.0. Sums of logs have no such problem. Since the log rises whenever its argument rises, the `p` that maximises the log-likelihood also maximises the likelihood. And since optimisers minimise, we flip the sign: the **negative log-likelihood** (NLL) is the quantity to make small.

The same recipe fits a Gaussian. Trying a grid of means and standard deviations on 200 of the Gaussian draws, the lowest NLL is at the sample's own mean and standard deviation:

```text
   Gaussian: lowest NLL on a grid at mean 169.3, std 9.35;   sample mean 169.26, sample std 9.35
```

Note that the estimate is 169.26 and 9.35, not the true 170 and 10. Maximum likelihood finds what best explains the sample, and the sample is not the truth.

## Maximum likelihood explains our loss functions

Here is the payoff. The two losses this course has leaned on since its first week are both negative log-likelihoods.

**Squared error is maximum likelihood under Gaussian noise.** Suppose the data follow a line plus Gaussian noise: `y = slope * x + noise`. The log of the Gaussian's formula contains `(y - prediction) ** 2`, so the NLL of the data, as a function of the slope, is the sum of squared errors (scaled by a constant) plus a term that does not depend on the slope at all.

```text
   line: slope with least squared error 2.447, slope with highest Gaussian likelihood 2.447
         NLL - SSE / 2 is the same for every slope: from 91.8939 to 91.8939
```

The two criteria choose the same slope, and across 1,001 candidate slopes they differ by the same constant. Minimising squared error is not an arbitrary habit. It is what "find the most probable explanation" becomes when you assume bell-shaped noise. If the noise is not like that, for example if there are wild outliers, squared error is no longer the natural choice.

**Cross-entropy is maximum likelihood for a categorical.** Take 200 observed tokens and ask which distribution `q` over the four tokens makes them most probable. The average NLL is the average of `-log q[token]` over the data: exactly the cross-entropy loss of Lesson 39.

```python
def cross_entropy(q):
    """Average of -log q[token] over the 200 observed tokens."""
    return -np.mean(np.log(q[sample_tokens]))
```

```text
   categorical: observed frequencies [0.455 0.225 0.165 0.155]
         cross-entropy with q = frequencies 1.2802   q = true probabilities 1.2972   q = uniform 1.3863
         best of 5,000 random distributions: 1.2806
```

The winner is the observed frequencies: none of 5,000 random rivals does better. That is why Lesson 39's learned bigram model headed for the same loss as its counted one. Training a language model by cross-entropy *is* maximum likelihood estimation: adjust the weights to make the training text as probable as possible.

There is a warning in the same two lines. The observed frequencies score better on this sample (1.2802) than the true probabilities that generated it (1.2972). Maximum likelihood fits the sample, including its accidents. With little data, that is overfitting in its smallest form. The extreme case: three answers, all correct, give an MLE of `p = 1`, which declares a wrong answer impossible. Lesson 39's smoothing, and regularisation in general, exist to pull estimates back from such certainties.

## Sampling error: why 50 examples are noisy

Back to our 50 answers. The estimate is 0.76 and the truth is 0.80. How far off should we expect to be? Simulation answers directly: grade the same model on a fresh set of `n` questions, 20,000 times over, and look at how the scores scatter.

```text
       n   standard error   spread of 20,000 simulated scores   middle 95% of scores   B (0.84) beats A (0.80)
      50           0.0566                              0.0565        0.680 to 0.900                    65.3%
     200           0.0283                              0.0283        0.745 to 0.855                    83.9%
    1000           0.0126                              0.0126        0.775 to 0.824                    98.9%
    5000           0.0057                              0.0057        0.789 to 0.811                   100.0%
   our 50 answers: 0.76 correct, standard error 0.060, rough 95% interval 0.64 to 0.88
```

The **standard error** is the standard deviation of an estimate across repeated samples: how much the measurement itself would wobble if you repeated it. For an accuracy it is `sqrt(p * (1 - p) / n)`, and the simulated spread matches the formula in every row. Do not confuse it with the standard deviation of the data, which describes how varied the individual answers are and does not shrink as you collect more.

Three readings. With 50 questions, a model whose true accuracy is 0.80 scores anywhere from 0.68 to 0.90 in 95% of evaluations: a range 22 points wide. The error shrinks with the *square root* of `n`, so halving it costs four times the examples, and a tenfold improvement costs a hundred times. And the last column: when model B is truly four points better than model A, a 50-question test ranks B strictly ahead only about two times in three. Lesson 44's advice to put an interval on every evaluation result comes from this table.

For our own 50 answers, a rough 95% interval is the estimate plus or minus 1.96 standard errors: 0.64 to 0.88, which does contain the truth. This shortcut is an approximation that gets poor when `n` is small or the accuracy is near 0 or 1; the bootstrap of Lesson 44 is the more general tool. The comparison column also assumes that A and B were given different questions. Scoring both on the same questions and comparing them pair by pair, as Lesson 44 did, is sharper.

## The law of large numbers and the central limit theorem

Two results explain why any of this works.

The **law of large numbers** says that the average of more and more independent draws settles on the expectation.

```text
   n=10: 0.8000   n=100: 0.8200   n=1,000: 0.8050   n=10,000: 0.8014   n=100,000: 0.8016   n=1,000,000: 0.8004
```

It is the licence for estimating anything by averaging: an accuracy from a test set, a loss from a batch, a gradient from a mini-batch. Notice how slow it is. A hundred thousand answers still leave the third decimal place uncertain.

The **central limit theorem** says something about the *shape* of the error: the average of many independent draws is distributed approximately as a Gaussian, whatever the distribution of the individual draws (provided its variance is finite), with a standard deviation of the single-draw standard deviation divided by `sqrt(n)`. The example tests it on a lopsided distribution, the exponential, in which most values are small and a few are large:

```text
     n =  1: std of the averages 0.990 (1 / sqrt(n) = 1.000)   skewness 1.88   within 1 standard error 86.3%, within 2: 95.0%
     n =  2: std of the averages 0.709 (1 / sqrt(n) = 0.707)   skewness 1.40   within 1 standard error 73.5%, within 2: 95.3%
     n = 50: std of the averages 0.141 (1 / sqrt(n) = 0.141)   skewness 0.30   within 1 standard error 68.5%, within 2: 95.6%
```

**Skewness** measures lopsidedness and is 0 for a symmetric shape. Single draws are strongly skewed. Averages of 50 are nearly symmetric, and 68.5% and 95.6% of them fall within one and two standard errors, the Gaussian's signature from the first section. The example's figure shows the histogram turning into a bell. This is why the "plus or minus 1.96 standard errors" shortcut works, and why Gaussians appear wherever many small independent effects are added together.

## Common mistakes, and how to know it is working

*   **Reading `P(A | B)` as `P(B | A)`.** "The filter catches 90% of harmful messages" does not mean "90% of flagged messages are harmful". Always ask for the base rate.
*   **Trusting a difference smaller than its noise.** Before believing that one model beats another, compute the standard error. Two points on 100 questions is nothing.
*   **Treating dependent examples as independent.** Near-duplicate questions, many questions on one document, or several samples from one conversation carry less evidence than their count suggests, and the formula above then understates the uncertainty.
*   **Multiplying probabilities instead of adding logs.** The product underflows to zero without any error message.

You know your statistics are sound when a simulation agrees with the formula, as in every table here. That is also the practical test: if you are unsure whether an interval or a comparison is valid, simulate data where you know the truth and see how often your procedure gets it right.

When not to use these tools as given: maximum likelihood with very little data, where it produces overconfident estimates and needs smoothing or regularisation; the Gaussian shortcut for intervals with small samples or rates near 0 or 1; and Bayes' rule with a base rate borrowed from a different setting, since the answer depends on it more than on anything else.

At scale the ideas are unchanged, and the stakes are higher. A large model's training is maximum likelihood over a vast number of tokens, where the law of large numbers works in its favour. Its evaluation is where the trouble is: benchmark questions are often not independent, results vary between training runs as well as between test samples, and published practice increasingly asks for intervals and repeated runs instead of a single number. Fifty hand-checked examples are a fine way to find problems and a poor way to rank two good models.

## Where this leads

Our explorer now knows what a loss is: a negative log-likelihood, the price of making the data probable. But `-log(p)` deserves a closer look. Why a logarithm, in what units is it measured, and what does a loss of 2.3 actually say about a model? Lesson 54 answers with information theory: entropy, cross-entropy and the link between predicting well and compressing well.

---

*"Fifty soundings do not give the depth of the lake; they give an estimate, and an honest explorer writes down the estimate and how far to trust it."*

**End of Lesson 53**

---
