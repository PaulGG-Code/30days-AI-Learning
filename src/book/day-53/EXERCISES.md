These exercises practise the two habits this lesson is about: asking for the base rate before believing a flag, and asking for the standard error before believing a difference. The coding exercises then fit a distribution the way a language model does, and work out how large an evaluation has to be.

## Exercise 1: The flagged essay

A school buys a detector for machine-written essays. The supplier's figures, which we will take as accurate, are that it flags 95% of machine-written essays and wrongly flags 3% of essays written by students. The school estimates that about 2% of submitted essays are machine-written. A student's essay is flagged, and the head teacher says: "The detector is 95% accurate, so there is a 95% chance this was written by a machine."

(a) What is the probability that the flagged essay is machine-written? Work it out with counts for 10,000 essays as well as with Bayes' rule.

(b) The essay is run through the same detector a second time and is flagged again. A colleague applies Bayes' rule twice and announces 95%. What is wrong with that?

(c) What would change the answer to (a) most?

<details>
<summary>Show answer</summary>

**(a)** With counts: of 10,000 essays, 200 are machine-written and 9,800 are not. The detector flags 95% of the 200, which is 190, and 3% of the 9,800, which is 294. So 484 essays are flagged and 190 of them are machine-written: `190 / 484 = 0.39`.

With Bayes' rule: `P(machine | flagged) = 0.95 * 0.02 / (0.95 * 0.02 + 0.03 * 0.98) = 0.019 / 0.0484 = 0.39`.

About 39%, not 95%. It is more likely than not that the flagged student wrote the essay. The head teacher has read `P(flagged | machine)`, which is 95%, as `P(machine | flagged)`. The two differ because honest essays outnumber machine-written ones by 49 to 1, so a 3% false-alarm rate on the large group produces more flags (294) than a 95% hit rate on the small one (190).

**(b)** Applying the rule twice treats the second flag as new, independent evidence: starting from 0.39, a second independent flag would give `0.95 * 0.39 / (0.95 * 0.39 + 0.03 * 0.61) = 0.95`. But it is the same detector reading the same essay. Whatever feature of this student's writing triggered the first false alarm (a formal style, perhaps, or writing in a second language) is still there the second time. The two results are almost perfectly dependent, so the second flag adds almost nothing and the probability stays near 39%. Multiplying probabilities is only allowed for independent events. Evidence of a genuinely different kind, such as the student's drafts or a conversation about the essay, would be informative in a way that a second run is not.

**(c)** The base rate. If 20% of essays were machine-written, the same detector's flag would mean `0.19 / (0.19 + 0.024) = 0.89`. If 0.5% were, it would mean about 14%. The supplier's two figures describe the detector; what a flag means depends on where it is used, and the school's "about 2%" is the least certain number in the calculation and the one that matters most. The false-alarm rate comes second: halving it to 1.5% lifts the answer from 39% to 56%, while raising the hit rate from 95% to 100% barely moves it.

</details>

## Exercise 2: Four points better

A team changes the system prompt of their assistant. On their 200-question test set the old version scored 71% and the new version, tested on a different 200 questions drawn from the same pool, scored 75%. The team lead wants to announce a four-point improvement. Use the standard error to say how much this evidence is worth, roughly how many questions would be needed, and what cheaper change to the experiment would help.

<details>
<summary>Show answer</summary>

**The uncertainty of each score.** `sqrt(0.71 * 0.29 / 200) = 0.032` for the old version and `sqrt(0.75 * 0.25 / 200) = 0.031` for the new one. Each score alone is uncertain by about three points, and its rough 95% interval is about six points either side.

**The uncertainty of the difference.** The two scores come from independent samples, and variances of independent estimates add: `sqrt(0.032 ** 2 + 0.031 ** 2) = 0.044`. The observed difference of 0.04 is 0.9 standard errors. A gap that size appears between two *identical* versions often: by the Gaussian rule from the lesson, a difference of 0.9 standard errors or more in this direction happens by chance nearly one time in five. The honest summary is "the new prompt may be better; this test cannot tell".

**How many questions.** The standard error of the difference is `sqrt(0.39 / n)`, where 0.39 is `0.71 * 0.29 + 0.75 * 0.25`. For a true gap of 0.04 to equal two standard errors, `n` must be about 1,000 per version. Even that detects the gain only about half the time, because the measured gap is itself noisy and falls below two standard errors as often as above. To detect a real four-point gain reliably (four times in five) the gap needs to be about 2.8 standard errors, which takes about 1,900 questions per version. Exercise 4 confirms a figure of this size by simulation. Note the square-root law: ten times the data for about three times the precision.

**The cheaper change.** Test both versions on the *same* questions and compare them question by question, as Lesson 44 did with its paired bootstrap. Much of the noise in each score comes from which questions happened to be drawn: some are hard for any version. When both versions face the same questions, that shared difficulty cancels in the difference, and the remaining uncertainty depends only on the questions where the two versions disagree. The same 200 questions then say far more about which version is better. Also worth doing before any announcement: look at the questions that changed from wrong to right and from right to wrong. If nine improved and one got worse, that is a different story from 25 improved and 17 worse, though both are a gain of eight questions.

</details>

## Exercise 3: Maximum likelihood by gradient descent

Open the "Run it" tab and pick `exercise_3_fit_by_gradient_descent.py` from the file list. It draws 200 tokens from the lesson's four-token distribution and prints their observed frequencies. Complete the TODOs: write a `fit` function that starts from logits of zero and follows the gradient `probs - frequencies` downhill; show that it arrives at the observed frequencies; then fit a sample of six tokens in which "river" never appears and watch what happens to its probability as training continues; finally repair that with add-one smoothing. You are done when the fitted probabilities match the frequencies to three decimals, and when you can say what the loss would be if "river" turned up after each of the fits.

<details>
<summary>Show answer</summary>

```python
import numpy as np

rng = np.random.default_rng(0)
tokens = ["the", "a", "map", "river"]
true_probs = np.array([0.5, 0.25, 0.15, 0.10])
data = rng.choice(4, size=200, p=true_probs)      # 200 observed tokens (as indices 0..3)

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def nll(logits, observed):
    """Average negative log-likelihood = cross-entropy loss, in nats."""
    return -np.mean(np.log(softmax(logits)[observed]))

freq = np.bincount(data.astype(int), minlength=4) / len(data)
print(f"observed frequencies: {freq}")
print(f"loss with all logits at zero: {nll(np.zeros(4), data):.4f}   (log(4) = {np.log(4):.4f})")

# TODO 1: gradient descent on the logits
def fit(observed, steps, learning_rate=1.0):
    target = np.bincount(observed.astype(int), minlength=4) / len(observed)
    logits = np.zeros(4)
    for _ in range(steps):
        probs = softmax(logits)
        logits -= learning_rate * (probs - target)        # average of (probs - one_hot) over the data
    return logits

# TODO 2: 200 tokens
logits = fit(data, 500)
print(f"\nafter 500 steps:      {softmax(logits).round(4)}   loss {nll(logits, data):.4f}")
print(f"matches the observed frequencies to three decimals: {np.allclose(softmax(logits), freq, atol=5e-4)}")

# TODO 3: a sample too small to contain every token
tiny = np.array([0, 0, 1, 0, 2, 0])
print(f"\nsix tokens, 'river' never seen: frequencies {(np.bincount(tiny.astype(int), minlength=4) / 6).round(3)}")
for steps in (100, 10_000, 100_000):
    p_river = softmax(fit(tiny, steps))[3]
    print(f"   {steps:>7,} steps: P(river) = {p_river:.6f}   loss if the next token is 'river': {-np.log(p_river):.2f}")

# TODO 4: one imaginary observation of each token
smoothed = np.concatenate([tiny, np.arange(4)])
probs = softmax(fit(smoothed, 10_000))
print(f"\nwith add-one smoothing:  {probs.round(4)}")
print(f"   P(river) = {probs[3]:.4f}   loss if the next token is 'river': {-np.log(probs[3]):.2f}")
```

```text
observed frequencies: [0.44 0.25 0.16 0.15]
loss with all logits at zero: 1.3863   (log(4) = 1.3863)

after 500 steps:      [0.44 0.25 0.16 0.15]   loss 1.2856
matches the observed frequencies to three decimals: True

six tokens, 'river' never seen: frequencies [0.667 0.167 0.167 0.   ]
       100 steps: P(river) = 0.007295   loss if the next token is 'river': 4.92
    10,000 steps: P(river) = 0.000075   loss if the next token is 'river': 9.50
   100,000 steps: P(river) = 0.000008   loss if the next token is 'river': 11.80

with add-one smoothing:  [0.5 0.2 0.2 0.1]
   P(river) = 0.1000   loss if the next token is 'river': 2.30
```

Gradient descent on the cross-entropy loss arrives at the observed frequencies, as the lesson said it must: the gradient `probs - frequencies` is zero exactly when the two are equal. The loss falls from `log(4) = 1.3863`, the price of knowing nothing, to 1.2856. This is a whole language model's training in miniature, with four logits in place of billions of weights.

The six-token sample shows the dark side of maximum likelihood. "River" was never observed, so the most probable explanation of the data gives it probability zero. Gradient descent cannot reach zero, since that needs a logit of minus infinity, but it keeps trying: 0.007 after 100 steps, 0.000008 after 100,000, and still falling. The training loss keeps improving by tiny amounts the whole time. Meanwhile the price of meeting a "river" in new text rises from 4.92 to 11.80 nats and has no upper limit. The longer you train, the more confidently wrong the model becomes about something it merely has not seen yet. That is overfitting, and it is why training stops when the held-out loss stops improving (Lesson 41), not when the training loss does.

Add-one smoothing pretends that every token was seen once more than it was. The fit then gives "river" a probability of 0.1 and a surprise of 2.30. Lesson 39 added a pseudo-count of 0.01 to its bigram table for the same reason. In statistical terms, the imaginary observations are a prior belief that no token is impossible, and with enough real data they stop mattering.

</details>

## Exercise 4: How many questions does a comparison need?

Open the "Run it" tab and pick `exercise_4_how_many_questions.py` from the file list. The lesson measured one model; here you compare two. Complete the TODOs: write `verdicts`, which simulates 20,000 evaluations of versions A and B and returns how often the rule "the difference exceeds two standard errors" declares B better; print how often that happens when B is truly four points better and when B is identical to A; find the smallest evaluation that detects the real gain at least 80% of the time; and simulate a team that tries ten unchanged versions and reports the best. You are done when the table is printed and you can state how many questions a four-point comparison needs.

<details>
<summary>Show answer</summary>

```python
import numpy as np

rng = np.random.default_rng(0)
RUNS = 20_000                                     # simulated evaluations per setting

def simulate_scores(true_accuracy, n_questions):
    """RUNS measured accuracies of one model, each on n_questions fresh questions."""
    return rng.binomial(n_questions, true_accuracy, RUNS) / n_questions

print("standard error of ONE accuracy of about 0.8, by formula:")
for n in (50, 200, 500, 1000, 2000, 5000):
    print(f"   n = {n:>4}: {np.sqrt(0.8 * 0.2 / n):.4f}")

# TODO 1: how often does the rule "difference > 2 standard errors" fire?
def verdicts(acc_a, acc_b, n):
    score_a, score_b = simulate_scores(acc_a, n), simulate_scores(acc_b, n)
    difference = score_b - score_a
    se_difference = np.sqrt(score_a * (1 - score_a) / n + score_b * (1 - score_b) / n)
    return np.mean(difference > 2 * se_difference)

# TODO 2: the table
print("\nhow often is B declared better than A (0.80)?")
print("      n   B truly 0.84   B also 0.80 (a false alarm)")
detect = {}
for n in (50, 200, 500, 1000, 2000, 5000):
    detect[n] = verdicts(0.80, 0.84, n)
    print(f"   {n:>4}   {detect[n]:>12.1%}   {verdicts(0.80, 0.80, n):>11.1%}")

# TODO 3: the smallest n that is good enough
enough = min(n for n, rate in detect.items() if rate >= 0.80)
print(f"smallest n that detects a real 4-point gain at least 80% of the time: {enough}")

# TODO 4: ten tries at the same thing
n = 200
baseline = simulate_scores(0.80, n)                               # one baseline score per simulated team
any_declared = np.zeros(RUNS, dtype=bool)
for _ in range(10):
    candidate = simulate_scores(0.80, n)                          # an "improvement" that changes nothing
    se = np.sqrt(baseline * (1 - baseline) / n + candidate * (1 - candidate) / n)
    any_declared |= (candidate - baseline) > 2 * se
single = verdicts(0.80, 0.80, n)
print(f"\nten unchanged versions, each compared with the same baseline on {n} questions:")
print(f"   at least one is declared better in {any_declared.mean():.1%} of teams")
print(f"   one try alone: {single:.1%}.  If the ten tries were independent: {1 - (1 - single) ** 10:.1%}")
```

```text
standard error of ONE accuracy of about 0.8, by formula:
   n =   50: 0.0566
   n =  200: 0.0283
   n =  500: 0.0179
   n = 1000: 0.0126
   n = 2000: 0.0089
   n = 5000: 0.0057

how often is B declared better than A (0.80)?
      n   B truly 0.84   B also 0.80 (a false alarm)
     50           7.4%          2.5%
    200          16.9%          2.4%
    500          36.2%          2.5%
   1000          63.5%          2.3%
   2000          90.6%          2.4%
   5000          99.9%          2.5%
smallest n that detects a real 4-point gain at least 80% of the time: 2000

ten unchanged versions, each compared with the same baseline on 200 questions:
   at least one is declared better in 14.2% of teams
   one try alone: 2.3%.  If the ten tries were independent: 20.8%
```

The right-hand column is the rule doing what it promises: when nothing has changed, it raises a false alarm about 2.5% of the time at every size. The left-hand column is the cost of that caution. With 50 questions, a real four-point improvement is recognised 7% of the time; with 200, 17%. A team working at that size will discard most of its real improvements as "not significant" or, worse, drop the rule and chase noise. It takes about 2,000 questions per version before a four-point gain is detected nine times in ten. Smaller gains need more: halve the gap and the requirement quadruples.

The last experiment is the quiet way that evaluations go wrong. One comparison of an unchanged version raises a false alarm 2.3% of the time. Try ten and report the best, and 14% of teams "find" an improvement that does not exist. (It is less than the 21% that ten independent tries would give, because all ten are compared with the same baseline score: if the baseline happened to score high, all ten look worse together. The tries are not independent, and the formula for independent events does not apply.) Every extra prompt variant, checkpoint or random seed that is tried against the same test set is another draw in this lottery. The remedies are to decide what will be compared before looking, to count how many things were tried, and to confirm a winner on fresh questions it has not been selected on.

These numbers assume each version is tested on its own questions. Scoring both on the same questions and comparing pair by pair, as in Lesson 44, usually needs far fewer.

</details>
