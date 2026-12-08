These exercises practise designing a comparison that could prove you wrong: one flawed experiment to repair, one ablation table to read, and two bootstrap analyses to build on simulated evaluation results.

## Exercise 1: Repair a teammate's experiment

A teammate writes: "Mixing in synthetic training examples helps! I tried mixing ratios of 5%, 10%, 20%, 30%, 40% and 50%. At 20% the test accuracy was 81.9, against 81.1 for the baseline. I ran the baseline once last week, before we updated the data loader." List what is wrong with this as evidence, then write the experiment you would run instead, starting with the hypothesis.

<details>
<summary>Show answer</summary>

What is wrong, in order of damage:

*   **Best of six.** Six ratios were tried and the best reported. Even if none helps, the best of six noisy runs will usually sit above a single baseline run. The 0.8 points is the selected maximum, not an estimate of what 20% does.
*   **One run each.** There is no measurement of the spread between identical runs, so nobody knows whether 0.8 is large or small.
*   **The control is not a control.** The baseline was run before the data loader changed. The two runs differ in the mixing and in the loader, and perhaps in more. The comparison tests an unknown bundle of changes.
*   **Chosen on the test set.** The ratio was selected by test accuracy, so the test set has been used for tuning and its number is optimistic (lesson 58: the validation set wears out; the test set does too).
*   **No stated size.** "Helps" names no effect that would count, so no result could have disappointed.

The repaired experiment:

1.  **Hypothesis, written first.** "Mixing in 20% synthetic examples raises validation accuracy by at least 0.5 points over the current baseline, averaged over seeds, all else equal." (Or, if the ratio is still open, say that the search is exploratory and plan a separate confirmation.)
2.  **Measure the noise.** Run today's baseline on five seeds. Suppose the standard deviation is 0.6.
3.  **Search on validation data.** Run each ratio on the same five seeds as the baseline, so comparisons are paired. Pick the best ratio by validation accuracy. Treat the result as a candidate.
4.  **Confirm.** Run the baseline and only the chosen ratio on fresh seeds, enough for good power. If the paired differences spread by about 0.4, eight seeds give a standard error of about 0.14, enough to see 0.5 clearly. Report the mean difference with a bootstrap interval.
5.  **Only then the test set**, once, for the baseline and the chosen ratio.
6.  **Write down** all six ratios and their scores, including the ones that lost.

If the confirmed gain is 0.2 with an interval from -0.1 to 0.5, the honest report is "smaller than hoped and not distinguishable from zero", and that is a useful result.

</details>

## Exercise 2: Which part matters more?

A question-answering system has two optional parts: a step that rewrites the user's question before searching, and a reranker that reorders the search results. Each row is accuracy on the same 2,000 questions:

| rewriting | reranker | accuracy |
|---|---|---|
| no | no | 63.0 |
| yes | no | 64.0 |
| no | yes | 66.0 |
| yes | yes | 71.0 |

A manager asks two things: "Which part matters more?" and "Rewriting is expensive. The ablation in the report says removing it costs 5 points, but another slide says it adds only 1. Which is right?" Answer both, and say what else you would want to know before cutting anything.

<details>
<summary>Show answer</summary>

Both slides are right, and that is the finding. Rewriting adds 1 point when there is no reranker (63 to 64) and 5 points when there is one (66 to 71). The reranker adds 3 points without rewriting (63 to 66) and 7 with it (64 to 71). The effect of each part depends on the other: they interact. The interaction is `71 - 64 - 66 + 63 = 4` points, which is the part of the 8-point total gain that belongs to neither part alone.

A plausible story: rewriting brings better candidates into the search results, but without a reranker they are not moved to the top, so little changes. The reranker can only reorder what the search found. Together, each makes the other useful.

"Which matters more?" therefore has no single answer. What can be said: in the full system, removing the reranker costs 7 points and removing rewriting costs 5, and the two costs add up to 12, more than the 8 points the pair provides, which is the signature of interaction. If the manager means "which could we drop with least damage from the system we actually run?", the answer is rewriting, at a cost of 5 points, not 1. The "adds only 1" slide describes a system without the reranker, which is not the one in production.

Before cutting anything I would want:

*   **The uncertainty.** On 2,000 questions, a single accuracy near 65% is uncertain by about a point (`sqrt(p * (1 - p) / n)`). The comparisons are paired, since all four rows use the same questions, so a bootstrap over questions on each difference would give honest intervals. The 5-point and 7-point differences are probably solid; the 1-point one may not be distinguishable from zero.
*   **Whether the settings were tuned for each row.** If the reranker was tuned with rewriting switched on, the "no rewriting" row is an untuned baseline and understates what the reranker can do alone.
*   **The cost side.** Five points of accuracy against the cost of rewriting is a judgement about value, not a statistical one. A cheaper rewriting step might keep most of the gain; that is a third arm worth testing.

</details>

## Exercise 3: A paired bootstrap for two assistants

Evaluation has the same structure as the lesson's seeds: two assistants answer the same questions, and some questions are easy for both and some hard for both.

Open the "Run it" tab and pick `exercise_3_paired_bootstrap.py` from the file list. It simulates two assistants on the same 300 questions (B is truly better by about 6 points of accuracy) and prints the two accuracies. Complete the TODOs: count the four kinds of question, then build a 95% bootstrap interval for the difference twice, once resampling each assistant's results separately (unpaired) and once resampling questions with both results kept together (paired). You are done when both intervals are printed with their widths. Before you run it, predict which will be narrower, and why.

<details>
<summary>Show answer</summary>

```python
import numpy as np

# --- Two assistants answer the same 300 evaluation questions (simulated) ---------------
# Every question has an "ease". An assistant gets a question right when the ease,
# plus a little luck of its own, clears that assistant's bar. B's bar is lower:
# B is truly better, by about 5 points of accuracy.
N_QUESTIONS = 300
rng = np.random.default_rng(9)
ease = rng.normal(size=N_QUESTIONS)
right_a = (ease + 0.3 * rng.normal(size=N_QUESTIONS) > -0.55).astype(float)   # 1 = correct
right_b = (ease + 0.3 * rng.normal(size=N_QUESTIONS) > -0.75).astype(float)

gain = right_b.mean() - right_a.mean()
print(f"accuracy of A {right_a.mean():.1%}, of B {right_b.mean():.1%}, difference {gain:+.1%}")
both = int(np.sum((right_a == 1) & (right_b == 1)))
neither = int(np.sum((right_a == 0) & (right_b == 0)))
only_a = int(np.sum((right_a == 1) & (right_b == 0)))
only_b = int(np.sum((right_a == 0) & (right_b == 1)))
print(f"both right {both}, both wrong {neither}, only A right {only_a}, only B right {only_b}")

N_RESAMPLES = 10000
rng = np.random.default_rng(0)

# Unpaired: pretend the two assistants were tested on DIFFERENT questions.
# Resample A's results and B's results separately.
picks_a = rng.integers(0, N_QUESTIONS, size=(N_RESAMPLES, N_QUESTIONS))
picks_b = rng.integers(0, N_QUESTIONS, size=(N_RESAMPLES, N_QUESTIONS))
unpaired = right_b[picks_b].mean(axis=1) - right_a[picks_a].mean(axis=1)

# Paired: resample QUESTIONS, and keep each question's two results together.
picks = rng.integers(0, N_QUESTIONS, size=(N_RESAMPLES, N_QUESTIONS))
paired = (right_b - right_a)[picks].mean(axis=1)

for name, values in (("unpaired", unpaired), ("paired", paired)):
    low, high = np.percentile(values, [2.5, 97.5])
    verdict = "excludes zero" if low > 0 or high < 0 else "includes zero"
    print(f"{name:>9} bootstrap: 95% interval [{low:+.1%}, {high:+.1%}], width {high - low:.1%} -> {verdict}")
```

```text
accuracy of A 70.3%, of B 76.3%, difference +6.0%
both right 208, both wrong 68, only A right 3, only B right 21
 unpaired bootstrap: 95% interval [-1.0%, +13.0%], width 14.0% -> includes zero
   paired bootstrap: 95% interval [+3.0%, +9.3%], width 6.3% -> excludes zero
```

The measured difference is 6 points either way. The unpaired interval is 14 points wide and includes zero: analysed that way, this evaluation cannot tell the assistants apart. The paired interval is less than half as wide and excludes zero.

The four counts explain why. On 276 of the 300 questions the two assistants agree: both right or both wrong. Those questions say nothing about which is better. All the information is in the 24 where they differ, and there B wins 21 to 3. The unpaired analysis ignores this. It treats the two columns as if they came from different question sets, so the large variation between easy and hard questions counts as noise in the difference. Pairing subtracts it out, exactly as subtracting two runs on the same seed did in the lesson.

Practical consequence: when you compare two models, keep the per-question results, not just the two accuracies. Two totals cannot be paired after the fact.

</details>

## Exercise 4: Twelve prompts and a confirmation run

Open the "Run it" tab and pick `exercise_4_twelve_prompts.py` from the file list. It extends exercise 3. One assistant is evaluated with a baseline prompt and twelve reworded prompts on 300 development questions; in this simulation none of the twelve is truly better. The script finds the best one. Complete the TODOs: write the paired bootstrap interval as a function, then judge the winner three ways: a naive 95% interval on the development questions; an interval corrected for twelve tries (level `100 - 5 / 12` percent); and a 95% interval for the same prompt on 300 held-out questions. You are done when all three judgements are printed. Which of them would you have reported?

<details>
<summary>Show answer</summary>

```python
import numpy as np

# --- One assistant, a baseline prompt and twelve reworded prompts (simulated) -----------
# NONE of the twelve is truly better: every prompt has the same bar. Each prompt
# has its own luck on each question, as different wordings do.
# (The seed below was picked to give an unlucky search, the kind this exercise is about.)
N_QUESTIONS, N_VARIANTS, N_RESAMPLES = 300, 12, 10000
rng = np.random.default_rng(8)


def answer(ease):
    """1 where this prompt gets the question right, else 0."""
    return (ease + 0.3 * rng.normal(size=len(ease)) > -0.55).astype(float)


dev_ease = rng.normal(size=N_QUESTIONS)            # 300 questions used for choosing
held_ease = rng.normal(size=N_QUESTIONS)           # 300 questions locked away
dev_base, held_base = answer(dev_ease), answer(held_ease)
dev_variants = [answer(dev_ease) for _ in range(N_VARIANTS)]
held_variants = [answer(held_ease) for _ in range(N_VARIANTS)]


def paired_interval(differences, level, seed=0):
    """Bootstrap interval for the mean of per-question differences."""
    boot = np.random.default_rng(seed)
    picks = boot.integers(0, len(differences), size=(N_RESAMPLES, len(differences)))
    means = differences[picks].mean(axis=1)
    tail = (100 - level) / 2
    return np.percentile(means, [tail, 100 - tail])


def verdict(low, high):
    return "excludes zero" if low > 0 or high < 0 else "includes zero"


# 1. The search: every variant against the baseline on the dev questions.
gains = np.array([(v - dev_base).mean() for v in dev_variants])
print(f"baseline prompt, dev accuracy {dev_base.mean():.1%}")
print("dev gain of each variant: " + " ".join(f"{g:+.1%}" for g in gains))
best = int(np.argmax(gains))
print(f"best: variant {best + 1}, {gains[best]:+.1%}")

# 2. The naive interval: treats the winner as if it were the only thing tried.
low, high = paired_interval(dev_variants[best] - dev_base, 95)
print(f"   naive 95% interval on dev:          [{low:+.1%}, {high:+.1%}] -> {verdict(low, high)}")

# 3. Corrected for twelve tries: allow each one 5% / 12 of false alarms.
level = 100 - 5 / N_VARIANTS
low, high = paired_interval(dev_variants[best] - dev_base, level)
print(f"   corrected {level:.2f}% interval on dev:   [{low:+.1%}, {high:+.1%}] -> {verdict(low, high)}")

# 4. The confirmation run: only the winner, on questions never used for choosing.
held_gain = (held_variants[best] - held_base).mean()
low, high = paired_interval(held_variants[best] - held_base, 95)
print(f"   same variant on held-out questions: {held_gain:+.1%}, 95% interval "
      f"[{low:+.1%}, {high:+.1%}] -> {verdict(low, high)}")
```

```text
baseline prompt, dev accuracy 67.3%
dev gain of each variant: +2.3% +3.7% +2.7% -0.3% +1.0% +2.7% +5.3% -0.3% +2.7% +2.7% +2.7% +3.0%
best: variant 7, +5.3%
   naive 95% interval on dev:          [+1.3%, +9.3%] -> excludes zero
   corrected 99.58% interval on dev:   [-0.3%, +11.1%] -> includes zero
   same variant on held-out questions: +0.7%, 95% interval [-3.0%, +4.7%] -> includes zero
```

The winning prompt gains 5.3 points on the development questions, and its naive interval excludes zero: "a significant improvement from prompt engineering". It is noise. The simulation gave every prompt the same true ability.

The corrected interval and the confirmation run both get it right. Allowing each of twelve comparisons only a twelfth of the usual 5% widens the interval until it includes zero. On held-out questions the same prompt gains 0.7 points, with an interval comfortably around zero.

Two details are worth noticing. Ten of the twelve variants scored above the baseline on the development questions. They were all compared with the same baseline run, which had a slightly unlucky draw, and that lifted every variant at once. And the held-out check needed no correction, because only one prompt was tested there and it was chosen without looking at those questions. That is why a confirmation set is usually the better remedy: it costs 300 more questions, and it stays valid however many prompts you tried and however you chose among them. It stops being valid the moment you use it to choose again.

The one to report is the held-out number, together with the fact that twelve prompts were tried.

</details>
