These exercises practise choosing a metric, checking a judge, and reading evaluation results with their uncertainty, including the case where a better overall score hides a regression.

## Exercise 1: Pick the metric

A company runs three language-model features. For each one, say which scoring method from the lesson you would use and why, and name one way a poorly chosen metric would mislead.

1. A tool that reads a supplier's email and outputs the invoice number, such as `INV-20418`.
2. A router that reads a support ticket and assigns it to one of five queues.
3. A feature that writes a two-sentence summary of a meeting transcript.

<details>
<summary>Show answer</summary>

1. **Exact match** (after trimming spaces). An invoice number is either right or useless: `INV-20418` and `INV-20419` are different invoices. Token F1 or any partial-credit metric would mislead here, because an almost-right number would earn a high score for an answer that pays the wrong supplier.

2. **Classification accuracy against human labels**, with a confusion matrix and per-queue precision and recall (Day 5). The output is a label, so no text metric is needed. Accuracy alone would mislead if one queue is rare: a router that never sends anything to "legal" could still score 97% overall, which is why the per-queue breakdown matters.

3. **A rubric**, scored by a person or by a judge model that has been checked against a person. For example: covers the main decision (0 to 2), contains nothing that was not said (0 or 1), is at most two sentences (0 or 1). There is no single correct summary, so exact match would score almost everything 0, and token F1 against one reference summary would punish a good summary that happens to use different words.

The pattern: one correct form means exact match, a label means classification metrics, and open text means a rubric.

</details>

## Exercise 2: The agreeable judge

A team wants to use a model as a judge. To validate it, a person labels 100 outputs: 90 are correct and 10 are wrong. The judge marks all 100 as correct. The team reports "the judge agrees with our human labels 90% of the time" and proposes to use it for regression testing. Compute Cohen's kappa for this judge using the formula in the lesson. Should the team use it? What should they look at next?

<details>
<summary>Show answer</summary>

Observed agreement is 0.90: the judge and the person agree on the 90 correct outputs and disagree on the 10 wrong ones.

Agreement expected by chance: the person says "correct" 90% of the time and the judge 100% of the time, so they would both say "correct" on `0.90 * 1.00 = 0.90` of outputs by chance, and both say "wrong" on `0.10 * 0.00 = 0`. Chance agreement is 0.90.

`kappa = (0.90 - 0.90) / (1 - 0.90) = 0`

The judge is no better than chance, and the 90% figure only reflects how common correct answers are. It must not be used for regression testing: its whole job is to catch wrong outputs, and it caught 0 of 10. A new version that got everything wrong would still score 100%.

Next steps: look at the 10 wrong outputs and ask why the judge passed them, tighten the rubric (for instance, require the judge to name the reference fact it found in the output), and validate again on a sample that contains enough wrong outputs to measure this, since 10 is very few. Report agreement separately for outputs the person marked correct and those the person marked wrong.

</details>

## Exercise 3: A regression gate

Open the "Run it" tab and pick `exercise_3_regression_gate.py` from the file list. It holds a person's verdicts on the lesson's 30 questions for the old prompt (baseline) and the new prompt (candidate). As given, the script compares only the overall scores and prints "Verdict: SHIP". Complete `category_scores` (the share correct in each category) and `regression_gate` (the list of categories whose score fell by more than `max_drop`). You are done when the script prints the three category scores for both versions and the verdict changes to BLOCK, naming the category that fell.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 44, Exercise 3: A regression gate

The lesson's golden set has 30 questions in three categories. Below are a
person's verdicts (1 = correct, 0 = wrong) for the old prompt (baseline) and
the new prompt (candidate). Decide automatically whether the new prompt may ship.
"""
import numpy as np

CATEGORY = np.array(["facts"] * 12 + ["numbers"] * 12 + ["not in handbook"] * 6)
BASELINE = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0,     # facts
                     1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0,     # numbers
                     1, 1, 1, 1, 1, 1])                      # not in handbook
CANDIDATE = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1,
                      1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1,
                      1, 0, 0, 1, 0, 1])


def category_scores(results):
    """Return {category: share correct} for one version's results."""
    return {str(cat): float(results[CATEGORY == cat].mean()) for cat in np.unique(CATEGORY)}


def regression_gate(baseline, candidate, max_drop=0.10):
    """Return a list of (category, old score, new score) that fell by more than max_drop."""
    old, new = category_scores(baseline), category_scores(candidate)
    return [(cat, old[cat], new[cat]) for cat in old if old[cat] - new[cat] > max_drop]


print(f"Overall: baseline {BASELINE.mean():.2f} -> candidate {CANDIDATE.mean():.2f}")
print("\nBy category:")
old, new = category_scores(BASELINE), category_scores(CANDIDATE)
for cat in old:
    print(f"  {cat:<16} {old[cat]:.2f} -> {new[cat]:.2f}   ({new[cat] - old[cat]:+.2f})")

failures = regression_gate(BASELINE, CANDIDATE)
if CANDIDATE.mean() <= BASELINE.mean():
    print("\nVerdict: BLOCK (the overall score did not improve)")
elif failures:
    print("\nVerdict: BLOCK")
    for cat, was, now in failures:
        print(f"  '{cat}' fell from {was:.2f} to {now:.2f}")
else:
    print("\nVerdict: SHIP")
```

Expected output:

```text
Overall: baseline 0.63 -> candidate 0.83

By category:
  facts            0.50 -> 0.92   (+0.42)
  not in handbook  1.00 -> 0.50   (-0.50)
  numbers          0.58 -> 0.92   (+0.33)

Verdict: BLOCK
  'not in handbook' fell from 1.00 to 0.50
```

The overall score rose by 20 points and the gate still blocks the release, because the "not in handbook" category fell from 1.00 to 0.50. That is the behaviour you want from a release rule: an improvement in one place does not pay for a new failure in another. The right response is not to throw B away but to fix its prompt (restore the instruction to say when the handbook has no answer) and run the gate again.

</details>

## Exercise 4: Is the improvement real? Is the regression real?

Open the "Run it" tab and pick `exercise_4_is_it_real.py`. This extends exercise 3 with the bootstrap from the lesson. Write `bootstrap_interval`, which returns a 95% interval for the difference between candidate and baseline, then call `describe` for each of the three categories. Part 2 of the script then uses your function to show how the interval would narrow on a larger test set. You are done when Part 1 prints four intervals and Part 2 shows the width shrinking as the number of questions grows. Before you run it, predict: which is better established by this data, the overall improvement or the regression?

<details>
<summary>Show answer</summary>

```python
"""
Lesson 44, Exercise 4: Is the improvement real? Is the regression real?

Same verdicts as exercise 3. This time put an uncertainty range on every
difference, then find out how many questions a trustworthy answer would need.
"""
import numpy as np

CATEGORY = np.array(["facts"] * 12 + ["numbers"] * 12 + ["not in handbook"] * 6)
BASELINE = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0,     # facts
                     1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0,     # numbers
                     1, 1, 1, 1, 1, 1])                      # not in handbook
CANDIDATE = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1,
                      1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1,
                      1, 0, 0, 1, 0, 1])


def bootstrap_interval(a, b, size=None, n_resamples=5000, seed=0):
    """95% interval for mean(b) - mean(a) over resampled test sets of `size` questions."""
    rng = np.random.default_rng(seed)
    size = size or len(a)
    picks = rng.integers(0, len(a), size=(n_resamples, size))   # question numbers
    diffs = b[picks].mean(axis=1) - a[picks].mean(axis=1)
    return np.round(np.percentile(diffs, [2.5, 97.5]), 2) + 0.0   # + 0.0 turns -0.00 into 0.00


def describe(label, a, b):
    low, high = bootstrap_interval(a, b)
    verdict = "includes 0: not settled" if low <= 0 <= high else "excludes 0: a real change"
    print(f"  {label:<16} n={len(a):<3} difference {b.mean() - a.mean():+.2f}   "
          f"95% interval {low:+.2f} to {high:+.2f}   {verdict}")


print("Part 1: the difference candidate - baseline, with its uncertainty")
describe("all questions", BASELINE, CANDIDATE)
for cat in ["facts", "numbers", "not in handbook"]:
    mask = CATEGORY == cat
    describe(cat, BASELINE[mask], CANDIDATE[mask])

print("\nPart 2: if the same pattern held on a bigger test set, how wide would")
print("the interval for 'all questions' be?")
for size in [30, 100, 300, 1000]:
    low, high = bootstrap_interval(BASELINE, CANDIDATE, size=size)
    print(f"  {size:>5} questions: {low:+.2f} to {high:+.2f}   (width {high - low:.2f})")
```

Expected output:

```text
Part 1: the difference candidate - baseline, with its uncertainty
  all questions    n=30  difference +0.20   95% interval -0.07 to +0.43   includes 0: not settled
  facts            n=12  difference +0.42   95% interval +0.00 to +0.75   includes 0: not settled
  numbers          n=12  difference +0.33   95% interval +0.00 to +0.67   includes 0: not settled
  not in handbook  n=6   difference -0.50   95% interval -0.83 to -0.17   excludes 0: a real change

Part 2: if the same pattern held on a bigger test set, how wide would
the interval for 'all questions' be?
     30 questions: -0.07 to +0.43   (width 0.50)
    100 questions: +0.06 to +0.34   (width 0.28)
    300 questions: +0.12 to +0.28   (width 0.16)
   1000 questions: +0.16 to +0.24   (width 0.08)
```

The surprise is in Part 1. The overall improvement of +0.20 has an interval that includes 0, so it is not yet established. The regression of -0.50 has an interval that stays well below 0. On this data we are more sure that B got worse at saying "the handbook does not say" than we are that B got better overall. Do not lean too hard on an interval built from six questions, since the bootstrap is itself unreliable on so few; read it as a loud warning and add more unanswerable questions to the golden set.

Part 2 shows what more data would buy. If the same pattern held, 100 questions would be enough for the interval to clear 0, and going from 30 to 1,000 questions narrows it from 0.50 wide to 0.09 wide. The width shrinks roughly with the square root of the number of questions: about ten times the questions for about a third of the width. That is why "we tried 30 examples" can find a large difference but cannot confirm a small one.

</details>
