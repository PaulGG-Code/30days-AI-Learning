
# Lesson 91: Evaluating capable models: benchmarks, saturation and agentic tests

## The measuring pole that ran out

Our explorer carries a pole marked off in hand-widths for measuring snow depth. In the valleys it works well. High on the pass the snow is deeper than the pole is long, and every measurement reads the same: "the full pole". Two drifts, one twice as deep as the other, get the same number. The pole has not broken. It has run out.

Lesson 44 built an evaluation for a small system: a golden set, a metric, a judge and a confidence interval. Those ideas still hold. This lesson is about what goes wrong with them when the model being measured is strong: tests run out, test questions leak, small differences drown in noise, and the work we most want to measure is no longer one answer but a long chain of actions. We carry one worked example throughout, `benchmark_ceiling_and_noise.py`, which simulates a benchmark so that the truth is known and can be compared with what the score reports.

## Why a strong model is harder to measure

A weak model is easy to evaluate, because nearly any test separates it from a better one. With a strong model, four things change.

*   **The test runs out.** A **benchmark** is a fixed set of test items with a scoring rule. When most models answer most items correctly, the benchmark is **saturated**: the scores bunch together near the top and stop telling models apart.
*   **The test leaks.** Lesson 61 showed **contamination**: published test questions end up in training data. The more data a model is trained on, the more likely it has seen them.
*   **The differences get small.** Going from 60% to 75% is visible on a hundred questions. Going from 91% to 92% is not, and yet that one point is a ninth of the remaining errors.
*   **The tasks get long.** A capable model is asked to do work, not answer a quiz question: fix a fault in a codebase, carry out a study over many steps. Such tasks are expensive to build, slow to run and hard to mark.

## A benchmark we can see inside

To study a benchmark we need one where the truth is known, so we simulate one. The model is borrowed from educational testing, where it is called an **item-response model**. Each test item has a **difficulty**, a single number. Each model has an **ability**, also a single number. The chance of a correct answer depends only on the gap between the two:

```python
def chance_correct(ability):
    """Item-response model: the chance of a truly correct answer on each item.
    Ability far above the difficulty -> near 1. Far below -> near 0."""
    return 1.0 / (1.0 + np.exp(-SHARPNESS * (ability - difficulty)))
```

This is the sigmoid curve of Day 6, which squashes any number into the range 0 to 1. When ability equals difficulty the chance is one half. Our benchmark has 600 multiple-choice items with four options each, and difficulties spread around zero.

One more ingredient makes it realistic. Test sets are written and labelled by people, and people make mistakes. Published audits of widely used test sets have found wrong labels in a few percent of items. We mark 6% of our items as **mislabelled**: the answer key points at a wrong option. On those items a correct answer is marked wrong, and a wrong answer matches the key by luck one time in three.

Everything here is a simulation. No real model has a single "ability" number, and real items differ in more than difficulty. The simulation is useful because it lets us print two columns that reality never shows side by side: how often the model was truly right, and what the benchmark reported.

## Saturation: the ceiling is below 100%

```text
PART 1. The score curve flattens below 100%
  600 items, 35 with a wrong answer key -> the highest score a perfect model can get is 94.2%
  ability   true accuracy   reported score   items still undecided
      -2       16.0%           17.0%             196
      -1       30.3%           30.3%             271
       0       47.9%           46.7%             311
       1       66.2%           63.7%             285
       2       81.2%           77.6%             207
       3       90.9%           86.3%             119
       4       96.2%           91.0%              58
       5       98.8%           93.3%              24
       6       99.7%           94.0%               4
       7      100.0%           94.1%               0
```

Read the two ends of the table. Between ability 0 and 1 the reported score moves 17 points. Between ability 5 and 6 the model's true error rate falls from 1.2% to 0.3%, a fourfold improvement, and the reported score moves by 0.7 of a point. The curve has flattened, and it has flattened at 94.2%, not 100%, because a perfect model is marked wrong on every mislabelled item.

Two practical consequences follow. First, a score close to the ceiling says "this test is finished", not "this ability is finished". The last column counts the items whose outcome is still uncertain for a model of that ability. At ability 5 the whole comparison rests on 24 items, plus the luck of the mislabelled ones. Second, a model that scores above a known ceiling deserves suspicion, not applause: one way to match a wrong answer key is to have memorised it.

What people do about saturation: build harder benchmarks, audit and correct the labels of existing ones, and report the error rate (100% minus the score) so that halving the errors looks like the large change it is. Every benchmark has a useful life, and a strong model shortens it.

## Does the score measure what you care about?

Two questions come before any statistics.

**Has the model seen the test?** Lesson 61 covered how to detect verbatim leaks and why rewordings escape detection. The defences used in practice are test sets that are kept private and never published, items written after the model's training data was collected, and fresh variants of old items (new numbers, new names) to see whether the score survives. A score on a public benchmark, for a model trained on the public web, is an upper estimate until shown otherwise.

**Does the test measure the ability?** **Construct validity** is the term, from the measurement of human abilities, for whether a test measures the thing its name claims. A benchmark named "reasoning" may reward recognising a familiar puzzle format. A coding benchmark made of short self-contained functions says little about work in a large codebase. Multiple-choice questions can sometimes be answered by eliminating implausible options without knowing the subject. The check is always the same: read the items, read the model's wrong and right answers, and ask whether someone who scored well on this would be able to do the real task you have in mind. A benchmark score is evidence about a benchmark. Treating it as evidence about an ability is a further step that needs its own argument.

## A score is an estimate

The 600 items are a sample from all the questions that could have been asked. A different 600 would give a different score. Lesson 44 gave the rule of thumb: for a share `p` measured on `n` items, the **standard error** (the typical size of the sampling wobble) is `sqrt(p * (1 - p) / n)`, and a **95% confidence interval** reaches about 1.96 standard errors either side.

```text
PART 2. The same model, test sets of different sizes (ability 1.0)
  first  50 items: score 52.0%, 95% interval 38.2% to 65.8%  (+-13.8%)
  first 200 items: score 58.5%, 95% interval 51.7% to 65.3%  (+-6.8%)
  first 600 items: score 63.7%, 95% interval 59.8% to 67.5%  (+-3.8%)
```

Even with 600 items the interval is nearly four points either side. Now compare two models. Model B is a little more able than model A, and we know the truth: in the long run B scores 4.7 points higher. A natural way to compare them is to give each its own interval and see whether the intervals overlap, or to combine the two standard errors. That is an **unpaired** comparison, and it throws information away. Both models sat the *same* items. Most items are easy for both or hard for both, and that shared variation tells us nothing about which model is better. A **paired** comparison looks at each item separately and keeps only the difference:

```python
    # Unpaired: pretend the two scores came from two different test sets.
    half_unpaired = 1.96 * np.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
    # Paired: one number per item (+1 B only, -1 A only, 0 both the same).
    per_item = b_marked.astype(float) - a_marked.astype(float)
    half_paired = 1.96 * per_item.std(ddof=1) / np.sqrt(n)
```

```text
PART 3. Model A (ability 1.0) against model B (ability 1.3), same 600 items
  the truth (long-run reported scores): A 63.7%, B 68.4%
  this run: A scores 64.2%, B scores 69.2%, difference +5.0%
  both right 350, both wrong 150, only A right 35, only B right 65
  unpaired 95% interval: -0.3% to +10.3%   -> includes 0
  paired   95% interval: +1.8% to +8.2%   -> excludes 0
  over 2000 repeats: unpaired detects B's lead in 32%, paired in 78%
  paired test on two runs of the SAME model: 'difference' declared in 5% (5% expected)
```

On 500 of the 600 items the two models agree, and those items cannot favour either. The whole comparison is carried by the 100 items where they differ: 65 for B, 35 for A. The paired interval is much narrower, and it excludes zero where the unpaired one does not. One run could be luck, so the example repeats the experiment 2,000 times: the unpaired comparison notices B's lead in about a third of the repeats, the paired one in more than three quarters. The last line is the check on the method itself. Comparing a model with a second run of itself declares a difference 5% of the time, which is what a 95% interval is designed to do. (Counting the items where two models disagree and testing the split is known as McNemar's test. The bootstrap of lesson 44, resampling items, gives much the same interval.)

The rule that follows: a difference smaller than the noise is not a result. If two models are within each other's paired interval, the correct report is "no difference detected on this test", along with the interval.

## Who marks the answers

Every score depends on a **grader**, the procedure that decides whether an answer is right.

*   **Exact match** against a key. Cheap and repeatable, and it marks a correct answer wrong when it is phrased differently.
*   **Programmatic checks**: run the code against tests, verify the number, check the final state of an environment (lesson 76). The most trustworthy kind where the task allows it, and only as good as the check.
*   **Model-graded**: another model reads the answer against a rubric. Lesson 44 showed that such a judge must itself be tested against human verdicts, because it has an error rate of its own.
*   **Human grading**. The reference for open-ended work, and slow, costly and imperfect: people disagree with each other, so their agreement rate should be measured too.

A grader's errors do not just add noise. They bend the scale:

```text
PART 4. A model-graded benchmark: the grader passes 10% of wrong answers
        and fails 4% of right ones
  true accuracy 50% -> reported 53.0%   corrected with known error rates: 50%
  true accuracy 80% -> reported 78.8%   corrected with known error rates: 80%
  true accuracy 90% -> reported 87.4%   corrected with known error rates: 90%
  true accuracy 99% -> reported 95.1%   corrected with known error rates: 99%
```

A weak model is flattered and a strong one is penalised, so the scores are squeezed together and the gap between 90% and 99% shrinks from 9 points to under 8. If the two error rates have been measured against human verdicts, the squeeze can be undone, as the last column shows. That correction assumes the grader errs equally for every model. The dangerous case is a grader that favours one model's style, for example longer or more confident answers. Then the comparison is biased, and only checking the grader separately on each model's answers reveals it.

## Agentic evaluations: tasks with many steps

Lesson 77 trained an agent and scored it on whole errands. An **agentic evaluation** does this for a capable model: it is given a goal, tools and an environment, takes as many steps as it needs, and a check on the end state decides success. The central arithmetic is short. If each step succeeds with probability `p` and the task needs all `n` steps, then, when steps succeed or fail independently of each other, the whole task succeeds with probability `p ** n`.

```text
PART 5. A task succeeds only if every step does: success = p ** n
  per-step p      1 steps   5 steps  10 steps  20 steps  50 steps 100 steps   50% horizon
    0.900         90.0%     59.0%     34.9%     12.2%      0.5%      0.0%        7 steps
    0.950         95.0%     77.4%     59.9%     35.8%      7.7%      0.6%       14 steps
    0.990         99.0%     95.1%     90.4%     81.8%     60.5%     36.6%       69 steps
    0.999         99.9%     99.5%     99.0%     98.0%     95.1%     90.5%      693 steps
```

A model that is right 95 times in 100 on single steps finishes a 50-step task less than one time in twelve. The last column is the task length at which success falls to one half. Each tenfold cut in the per-step error rate lengthens it about tenfold. This is why success rate is reported *against task length*, and why some published work summarises an agent by the length of task, measured in the time a skilled person would need, that it completes half the time.

Independence is an assumption, and real agents break it in both directions:

```text
  Simulated agents, average per-step reliability 0.95 in every row:
  steps   formula p**n   independent   notices+repairs half   tasks differ
      5      77.4%         77.2%           88.0%             77.9%
     10      59.9%         59.0%           77.5%             66.1%
     20      35.8%         34.6%           60.8%             53.6%
     50       7.7%          7.8%           29.2%             40.7%
```

An agent that notices and repairs half of its slips does far better than the formula, which is why checking one's own work matters so much on long tasks. When tasks differ, half easy and half hard with the same average, long tasks succeed more often than `p ** n` predicts, because the easy half keeps succeeding: the average hides two different populations. And lesson 77 showed the opposite case, where one mistake takes the agent into unfamiliar territory and makes the next mistake more likely, so that results are worse than the formula. Treat `p ** n` as the first estimate and measure the curve.

Three more things belong in every agentic report. **Cost and time per task**: tokens, tool calls and minutes, because a success that costs more than a person's time is not yet useful, and the number of attempts allowed must be stated, since "succeeded at least once in five tries" is a far easier bar than "succeeded on the first". **Sandboxing**: the agent runs code and takes actions, so the evaluation runs in an isolated environment with no real credentials, reset between runs, and built so that the agent cannot read the expected answers or edit the checker (lessons 45 and 76). **Transcripts**: a failed run may be a broken tool or a time-out and not the model's failure, and a passed run may have passed for the wrong reason. Reading a sample of both is part of the evaluation.

## When the model can tell it is being tested

One more difficulty has no simulation, because it is not about arithmetic. An evaluation predicts behaviour in use only if the model behaves the same way in both. Test scenarios are often recognisably artificial: tidy, self-contained, with invented names and a convenient dilemma. A capable model may be able to tell. Researchers have reported models remarking that a situation looks like a test, and it is a recognised concern that behaviour measured under test may then differ from behaviour in deployment. That matters most for safety evaluations, where the question is what a model would do when nobody is checking.

No complete answer exists. Partial ones: make evaluations resemble real use as closely as possible, compare behaviour on test-like and realistic versions of the same task, examine a sample of real (consented, anonymised) usage, and look inside the model with the tools of lessons 87 to 90 for signs that it represents "this is a test". State this limit when you report a safety result.

## Common mistakes, and how to know it is working

*   **Reporting a score with no interval.** A number without its uncertainty invites readers to trust differences that are noise.
*   **Comparing models unpaired when they sat the same items**, or, worse, on different items, prompts or settings. Change one thing at a time.
*   **Tuning on the test.** Every prompt change chosen because it raised the benchmark score leaks a little of the test into the system. Keep a development set for tuning and a held-out set that is used rarely.
*   **Trusting a model grader that was never checked against people.**
*   **Quoting one agentic success rate** without task length, attempts, cost, or a look at the transcripts.

You know an evaluation is working when: a model compared with itself shows no difference; a deliberately weakened model scores clearly lower; the score moves when the ability moves, and does not move when only the phrasing of the questions does; and a person who reads twenty transcripts agrees with the verdicts.

When not to rely on a benchmark at all: when it is saturated, when it is public and old, or when the decision in front of you is about your own task. Then build a small private evaluation from your own cases, as lesson 44 did.

## What changes at scale, and where this leads

Our benchmark is a simulation with one ability number per model. Real evaluation suites at large labs and independent evaluators contain many benchmarks, private held-out sets, agentic tasks that run for hours in purpose-built environments, human studies, and statistical reporting of the kind shown here. The costs are real: a long agentic suite can use a meaningful share of the compute and attention of a release. The principles do not change: know your ceiling, keep the test unseen, report the interval, pair the comparison, check the grader, and plot success against length.

An evaluation measures how a model behaves on the cases we thought to write. Lesson 92 turns to the cases we did not think of: red-teaming, the deliberate search for the ways a system fails, so that they can be fixed before anyone else finds them.

---

*"A pole too short for the snow still gives a number; the careful explorer writes beside it how long the pole was."*

**End of Lesson 91**

---
