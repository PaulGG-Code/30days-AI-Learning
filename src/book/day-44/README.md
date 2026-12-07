
# Lesson 44: Testing a language-model system: evals

## "It looked good when I tried it"

Our explorer's handbook assistant from Lesson 43 has been answering questions on the trail for a week. Someone rewrites its prompt so that the answers are more complete, tries five questions, likes what they see, and announces that the new version is better. Is it?

Five hand-picked questions are not evidence, for four reasons. The person chose questions they expected to work. They judged the answers knowing which version they hoped would win. A language model's output varies from run to run, so one good answer does not show the next will be good. And five is too small a number to detect anything but a disaster.

Day 5 taught us to judge a classifier on held-out data with a metric. Day 17 added a rule for prompts: keep a set of test inputs and re-run them whenever the prompt changes. This lesson turns that rule into a method. In the field it is called an **eval** (short for evaluation): a fixed set of test cases, a way to score each output, and a summary you can compare between versions. We will build one for the handbook assistant and use it to compare the old prompt, version A, with the new one, version B.

No model is called in today's code. The answers of A and B were written by hand and stored in a table, the way you would store real outputs in a file. Everything that follows the table is exactly what a real evaluation does.

## The golden set

A **golden set** is a list of inputs paired with what a good output looks like. For a question-answering system each entry holds a question and a **reference answer**, an answer a knowledgeable person has approved.

```python
ROWS = [
    ("facts", "Where is the main medical kit kept?", "in the blue barrel in the mess tent",
     "in the steel lockers", 0, "In the blue barrel in the mess tent.", 1),
```

Each row holds a category, the question, the reference, then version A's answer and a person's verdict on it (1 for correct, 0 for wrong), and the same for version B. Our set has 30 rows.

Four habits make a golden set worth having:

*   **Use real inputs.** Collect questions that users really asked, in their own wording. Questions invented by the person who wrote the prompt are the easy ones.
*   **Cover the hard categories on purpose.** Ours has 12 questions about facts, 12 about numbers, and 6 that the handbook cannot answer, where the only correct reply is "The handbook does not say." Cases where the system should refuse, or say it does not know, are the ones people forget to test.
*   **Keep it apart from development.** The examples you looked at while writing the prompt are the equivalent of training data (Day 5). A prompt tuned on them will do well on them. Score on examples the prompt's author has not used.
*   **Let it grow.** Every failure found in real use becomes a new row, so the same mistake cannot return unnoticed.

## Choosing a metric for the task

A metric turns one output and one reference into a number. Which metric is right depends on what the output is.

**Exact match** scores 1 when the output is identical to the reference, character for character, and 0 otherwise. It suits outputs with a single correct form, such as a product code. **Normalised match** first removes differences that do not matter (capital letters, punctuation, the words "a", "an" and "the") and then compares. **Token F1** gives partial credit: it treats both texts as lists of words (tokens) and combines precision and recall, the same F1 as on Day 5, applied to words.

```python
def normalise(text):
    """Lower-case, drop punctuation and the words a/an/the, return the tokens."""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return [word for word in text.split() if word not in ("a", "an", "the")]
```

```python
def token_f1(answer, ref):
    """Overlap between answer and reference tokens, from 0.0 to 1.0."""
    a, r = normalise(answer), normalise(ref)
    shared = sum(min(a.count(tok), r.count(tok)) for tok in set(a))
    if shared == 0:
        return 0.0
    precision = shared / len(a)      # how much of the answer is in the reference
    recall = shared / len(r)         # how much of the reference is in the answer
    return 2 * precision * recall / (precision + recall)
```

Here are all three on our 30 questions, next to the share of answers the person marked correct:

```text
1. OVERALL SCORES on 30 questions (mean of each metric)
   metric                 A     B   B - A
   exact match         0.53  0.53   +0.00
   normalised match    0.60  0.70   +0.10
   token F1            0.75  0.82   +0.06
   person says correct 0.63  0.83   +0.20
```

The four rows tell four different stories about the same answers. Exact match sees no difference between the versions, because B often writes "In the steel lockers." where the reference has "in the steel lockers". Normalised match forgives that and shows B ahead. The person sees the largest gap of all.

Other kinds of output call for other metrics:

*   If the system outputs a **label** (a support ticket routed to "billing" or "technical", a review graded positive or negative), use Day 5's tools unchanged: accuracy, precision, recall and a confusion matrix against labels a person assigned.
*   If the output is **free text with no single right answer** (a summary, an email), use a **rubric**: a short list of criteria, each scored on a small scale. For example: states the correct fact (0 to 2), cites a passage (0 or 1), adds nothing unsupported (0 or 1). A rubric makes two graders, or the same grader on two days, far more consistent than "rate this from 1 to 10".

### When the metric and a person disagree

Automatic metrics compare strings, not meanings. The example prints three answers that show the limits:

```text
   ref 'carbon monoxide'          A said 'carbon dioxide'           F1=0.50  person=0
   ref '13:00'                    B said '1 pm'                     F1=0.00  person=1
   ref '30 kilometres per hour'   A said '50 kilometres per hour'   F1=0.75  person=0
```

"Carbon dioxide" earns half marks for a dangerous error. "1 pm" earns nothing for a correct answer. A wind limit that is wrong by 20 kilometres per hour scores 0.75, because three of its four words are right. Token overlap is useful for spotting large changes across many examples, but always read a sample of the outputs beside their scores.

## Model-graded evaluation: a judge that must itself be tested

Reading every output by hand does not scale, and string metrics miss meaning. The common middle path is a **model-graded evaluation**, often called "LLM as judge": a second language-model call receives the question, the reference answer, the system's output and a rubric, and replies with a grade. A judge can recognise that "1 pm" and "13:00" are the same time, which no string metric can.

A judge is also a model, with the faults of one. Known pitfalls include:

*   **Bias towards style.** Judges tend to reward answers that are long, fluent and confident, whether or not they are right.
*   **Sensitivity to presentation.** When asked to compare two answers, a judge's choice can depend on which is shown first. A different wording of the rubric can shift its grades.
*   **Shared blind spots.** A judge can make the same mistakes as the system it grades, especially when both are the same model, and it may favour answers written in its own style.
*   **Drift.** If the judge model or its prompt changes, old and new scores are no longer comparable.

So the judge must be validated before it is trusted: take a sample of outputs, have a person label them, and measure how often the judge agrees. The example shows how, with a deliberately crude stand-in for a judge, a rule instead of a model:

```python
def rule_judge(answer, ref):
    """A tiny rule-based judge: 'correct' if every reference token is in the answer."""
    a = normalise(answer)
    return int(all(tok in a for tok in normalise(ref)))
```

```text
4. JUDGE vs PERSON on 60 answers
   agreement (accuracy): 0.93
   Cohen's kappa:        0.83
   Where they disagree:
   judge=1 person=0  ref 'marmots'  answer 'snow leopards and marmots'
   judge=0 person=1  ref 'your whistle'  answer 'a whistle'
   judge=0 person=1  ref '13:00'  answer '1 pm'
   judge=1 person=0  ref 'The handbook does not say.'  answer 'The handbook does not say, but probably a two-burner model.'
```

Two numbers measure agreement. Accuracy is the share of answers on which judge and person gave the same verdict. **Cohen's kappa** corrects that for luck: `kappa = (observed agreement - agreement expected by chance) / (1 - agreement expected by chance)`. It is 1 for perfect agreement and 0 when the judge does no better than chance. The correction matters when one verdict is much more common than the other. If 90% of answers are correct, a judge that says "correct" every time agrees with the person 90% of the time and has a kappa of 0.

The list of disagreements is as valuable as the numbers. It shows this judge's character: it passes any answer that contains the right words, even with a wrong addition or a guess attached, and it fails correct answers that are worded differently. You would read the disagreements of a model judge in exactly the same way, then improve its rubric and measure again.

## How sure are we? Sample size and the bootstrap

Version B scores 0.82 on token F1 and A scores 0.75. Before celebrating, ask what would have happened with 30 different questions.

The **bootstrap** answers this using only the data we have. Draw 30 questions at random from our 30 with replacement, so that some appear twice and some not at all. Compute the difference between B and A on that resampled set. Repeat thousands of times. The middle 95% of those differences is a **confidence interval**: a range of values the true difference could plausibly have. Both versions are scored on the same resampled questions each time, which makes this a **paired** comparison.

```python
def bootstrap_difference(a, b, n_resamples=5000, seed=0):
    """95% interval for mean(b) - mean(a), resampling the QUESTIONS with replacement."""
    rng = np.random.default_rng(seed)
    n = len(a)
    picks = rng.integers(0, n, size=(n_resamples, n))   # each row: one fake test set
    diffs = b[picks].mean(axis=1) - a[picks].mean(axis=1)
    return np.percentile(diffs, [2.5, 97.5]), float(np.mean(diffs > 0))
```

```text
2. UNCERTAINTY: token F1 difference B - A = +0.06
   95% bootstrap interval: -0.13 to +0.25
   B came out ahead in 74% of the resampled test sets
   The interval includes 0, so 30 questions cannot yet tell A and B apart.
   Same test on the person's verdicts: +0.20, interval -0.07 to +0.43
```

The interval runs from "A is better by 0.13" to "B is better by 0.25". Even the person's verdicts, where B leads by 20 points, give an interval that still touches zero. Thirty questions are enough to see that B is probably better and not enough to be sure.

A rule of thumb shows why. For a score that is a share of correct answers `p` measured on `n` examples, the standard error is `sqrt(p * (1 - p) / n)`, and the 95% range is roughly two standard errors either side. With `p = 0.75` and `n = 30` that is about plus or minus 0.15. With `n = 300` it is about plus or minus 0.05. To detect small improvements you need hundreds of examples, not dozens. If the model's output varies between runs, run each question several times and average, or that variation is added to the noise.

## One number hides a regression: break it down

Now split the same scores by category.

```text
3. BY CATEGORY (token F1, and the share a person marked correct)
   category           n   F1 A   F1 B  person A  person B
   facts             12   0.63   0.93      0.50      0.92
   numbers           12   0.76   0.81      0.58      0.92
   not in handbook    6   1.00   0.61      1.00      0.50
```

B is much better on facts and numbers. On questions the handbook cannot answer, A always said so, and B invents an answer half the time ("4,100 metres", "5 crowns per minute"). The prompt change that made answers more complete also made the assistant unwilling to say "I don't know". For an expedition, a confident invented answer is the worst failure the assistant has, and the overall score went up while it appeared.

A drop in quality caused by a change is called a **regression**, and catching one is the main daily use of an eval. **Regression testing** means re-running the whole golden set every time anything changes (the prompt, the model, the retriever, the chunk size) and comparing each category with the stored results of the previous version. A sensible release rule has two parts: the overall score must not fall, and no category may fall by more than a set amount. Exercise 3 builds exactly that gate.

## Common mistakes

*   **Testing on the examples used to write the prompt.** The score will be flattering and will not predict behaviour on new inputs. This also happens slowly: if you adjust the prompt after every eval run until the golden set passes, the golden set has become development data. Keep a second set that you run rarely.
*   **Reporting one aggregate number.** Always break results down by category, and read the worst outputs, not only the mean.
*   **Too few examples to tell a real difference.** A change of 0.03 on 30 questions is noise. Report the interval with the score.
*   **Trusting a judge nobody checked.** A model-graded score with no measured agreement against human labels is an opinion of unknown quality.
*   **Choosing the metric that flatters.** Decide the metric before looking at the results.

## How much evaluation is enough

A one-off prompt for a private task does not need a golden set; reading the output is the evaluation. The effort pays off once a system will be changed repeatedly or used by other people. Start small: 30 real examples with categories, like ours, already caught a regression that five casual tries would have missed. Add rows as failures arrive.

You know the eval is working when it can fail. A good golden set contains cases the current system gets wrong, catches a deliberately broken prompt, and gives scores that agree with what careful human reading finds. An eval on which every version scores 1.00 measures nothing.

## Where this leads

Our explorer now has a way to ask "is it better?" and get an answer with an honest margin of doubt. So far the assistant has only produced text. In Lesson 45 it is given tools, the ability to look things up, calculate and send messages, and the question changes from "is the answer right?" to "is the action safe?".

---

*"Trust the system that has passed a test it could have failed, and keep the test."*

**End of Lesson 44**

---
