These exercises practise telling a mitigation from a solution: two situations to reason about, and two small experiments on problems from the lesson's map.

## Exercise 1: The assistant that forgot last year's products

A company has an assistant fine-tuned on its product documentation. Every week it is fine-tuned a little further, on that week's new and changed documents only, "to keep it up to date". After three months, customers report wrong answers about products that have not changed in a year. The team's test set, which is refreshed each week from the newest documents, shows steady high scores. Explain what is happening, why the test did not show it, and give three remedies with what each costs.

<details>
<summary>Show answer</summary>

**What is happening.** This is the lesson's experiment in slow motion. Each week's fine-tuning is "task B": gradient descent adjusts the weights to fit the new documents, and nothing in the loss protects what the model knew about the old ones. A large model forgets more gradually than our toy, so one week does little harm, but twelve weeks of updates with no old material add up.

**Why the test missed it.** The test set is drawn from the newest documents, so it measures only the most recent task. In the lesson's table that is like reporting the "task B" column and never looking at "task A". To see forgetting you need a **retained test set**: questions about old products that stays fixed and is run after every update.

**Remedies.**

*   **Replay.** Mix a sample of old documents, or of old question-and-answer pairs, into every weekly update. Cost: the old data must be kept and kept correct (a replayed document about a discontinued product teaches the wrong thing), each update is larger, and as the lesson showed, replay narrows the gap without closing it.
*   **Retrain on everything, less often.** Start again from the base model each month and fine-tune on the whole current documentation. This is the lesson's row 4 and is the most reliable. Cost: the compute of a full fine-tune each time, and facts up to a month stale between retrainings.
*   **Stop putting changing facts in the weights.** Keep the model fixed and give it the documents through retrieval (lesson 43). Updating then means updating the document index, which forgets nothing. Cost: a retrieval system to build and evaluate, longer prompts, and answers that depend on the right passage being found.

For facts that change weekly, the third is usually the right design, with fine-tuning kept for stable things such as tone and format. Whichever is chosen, the retained test set comes first: without it the team cannot tell whether any remedy works.

</details>

## Exercise 2: "We have solved hallucination"

A product announcement says: "Our new model no longer makes things up. On a benchmark of 500 factual questions it gave zero false answers, against 61 for the previous version." List the questions you would ask before believing that the open problem of truthfulness has been solved, or even much reduced. Use the lesson's three-part pattern and the habits of lessons 95 and 96.

<details>
<summary>Show answer</summary>

**How many did it answer?** A model that declines every question gives zero false answers. The number that matters is a pair: how many it answered correctly and how many it declined. If the previous version answered 439 correctly with 61 false and the new one answers 250 correctly, declines 250 and makes no errors, that is a different trade, not a solution. Ask for both numbers for both versions.

**Which questions?** Are they like the training data, or unlike it? The open problem is hardest on questions outside what the model has seen, on recent events, and on questions with false premises. A benchmark of well-known facts tests memory, not knowing-what-you-do-not-know. Were the questions, or close copies, in the training data (lesson 61's contamination)? Was the benchmark used during development to tune the model, in which case it is no longer a test (lesson 96's forking paths)?

**Who marked the answers, and how?** "False" needs a judge. If another model did the marking, how reliable is it, and was a sample checked by people (lesson 91)?

**How sure is zero?** Zero errors in 500 does not mean an error rate of zero. A true rate of 1 in 300 would produce zero errors in 500 questions about one time in five. A fair statement is "below about 1%, on questions like these".

**Does it hold when someone tries to break it?** Give the benchmark's authors' questions to people who are trying to elicit a false statement, and to questions phrased differently. Robustness is a separate open problem and interacts with this one.

**Is the confidence calibrated?** When the model does answer, does its stated confidence match how often it is right? That is closer to what progress on this problem would look like than a count of errors on one test.

A reasonable reading of the announcement, if the answers are good: the model is measurably better at declining on this kind of question. That is a mitigation, worth having, and it should be reported as one. The problem on the map, a model that reliably knows the limits of its own knowledge everywhere, is not shown by any single benchmark.

</details>

## Exercise 3: Does it know what it has never seen?

Open the "Run it" tab and pick `exercise_3_knowing_the_unseen.py` from the file list. It trains the lesson's network on the digits 0 to 4 only, and prepares three kinds of input: more images of 0 to 4, images of 5 to 9 (which it has never seen and cannot label correctly), and images of pure noise. The network's only way to express doubt is its confidence, its highest output probability. Complete the TODOs: measure the confidence on each kind of input, count what the network answers for the unseen digits, and try to make it say "I do not know" by refusing to answer below a threshold. You are done when the threshold table is printed. Is there a threshold you would be happy with?

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

# --- The lesson's data and network, in compact form -------------------------------------
digits = load_digits()
X, y = digits.data / 16.0, digits.target
order = np.random.default_rng(0).permutation(len(y))
train, test = order[:1300], order[1300:]
X_train, y_train, X_test, y_test = X[train], y[train], X[test], y[test]
XA, yA = X_train[y_train < 5], y_train[y_train < 5]                 # task A: digits 0-4
XA_test, yA_test = X_test[y_test < 5], y_test[y_test < 5]
XB_test = X_test[y_test >= 5]                                       # digits the network never saw
HIDDEN, LEARNING_RATE, BATCH, EPOCHS = 64, 0.1, 32, 20

rng = np.random.default_rng(0)
net = {"W1": rng.normal(0, np.sqrt(2 / 64), (64, HIDDEN)), "b1": np.zeros(HIDDEN),
       "W2": rng.normal(0, np.sqrt(1 / HIDDEN), (HIDDEN, 10)), "b2": np.zeros(10)}


def probabilities(X):
    """The network's ten output probabilities for each image (softmax of the scores)."""
    hidden = np.maximum(X @ net["W1"] + net["b1"], 0)
    logits = hidden @ net["W2"] + net["b2"]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return hidden, p / p.sum(axis=1, keepdims=True)


rng = np.random.default_rng(1)
for _ in range(EPOCHS):                                              # train on task A only
    shuffled = rng.permutation(len(yA))
    for start in range(0, len(yA), BATCH):
        rows = shuffled[start:start + BATCH]
        hidden, p = probabilities(XA[rows])
        p[np.arange(len(rows)), yA[rows]] -= 1
        p /= len(rows)
        d_hidden = (p @ net["W2"].T) * (hidden > 0)
        net["W2"] -= LEARNING_RATE * hidden.T @ p
        net["b2"] -= LEARNING_RATE * p.sum(axis=0)
        net["W1"] -= LEARNING_RATE * XA[rows].T @ d_hidden
        net["b1"] -= LEARNING_RATE * d_hidden.sum(axis=0)

# --- Three kinds of input ----------------------------------------------------------------
noise = np.random.default_rng(2).uniform(0, 1, size=(300, 64))       # images of nothing at all
groups = [("digits 0-4 (the kind it was trained on)", XA_test),
          ("digits 5-9 (never seen)", XB_test),
          ("random noise (not a digit)", noise)]

print("A network trained only on the digits 0-4. Its confidence = its highest output probability.")
print(f"Accuracy on test images of 0-4: {np.mean(probabilities(XA_test)[1].argmax(axis=1) == yA_test):.1%}")
print("\n   input                                     mean confidence   answers given with confidence > 0.9")
for name, images in groups:
    confidence = probabilities(images)[1].max(axis=1)
    print(f"   {name:<42}{confidence.mean():>15.2f}   {np.mean(confidence > 0.9):>35.0%}")

# What does it call the digits it has never seen?
answers = probabilities(XB_test)[1].argmax(axis=1)
counts = np.bincount(answers.astype(int), minlength=10)
print("\nWhat it answers for the 5-9 images: " + ", ".join(f"'{d}' {counts[d]} times" for d in range(5)))
print(f"Not one of its {len(answers)} answers can be right.")

# A rule to make it say "I do not know": refuse to answer below a confidence threshold.
print("\n   refuse below   real 0-4 images refused   5-9 images still answered   noise still answered")
for threshold in (0.5, 0.7, 0.9, 0.99):
    seen, unseen, junk = [probabilities(images)[1].max(axis=1) for _, images in groups]
    print(f"   {threshold:>12}   {np.mean(seen < threshold):>23.0%}   {np.mean(unseen >= threshold):>25.0%}"
          f"   {np.mean(junk >= threshold):>20.0%}")
```

```text
A network trained only on the digits 0-4. Its confidence = its highest output probability.
Accuracy on test images of 0-4: 99.6%

   input                                     mean confidence   answers given with confidence > 0.9
   digits 0-4 (the kind it was trained on)              0.96                                   86%
   digits 5-9 (never seen)                              0.70                                   16%
   random noise (not a digit)                           0.62                                    7%

What it answers for the 5-9 images: '0' 22 times, '1' 43 times, '2' 14 times, '3' 106 times, '4' 51 times
Not one of its 236 answers can be right.

   refuse below   real 0-4 images refused   5-9 images still answered   noise still answered
            0.5                        0%                         85%                    69%
            0.7                        3%                         51%                    32%
            0.9                       14%                         16%                     7%
           0.99                       52%                          0%                     0%
```

The network is less confident on what it has never seen: 0.70 on unseen digits and 0.62 on noise, against 0.96 on familiar ones. So confidence carries some information. It does not carry enough. With five possible answers, complete ignorance would be a confidence of 0.2, and the network is nowhere near that for inputs it knows nothing about. Shown a digit it has never seen, it most often says "3".

The threshold table shows that there is no good setting. Refusing below 0.7 still answers half of the unseen digits and a third of the noise, every answer wrong. Refusing below 0.99 answers none of them, and refuses more than half of the real 0-4 images that the network would have got right. In between, at 0.9, it wrongly refuses one familiar image in seven and still answers one unseen digit in six.

Why? Nothing in training ever asked the network to be unsure. Every training image had a right answer among the five, and the loss rewarded putting probability on it. "None of the above" was never an option it could learn. A language model is in a better position, since it can be trained on examples of declining, but the underlying difficulty is the one in this table: the model's confidence is produced by the same weights that produce the answer, and they are least reliable exactly where the input is least familiar.

</details>

## Exercise 4: Three tasks and a fixed memory

Open the "Run it" tab and pick `exercise_4_three_tasks_fixed_memory.py` from the file list. It extends the lesson's example: the digits are cut into three tasks learned in turn (0 to 2, then 3 to 5, then 6 to 9), and the replay memory has a fixed total size shared equally among all the digits learned so far. As it stands the memory holds nothing. Complete the TODOs: fill the memory, mix stored images into each batch, and compare budgets of 0, 30 and 300 stored images. You are done when three tables are printed. Watch what happens to task 1 between the second stage and the third.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

# --- The lesson's data, now cut into THREE tasks learned one after another ---------------
digits = load_digits()
X, y = digits.data / 16.0, digits.target
order = np.random.default_rng(0).permutation(len(y))
train, test = order[:1300], order[1300:]
X_train, y_train, X_test, y_test = X[train], y[train], X[test], y[test]
TASKS = [[0, 1, 2], [3, 4, 5], [6, 7, 8, 9]]
HIDDEN, LEARNING_RATE, BATCH, EPOCHS, REPLAY_PER_BATCH = 64, 0.1, 32, 20, 8


def rows_of(labels, wanted):
    return np.flatnonzero(np.isin(labels, wanted))


def new_network(seed=0):
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, np.sqrt(2 / 64), (64, HIDDEN)), "b1": np.zeros(HIDDEN),
            "W2": rng.normal(0, np.sqrt(1 / HIDDEN), (HIDDEN, 10)), "b2": np.zeros(10)}


def train_step(net, X, y):
    hidden = np.maximum(X @ net["W1"] + net["b1"], 0)
    logits = hidden @ net["W2"] + net["b2"]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    p[np.arange(len(y)), y] -= 1
    p /= len(y)
    d_hidden = (p @ net["W2"].T) * (hidden > 0)
    net["W2"] -= LEARNING_RATE * hidden.T @ p
    net["b2"] -= LEARNING_RATE * p.sum(axis=0)
    net["W1"] -= LEARNING_RATE * X.T @ d_hidden
    net["b1"] -= LEARNING_RATE * d_hidden.sum(axis=0)


def accuracy(net, task):
    rows = rows_of(y_test, task)
    hidden = np.maximum(X_test[rows] @ net["W1"] + net["b1"], 0)
    return float(np.mean((hidden @ net["W2"] + net["b2"]).argmax(axis=1) == y_test[rows]))


def make_buffer(old_digits, budget, rng):
    """Row numbers of stored training images: `budget` in total, shared equally
    among all the digits learned so far."""
    per_digit = budget // len(old_digits)
    return np.concatenate([rng.permutation(rows_of(y_train, [d]))[:per_digit] for d in old_digits])


def learn_in_sequence(budget):
    """Train on the three tasks in turn. Returns accuracy on each task after each stage."""
    net, rng, table, old_digits = new_network(), np.random.default_rng(1), [], []
    for task in TASKS:
        rows = rows_of(y_train, task)
        buffer = make_buffer(old_digits, budget, rng) if old_digits and budget else None
        for _ in range(EPOCHS):
            shuffled = rng.permutation(rows)
            for start in range(0, len(rows), BATCH):
                batch = shuffled[start:start + BATCH]
                if buffer is not None:
                    batch = np.concatenate([batch, rng.choice(buffer, size=REPLAY_PER_BATCH)])
                train_step(net, X_train[batch], y_train[batch])
        old_digits = old_digits + task
        table.append([accuracy(net, t) for t in TASKS])
    return table


print("Three tasks learned in turn: digits 0-2, then 3-5, then 6-9. Accuracy on test images.")
for budget in (0, 30, 300):
    table = learn_in_sequence(budget)
    stored = "nothing stored" if budget == 0 else f"{budget} stored images in total, shared among all old digits"
    print(f"\nMemory budget: {stored}")
    print("   after learning   task 1 (0-2)   task 2 (3-5)   task 3 (6-9)")
    for stage, row in enumerate(table):
        cells = "".join(f"{a:>15.0%}" if t <= stage else f"{'-':>15}" for t, a in enumerate(row))
        print(f"   task {stage + 1}        {cells}")
    if budget:
        print(f"   images kept per old digit: {budget // 3} while learning task 2, {budget // 6} while learning task 3")
```

```text
Three tasks learned in turn: digits 0-2, then 3-5, then 6-9. Accuracy on test images.

Memory budget: nothing stored
   after learning   task 1 (0-2)   task 2 (3-5)   task 3 (6-9)
   task 1                    99%              -              -
   task 2                     0%           100%              -
   task 3                     0%             0%            97%

Memory budget: 30 stored images in total, shared among all old digits
   after learning   task 1 (0-2)   task 2 (3-5)   task 3 (6-9)
   task 1                    99%              -              -
   task 2                    94%           100%              -
   task 3                    76%            87%            97%
   images kept per old digit: 10 while learning task 2, 5 while learning task 3

Memory budget: 300 stored images in total, shared among all old digits
   after learning   task 1 (0-2)   task 2 (3-5)   task 3 (6-9)
   task 1                    99%              -              -
   task 2                    95%            99%              -
   task 3                    91%            91%            97%
   images kept per old digit: 100 while learning task 2, 50 while learning task 3
```

With nothing stored, each new task wipes out the ones before it: after the third task the network scores 0% on the first two.

With 30 stored images, task 1 holds at 94% while task 2 is learned, and then falls to 76% while task 3 is learned. Two things changed between those stages. Task 1's share of the memory was halved, from ten images per digit to five, because the same 30 slots now also hold task 2. And the network has now been trained on two rounds of other material since it last saw task 1 in full. Task 2, one stage younger, stands at 87%.

With 300 stored images, nearly a quarter of the training set, tasks 1 and 2 end at 91%. Training on everything together reached about 97% in the lesson. So ten times the memory bought a good deal, and still did not close the gap.

That is the sense in which replay is a mitigation and not an answer. A fixed memory is divided among ever more old tasks, so each is protected less as the sequence grows; a memory that grows with the sequence ends up storing everything, at which point one is simply retraining on all the data. Somewhere between those is a trade between storage, compute and how much forgetting can be tolerated, and for a learner meant to run indefinitely nobody has a way out of the trade.

</details>
