
# Lesson 50: Capstone: take a model from question to shipped

## The last camp before the summit

Fifty lessons ago our explorer could not have said what a model was. Today the explorer packs for one complete climb: a single model, taken from a question somebody actually asks to something released and watched. No new algorithm appears in this lesson. What is new is the order, and the insistence on doing every step, including the dull ones that decide whether a model helps anyone.

Day 25 gave a nine-step pipeline, from problem definition to deployment, and Day 27 described life after launch. This lesson goes deeper at both ends: before the modelling (what are we deciding, and what do mistakes cost?) and after it (thresholds, subgroups, a written record, saving, monitoring). Treat it as a checklist you can reuse; it is summarised near the end.

One dataset carries the whole lesson: scikit-learn's breast cancer data, 569 tumour samples with 30 measurements each, labelled malignant or benign. It suits the theme because the two kinds of error are so unequal. **This is a teaching example and not medical advice.** The costs below are invented to show the method.

## Step 1: Frame the question and price the errors

"Predict cancer" is not a question a model can be built for. A usable question names the decision that follows: *given these measurements, should this sample be flagged for urgent follow-up?* A person still makes the diagnosis. The model orders the queue.

Next, before any data is loaded, write down what each mistake costs. Day 5 named them: a **false negative** is a malignant tumour that was not flagged, and a **false positive** is a benign one that was. They are not equally bad, and the code should say so:

```python
COST_FALSE_NEGATIVE = 10
COST_FALSE_POSITIVE = 1

def total_cost(flagged, truth):
    false_negatives = int(((flagged == 0) & (truth == 1)).sum())
    false_positives = int(((flagged == 1) & (truth == 0)).sum())
    return COST_FALSE_NEGATIVE * false_negatives + COST_FALSE_POSITIVE * false_positives
```

In real work those two numbers do not come from you. They come from the people who own the decision, and getting them to name a ratio, even a rough one, is among the most useful things you can do. From here on, the score we care about is cost, and accuracy is a side note.

## Step 2: Get to know the data

Look before modelling: how many rows, how many of each class, anything missing, what scale each column is on. And check what the labels mean:

```python
y = (data.target == 0).astype(int)               # 1 = malignant, 0 = benign
```

In this dataset 0 means malignant and 1 means benign, the reverse of what most people assume. A model trained without noticing would report "recall" for the wrong class, and every later number would be quietly upside down. Checking the meaning of the label takes a minute.

```text
Step 2. 569 tumours, 30 features, 0 missing values
   malignant: 212 (37%)   benign: 357 (63%)
   feature scales differ widely: 'mean area' averages 655, 'mean smoothness' 0.096, so we will scale
```

## Step 3: Lock the test set away and build a trivial baseline

A quarter of the data (143 tumours) goes into a locked test set, stratified so both parts keep the same class balance. It will be opened once, in step 6.

Then the baseline: the dumbest rule that could possibly be used. Here it is "always say benign", the majority class.

```text
Step 3. 426 tumours to work with, 143 locked away until step 6
   Baseline 'always benign': accuracy 0.63
   caught 0 of 159 malignant (recall 0.00), 0 false alarms (precision n/a), cost 1590
```

Sixty-three percent accuracy for catching nothing. This line is why accuracy alone cannot be the score, and it gives every later number something to be compared with.

## Step 4: A first model, honestly scored

Start simple: standardise the features, then logistic regression (Day 3). The scaler goes inside a pipeline so that, during cross-validation (Day 5), each fold is scaled using its own training part only.

```python
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
accuracies = cross_val_score(model, X_train, y_train, cv=5)
# Out-of-fold probabilities: every training tumour is scored by a model that never saw it.
probability = cross_val_predict(model, X_train, y_train, cv=5, method="predict_proba")[:, 1]
```

The second call is the one to remember. `cross_val_predict` returns, for every training tumour, the probability given by a model that was trained without it. These **out-of-fold** predictions let us make decisions about the model, such as the threshold, without touching the test set.

```text
Step 4. Logistic regression: accuracy 0.977 (folds: 0.98, 0.98, 0.98, 0.99, 0.96)
   at the default threshold 0.5: caught 152 of 159 malignant (recall 0.96), 3 false alarms (precision 0.98), cost 73
```

From a cost of 1590 to 73. Most people stop here. Seven malignant tumours were missed, though, and each costs ten times a false alarm.

## Step 5: Choose the threshold from the costs

A classifier outputs a probability. The **decision threshold** is how high that probability must be before we act, and 0.5 is only a default. Lowering it flags more samples: recall rises (fewer malignant tumours missed) and precision falls (more false alarms). That is the precision/recall trade-off of Day 5, and the costs tell us where on it to stand.

```python
thresholds = np.round(np.arange(0.05, 0.95, 0.05), 2)
costs = [total_cost(probability >= t, y_train) for t in thresholds]
best_threshold = float(thresholds[int(np.argmin(costs))])
```

```text
   flag if p >= 0.05: caught 158 of 159 malignant (recall 0.99), 46 false alarms (precision 0.77), cost 56
   flag if p >= 0.15: caught 157 of 159 malignant (recall 0.99), 19 false alarms (precision 0.89), cost 39  <- lowest cost
   flag if p >= 0.3 : caught 155 of 159 malignant (recall 0.97), 8 false alarms (precision 0.95), cost 48
   flag if p >= 0.5 : caught 152 of 159 malignant (recall 0.96), 3 false alarms (precision 0.98), cost 73
   flag if p >= 0.9 : caught 139 of 159 malignant (recall 0.87), 0 false alarms (precision 1.00), cost 200
```

The cheapest threshold is 0.15: five more malignant tumours caught, at the price of sixteen more false alarms. Two cautions. The differences between 0.1 and 0.3 come down to one or two tumours, so do not treat 0.15 as exact; the firm conclusion is "well below 0.5". And there is a rule of thumb to check against: if the probabilities are trustworthy, flag when `p >= cost_FP / (cost_FP + cost_FN)`, here 1/11, about 0.09. Both point to the same region.

## Step 6: Open the test set once, then check subgroups

Everything is now fixed: features, model, threshold. Only now is the test set opened.

```text
Step 6. The test set, opened once:
   threshold 0.15: caught 52 of 53 malignant (recall 0.98), 4 false alarms (precision 0.93), cost 14
   threshold 0.5:  caught 49 of 53 malignant (recall 0.92), 1 false alarm (precision 0.98), cost 41
```

The test set agrees with cross-validation, which is what an honest process looks like. If the test result had disappointed, the rule is hard: you may not go back and tune against it. You report it.

An overall score can hide a group that is served badly (Day 23). This dataset has no patient details, so we split by tumour size as a stand-in, and print counts beside every rate:

```text
   cross-validation, small tumours: caught 13 of 14 malignant; 2 false alarms among 199 benign
   cross-validation, large tumours: caught 144 of 145 malignant; 17 false alarms among 68 benign
   test set, small tumours: caught 3 of 3 malignant; 2 false alarms among 68 benign
   test set, large tumours: caught 49 of 50 malignant; 2 false alarms among 22 benign
```

Two findings. In cross-validation, 17 of the 19 false alarms fall on large benign tumours: one group bears most of the cost of our low threshold. And "3 of 3" on small malignant tumours is not evidence of anything; with so few cases, the recall for that group is simply unknown. Both facts belong in the write-up. This is also the moment to run Lesson 47's permutation importance and ask whether the model leans on anything it should not.

## Step 7: Write the model card

A **model card** is a one-page description that travels with a model: what it is for, what it is not for, what data it was built on, how well it did, and where its limits are. The script generates it from the numbers it has just computed, so it cannot fall out of date:

```text
MODEL CARD: tumour-flagger v1 (teaching example, not for clinical use)
Purpose      Flag tumour samples for urgent follow-up. A person makes the decision.
Not for      Diagnosis without review; data measured by a different process.
Threshold    Flag if probability >= 0.15. Chosen by cross-validation to minimise
             cost, with a missed malignancy costed at 10x a false alarm.
Limits       One source, 569 cases, one point in time. Not checked on other
             hospitals, equipment or patient groups.
```

(An excerpt; the script prints the whole card.) Writing "Not for" and "Limits" is uncomfortable, and that is its value: it is where you find out what you have not checked.

## Step 8: Save, reload, verify

A model that exists only inside a running script is not shipped. The second example, `capstone_ship_and_monitor.py`, packages the model together with its threshold, feature order and training statistics, since a model without its threshold is half a decision. It then saves the package with `pickle`, as on Day 27. The browser cannot write files, so the "file" is an in-memory buffer; on your own machine you would use `open("model.pkl", "wb")` and nothing else would change.

```python
buffer = io.BytesIO()                  # behaves like a file, but lives in memory
pickle.dump(package, buffer)
print(f"Step 8. Saved '{package['version']}' ({buffer.tell():,} bytes)")

buffer.seek(0)                         # rewind, as if opening the file again
# Only unpickle files you created yourself: loading a pickle can run code.
loaded = pickle.load(buffer)
before = model.predict_proba(X_test)[:, 1]
after = loaded["model"].predict_proba(X_test)[:, 1]
```

```text
   Reloaded copy gives identical probabilities on all 143 test tumours: True
```

Always run this check. It catches a missing preprocessing step or a mismatched library version on the day you ship, not three weeks later.

## Step 9: Watch it after launch

Day 27 explained drift. Here we watch it happen. The example simulates six months in which, from month 3, the imaging software reports every length a little too small, and a little more so each month. Nobody is told. The check compares each feature's average in the incoming batch with its training average, in training standard deviations, and raises an alarm only when the shift is more than three times what chance alone would produce in a batch that size:

```python
def drift_check(batch):
    shift = np.abs(batch.mean(axis=0) - loaded["train_mean"]) / loaded["train_std"]
    wobble = np.sqrt(1 / len(batch) + 1 / loaded["n_train"])
    return shift, 3 * wobble
```

```text
   month  largest shift  features over alarm level  share flagged  | recall  missed
       1      0.19 std               0 ok                 39%    |  0.98       1
       2      0.19 std               0 ok                 39%    |  0.98       1
       3      0.24 std               0 ok                 37%    |  0.96       2
       4      0.44 std               6 DRIFT              36%    |  0.94       3
       5      0.63 std               7 DRIFT              34%    |  0.91       5
       6      0.83 std               9 DRIFT              33%    |  0.89       6
   (alarm level: 0.29 std; share flagged on the training data: 40%)
```

Everything left of the bar needs no labels and is available the day the data arrives. Recall needs confirmed outcomes, which arrive late. The alarm fires in month 4 and names the size measurements. By month 6 the model misses six malignant tumours where it used to miss one: performance has decayed although the model has not changed at all. Notice month 3 as well: the fault has begun and the alarm is silent, because a small shift is indistinguishable from chance. Monitoring narrows the window of harm. It does not close it.

**When to retrain.** Not automatically. Here the world did not change; a measurement broke, and retraining on broken inputs would teach the model the fault. Fix the cause. Retrain when the world has really moved (new equipment that is staying, a new population), when performance on fresh labels falls below a floor you wrote down before launch, or on a regular schedule if the data is known to shift. A retrained model is a new model: it goes through steps 3 to 8 again, and the old version stays stored for rollback.

## The checklist

1.  State the decision the prediction feeds, and the cost of each kind of error.
2.  Look at the data: size, balance, missing values, scales, and what the label means.
3.  Lock a test set away. Score a trivial baseline.
4.  Build a simple first model. Score it with cross-validation.
5.  Choose the threshold from the costs, using out-of-fold predictions.
6.  Open the test set once. Check subgroups, with counts. Check what the model relies on.
7.  Write the model card, including what it is not for.
8.  Save, reload, and verify identical predictions.
9.  Monitor inputs and outcomes. Decide in advance what triggers a retrain or a rollback.

The common ways to fail are all skipped steps: no baseline, so nobody knows whether 0.93 is good; the threshold left at 0.5; the test set used more than once; a single overall score; nothing written down; no one watching after launch. And one more: building a model when none is needed. If the baseline or a simple rule is good enough, or nobody can say what will be done differently because of the prediction, stop at step 1.

## Looking back, and choosing your first project

Every step here has a home earlier in the course. Day 2 said data comes first. Days 3 and 5 gave us training and honest measurement. Day 23 is why we checked subgroups, Day 25 is the pipeline in the middle, and Day 27 is the watch at the end. The deep dives filled in the rest: stronger models, networks built by hand, language models and the systems around them, and, in this last stage, explanations, forecasts and recommendations. The models differ. The checklist does not.

For your own first project, choose by these tests:

*   **A decision you care about.** Start from "what would I do differently if I knew?"
*   **Data you can actually get,** and are allowed to use: a few hundred labelled rows is enough to begin.
*   **A label you can check,** and a baseline you can state in one sentence.
*   **Low stakes.** Nothing that decides something important about a real person.
*   **Small enough to finish** in two or three weeks, all nine steps included.

A finished small project, with a baseline, a model card and an honest test score, teaches more than an ambitious one abandoned at step 4.

And if you want to go further than a first project, the course continues. Part three (Lessons 51 to 70) rebuilds the foundations an expert needs, beginning with the mathematics in Lesson 51. Part four (Lessons 71 to 100) follows a language model from base model to released assistant, and ends with a capstone in which you build one of your own.

---

*"The summit is one good day; the craft is the checklist that gets you up, and down again, every time."*

**End of Lesson 50**

---
