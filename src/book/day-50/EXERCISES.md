These exercises make you run the capstone checklist yourself, first on paper for two new situations and then in code on a second dataset, from the cost of errors through to watching the model after launch.

## Exercise 1: Same model, two thresholds

One team builds a classifier that outputs the probability that a message is unwanted. Two products want to use it. Product A is a spam filter for a personal mailbox: a real email hidden in the spam folder is judged 20 times as bad as a spam email reaching the inbox. Product B flags card transactions for a human fraud analyst: a missed fraud is judged 50 times as bad as an analyst looking at a legitimate transaction. For each product, say which error is the false positive and which the false negative, use the lesson's rule of thumb to estimate a threshold, and say what each product gives up by using it.

<details>
<summary>Show answer</summary>

Take "positive" to mean "the model raises a flag".

**Product A, spam filter.** A false positive is a real email sent to spam (cost 20). A false negative is spam in the inbox (cost 1). Rule of thumb: flag when `p >= cost_FP / (cost_FP + cost_FN) = 20 / 21`, about 0.95. The filter acts only when it is nearly certain. It gives up recall: plenty of spam will get through, and that is the right trade, because losing a real email is so much worse.

**Product B, fraud review.** A false positive is a legitimate transaction sent to the analyst (cost 1). A false negative is a missed fraud (cost 50). Rule of thumb: `1 / 51`, about 0.02. Almost any suspicion triggers a review. It gives up precision: most flagged transactions will be legitimate, and the analysts' workload is the price.

The same model serves both with thresholds at opposite ends of the scale. The threshold is part of the product, not part of the model. Two cautions from the lesson apply: the rule of thumb assumes the probabilities can be trusted, so each team should confirm its threshold with a cost sweep on out-of-fold predictions; and the cost ratios must come from the product owners. For product B there is also a practical limit the ratio does not capture: analysts can only review so many cases a day.

</details>

## Exercise 2: The alarm in March

A model that predicts which subscribers will cancel went live in January. Whether a subscriber really cancelled is only known 60 days later. In mid-March the monitoring report shows: the average of the `monthly_price` feature has moved by 0.8 training standard deviations, and the share of subscribers flagged as "likely to cancel" has doubled. A colleague says: "The model has drifted. Retrain it tonight on the last two weeks of data." What do you do, and in what order?

<details>
<summary>Show answer</summary>

Not that, for two reasons. The last two weeks have no labels yet (they arrive in 60 days), so there is nothing to retrain on. And nobody yet knows what changed.

1.  **Find the cause.** A shift of 0.8 standard deviations in one feature is far too large to be chance. Is it a fault or a fact? A fault would be a currency or unit change, tax suddenly included, or a broken join upstream. A fact would be that the company really did raise its prices.
2.  **If it is a fault,** fix the data pipeline, re-run the affected predictions, and leave the model alone. Retraining would teach it the fault.
3.  **If it is a fact,** the world has changed, and the model is now being asked about prices it rarely or never saw in training. Its doubled flag rate might be right (price rises do cause cancellations) or might be an extrapolation it cannot support. Without labels you cannot tell, so say so: warn the people who use the flags, check a sample of flagged subscribers by hand, and consider falling back to a simpler rule for decisions that are expensive to get wrong.
4.  **When labels arrive,** measure performance on the post-change period against the floor set before launch. If it has dropped, retrain on data that includes the new prices, and take the new model through the whole checklist: baseline, cross-validation, threshold, test set, subgroups, updated model card.
5.  **Release carefully and keep the old version** (Day 27): compare the two before switching, and be able to roll back.

The input alarm did its job. It bought two months of warning before the labels could have shown anything.

</details>

## Exercise 3: Costs and threshold on a new problem

Open the "Run it" tab and pick `exercise_3_costs_and_threshold.py` from the file list. A factory wants to know which machines will fail in the coming week. The data is synthetic: 3,000 machine-weeks, four sensor readings, about 7% failures. A missed failure costs 20 and a false alarm (a needless inspection) costs 1. As it stands, the script only scores the model at threshold 0.5. Complete the TODOs: score the "never fails" baseline, choose the threshold that minimises cost on the out-of-fold probabilities, and compare both thresholds and the baseline on the test set. You are done when the chosen threshold is well below 0.5 and its test cost is less than half the cost at 0.5. Before you run it, use the rule of thumb to predict the threshold.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COST_MISSED_FAILURE, COST_FALSE_ALARM = 20, 1

# --- Synthetic data -------------------------------------------------------------------
rng = np.random.default_rng(0)
n = 3000
temperature = rng.normal(70, 8, n)        # degrees C
vibration = rng.gamma(4, 0.5, n)          # mm/s
age = rng.uniform(0, 15, n)               # years in service
load = rng.normal(60, 15, n)              # percent of rated load
risk = (0.09 * (temperature - 70) + 1.1 * (vibration - 2) + 0.12 * (age - 7.5)
        + 0.02 * (load - 60) - 3.4)
y = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)       # 1 = failed that week
X = np.column_stack([temperature, vibration, age, load])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)
print(f"{len(X_train)} machine-weeks for training, {len(X_test)} locked away for testing")
print(f"failures in training: {y_train.sum()} ({y_train.mean():.1%})")

def total_cost(flagged, truth):
    missed = int(((flagged == 0) & (truth == 1)).sum())
    false_alarms = int(((flagged == 1) & (truth == 0)).sum())
    return COST_MISSED_FAILURE * missed + COST_FALSE_ALARM * false_alarms

def describe(flagged, truth):
    caught = int(((flagged == 1) & (truth == 1)).sum())
    return (f"caught {caught} of {int(truth.sum())} failures, "
            f"{int(flagged.sum()) - caught} false alarms, cost {total_cost(flagged, truth)}")

# --- Step 4: the trivial baseline ---------------------------------------------------------
never = np.zeros_like(y_train)
print(f"\nBaseline 'never fails': accuracy {(never == y_train).mean():.3f}, {describe(never, y_train)}")

# --- Step 5: a first model, with out-of-fold probabilities ------------------------------------
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
probability = cross_val_predict(model, X_train, y_train, cv=5, method="predict_proba")[:, 1]
print(f"\nModel at threshold 0.5 (cross-validated): {describe(probability >= 0.5, y_train)}")

# --- Step 6: choose the threshold from the costs -------------------------------------------------
thresholds = np.round(np.arange(0.02, 0.61, 0.02), 2)
costs = [total_cost(probability >= t, y_train) for t in thresholds]
best_threshold = float(thresholds[int(np.argmin(costs))])
print(f"Model at threshold {best_threshold} (cross-validated): "
      f"{describe(probability >= best_threshold, y_train)}")
print(f"Chosen threshold: {best_threshold}")

# --- Step 7: open the test set once -----------------------------------------------------------------
model.fit(X_train, y_train)
test_probability = model.predict_proba(X_test)[:, 1]
print(f"\nTest set at threshold {best_threshold}: {describe(test_probability >= best_threshold, y_test)}")
print(f"Test set at threshold 0.5:  {describe(test_probability >= 0.5, y_test)}")
print(f"Test set, 'never fails':    {describe(np.zeros_like(y_test), y_test)}")
```

Output:

```text
2100 machine-weeks for training, 900 locked away for testing
failures in training: 158 (7.5%)

Baseline 'never fails': accuracy 0.925, caught 0 of 158 failures, 0 false alarms, cost 3160

Model at threshold 0.5 (cross-validated): caught 26 of 158 failures, 19 false alarms, cost 2659
Model at threshold 0.06 (cross-validated): caught 139 of 158 failures, 517 false alarms, cost 897
Chosen threshold: 0.06

Test set at threshold 0.06: caught 56 of 68 failures, 243 false alarms, cost 483
Test set at threshold 0.5:  caught 10 of 68 failures, 6 false alarms, cost 1166
Test set, 'never fails':    caught 0 of 68 failures, 0 false alarms, cost 1360
```

The rule of thumb says `1 / (1 + 20)`, about 0.05, and the sweep picks 0.06.

Look at what the default threshold would have shipped. At 0.5 the model catches 10 of 68 failures on the test set. Its accuracy there is about 93%, a whisker above the baseline's 92.4%, and it costs 1166 against the baseline's 1360: an expensive way to do almost nothing. At 0.06 the same model catches 56 of 68 and the cost falls to 483. Nothing about the model changed between those two lines.

The price is 243 inspections that find nothing, about a quarter of all machine-weeks. Whether the factory can carry out that many is a question for the factory, and a good example of why step 1 has to involve the people who own the decision.

</details>

## Exercise 4: Ship it and watch it

Open the "Run it" tab and pick `exercise_4_ship_and_watch.py`. This extends exercise 3: the model and its threshold of 0.06 are given. Package the model with its threshold and training statistics, save it to an in-memory buffer and reload it, then complete `drift_check` and run it on two weeks of new data. In week 2 one sensor has developed a fault. You are done when the script prints `True` for the reload check, flags exactly one sensor in week 2 and none in week 1, and you can say what the fault did to the failures caught.

<details>
<summary>Show answer</summary>

```python
import io
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SENSORS = ["temperature", "vibration", "age", "load"]
THRESHOLD = 0.06

# --- The data and model from exercise 3 -----------------------------------------------
rng = np.random.default_rng(0)
n = 3000
temperature = rng.normal(70, 8, n)
vibration = rng.gamma(4, 0.5, n)
age = rng.uniform(0, 15, n)
load = rng.normal(60, 15, n)
risk = (0.09 * (temperature - 70) + 1.1 * (vibration - 2) + 0.12 * (age - 7.5)
        + 0.02 * (load - 60) - 3.4)
y = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)
X = np.column_stack([temperature, vibration, age, load])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)

# --- Package, save, reload ----------------------------------------------------------------
package = {
    "model": model,
    "threshold": THRESHOLD,
    "train_mean": X_train.mean(axis=0),
    "train_std": X_train.std(axis=0),
    "n_train": len(X_train),
}
buffer = io.BytesIO()
pickle.dump(package, buffer)
buffer.seek(0)
loaded = pickle.load(buffer)
identical = np.array_equal(model.predict_proba(X_test), loaded["model"].predict_proba(X_test))
print(f"Reloaded copy gives identical probabilities: {identical}")

# --- Two weeks of incoming data -----------------------------------------------------------------
week_1 = X_test[: len(X_test) // 2].copy()
week_2 = X_test[len(X_test) // 2:].copy()
truth_1, truth_2 = y_test[: len(X_test) // 2], y_test[len(X_test) // 2:]
week_2[:, 1] *= 0.7        # the fault (pretend you cannot see this line)

def drift_check(batch):
    """Shift of each sensor's average, in training standard deviations, and the alarm level."""
    shift = np.abs(batch.mean(axis=0) - loaded["train_mean"]) / loaded["train_std"]
    alarm_level = 3 * np.sqrt(1 / len(batch) + 1 / loaded["n_train"])
    return shift, alarm_level

for name, batch, truth in [("Week 1", week_1, truth_1), ("Week 2", week_2, truth_2)]:
    shift, alarm_level = drift_check(batch)
    flagged = loaded["model"].predict_proba(batch)[:, 1] >= loaded["threshold"]
    caught = int((flagged & (truth == 1)).sum())
    print(f"\n{name}: {len(batch)} machine-weeks, alarm level {alarm_level:.2f} std")
    for sensor, value in zip(SENSORS, shift):
        print(f"   {sensor:<12} shift {value:.2f} std  {'DRIFT' if value > alarm_level else 'ok'}")
    print(f"   share flagged for inspection: {flagged.mean():.0%}")
    print(f"   once the week is over: caught {caught} of {int(truth.sum())} failures")
```

Output:

```text
Reloaded copy gives identical probabilities: True

Week 1: 450 machine-weeks, alarm level 0.16 std
   temperature  shift 0.02 std  ok
   vibration    shift 0.04 std  ok
   age          shift 0.02 std  ok
   load         shift 0.01 std  ok
   share flagged for inspection: 31%
   once the week is over: caught 27 of 36 failures

Week 2: 450 machine-weeks, alarm level 0.16 std
   temperature  shift 0.04 std  ok
   vibration    shift 0.58 std  DRIFT
   age          shift 0.10 std  ok
   load         shift 0.06 std  ok
   share flagged for inspection: 15%
   once the week is over: caught 18 of 32 failures
```

Week 1 is clean: every shift is far below the alarm level. In week 2 the drift check points at `vibration` and nothing else, using no labels at all. The share of machines flagged for inspection has halved, from 31% to 15%, which is a second warning that needs no labels.

When the week is over, the labels show the damage: 18 of 32 failures caught (56%) against 27 of 36 (75%) the week before. The vibration sensor is reading 30% low, so machines that are shaking themselves apart look healthy.

The right response is to repair or recalibrate the sensor, not to retrain: the relationship between real vibration and failure has not changed. Had you retrained on week 2's readings, the model would have learned the faulty scale, and it would have been wrong again the day the sensor was fixed.

</details>
