These exercises practise reading a benchmark result the way an evaluator does: asking what the number can support, doing the arithmetic for long tasks, and then measuring for yourself how many items a comparison needs and how to find a wrong answer key.

## Exercise 1: "Our new model is better"

A team announces that its new model scores 91.4% on a public 1,000-question benchmark, against 90.6% for the previous model, and writes "a clear improvement in reasoning". The benchmark was published on the web three years ago. An audit by other researchers estimated that about 5% of its answer keys are wrong. List the questions you would ask before accepting the claim, and say for each what answer would change your mind.

<details>
<summary>Show answer</summary>

**Is the difference larger than the noise?** With `p` about 0.91 and `n = 1,000`, the standard error of one score is `sqrt(0.91 * 0.09 / 1000)`, about 0.9 points, so each score alone is uncertain by about 1.8 points either side. A gap of 0.8 points is well inside that. Ask for a paired analysis on the same items: how many questions did only the new model get right, and how many only the old one? If the split were, say, 30 against 22, that is not evidence of anything. If it were 12 against 4, the models agree almost everywhere and the gap, although small, might be real.

**How close is the ceiling?** If 5% of keys are wrong, a perfect model scores about 95%. Both models are within five points of that. The benchmark is close to saturated, so what remains is a small number of hard items plus the luck of matching wrong keys. A result on a harder, fresher test would be worth more than this one.

**Has either model seen the test?** A three-year-old public benchmark is very likely to be in web-scale training data. If the new model was trained on more or later data, part of its gain could be memory. Ask for results on a private or recently written set, or on reworded variants of the items. A gain that vanishes on fresh items was contamination.

**Was anything else changed?** The same prompt, the same answer-extraction rule, the same number of attempts, the same sampling settings? A different prompt format alone can move a score by this much.

**Does the test measure "reasoning"?** That is a construct-validity question. Read some items. Even a real 0.8-point gain on this benchmark supports "slightly better on this benchmark", and the wider claim needs evidence from other tests of the same ability.

The honest summary of the evidence as given is "no difference detected".

</details>

## Exercise 2: From ten steps to sixty

An agent completes 80% of a set of tasks that each take about 10 steps. A manager proposes using it for a workflow of about 60 steps and expects "a bit less than 80%". (a) Using the independence assumption, estimate the success rate on 60-step tasks. (b) Give one reason the real figure could be higher and one reason it could be lower. (c) Say what you would measure before deciding, and what you would change in the system to raise the figure.

<details>
<summary>Show answer</summary>

**(a)** If ten steps succeed together 80% of the time, the per-step reliability is `0.8 ** (1 / 10)`, about 0.978. Sixty steps are six blocks of ten, so the estimate is `0.8 ** 6`, about 0.26. Roughly one task in four, not "a bit less than 80%". The same arithmetic says the 50% point is near 31 steps (`log(0.5) / log(0.978)`).

**(b)** Higher: the 20% of failures at ten steps may come mostly from a hard subset of tasks, in which case the tasks the agent can do, it does reliably, and long versions of those succeed more often than the formula says (the "tasks differ" column of the lesson). An agent that checks and repairs its own work also beats the formula. Lower: errors compound. One early mistake puts the agent in a situation its training covered poorly, later steps build on a wrong intermediate result, and a longer task also means a longer context to keep track of, so per-step reliability may fall as the task goes on.

**(c)** Measure, do not extrapolate. Build or collect tasks of 20, 40 and 60 steps that resemble the real workflow, run each several times, and plot success against length with intervals. Record cost and time per task, and read transcripts of failures to see whether they are slips, compounding errors, or tool faults. To raise the figure: add checkpoints where the result so far is verified by a program or a person, so that a slip is caught and repaired instead of carried forward; break the workflow into shorter independently checked pieces; and give the agent tools that report errors clearly. Each check turns one long chain into several short ones, and short chains are where `p ** n` is kind.

</details>

## Exercise 3: How many items does a comparison need?

Model B is truly a little better than model A (abilities 1.3 and 1.0, as in the lesson). Open the "Run it" tab and pick `exercise_3_how_many_items.py` from the file list. Fill in the unpaired and the paired test, then measure, for benchmarks of 100 to 3,200 items, how often each test detects B's lead. You are done when the table shows both detection rates rising with size and the script prints the smallest size at which each test reaches 80%.

<details>
<summary>Show answer</summary>

```python
import numpy as np

SHARPNESS = 2.0
ABILITY_A, ABILITY_B = 1.0, 1.3

def sit_benchmark(ability, difficulty, rng):
    """One model answers every item once. Returns True/False per item."""
    chance = 1.0 / (1.0 + np.exp(-SHARPNESS * (ability - difficulty)))
    return rng.random(len(difficulty)) < chance

def unpaired_detects(a, b):
    n = len(a)
    pa, pb = a.mean(), b.mean()
    standard_error = np.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
    return (pb - pa) > 1.96 * standard_error

def paired_detects(a, b):
    per_item = b.astype(float) - a.astype(float)        # +1, 0 or -1 for each item
    standard_error = per_item.std(ddof=1) / np.sqrt(len(a))
    return per_item.mean() > 1.96 * standard_error

def detection_rates(n_items, repeats=400, seed=0):
    rng = np.random.default_rng(seed)
    found_unpaired = found_paired = 0
    for _ in range(repeats):
        difficulty = rng.normal(0.0, 2.0, n_items)      # a fresh benchmark each time
        a = sit_benchmark(ABILITY_A, difficulty, rng)
        b = sit_benchmark(ABILITY_B, difficulty, rng)
        found_unpaired += unpaired_detects(a, b)
        found_paired += paired_detects(a, b)
    return found_unpaired / repeats, found_paired / repeats

sizes = (100, 200, 400, 800, 1600, 3200)
table = []
print("items   unpaired detects   paired detects")
for n_items in sizes:
    unpaired, paired = detection_rates(n_items)
    table.append((unpaired, paired))
    print(f"{n_items:5d}       {unpaired:6.1%}          {paired:6.1%}")

for column, name in ((0, "unpaired"), (1, "paired")):
    enough = [n for n, row in zip(sizes, table) if row[column] >= 0.80]
    if enough:
        print(f"{name}: at least 80% detection from {enough[0]} items")
    else:
        print(f"{name}: never reaches 80% detection in this table")
```

```text
items   unpaired detects   paired detects
  100         3.5%           21.0%
  200         8.0%           42.2%
  400        22.5%           66.5%
  800        54.5%           92.0%
 1600        94.0%           99.8%
 3200       100.0%          100.0%
unpaired: at least 80% detection from 1600 items
paired: at least 80% detection from 800 items
```

With 100 items even the paired test notices the difference only one time in five: a small benchmark will usually tell you "no difference" about two models that really differ. The paired test reaches 80% detection at 800 items and the unpaired test needs twice as many. Pairing is free, since the per-item results are already there. Two things to carry away: plan the size of a test set from the size of the difference you need to see, and when a comparison finds nothing, report the interval, because "not detected" on 200 items says very little.

</details>

## Exercise 4: Audit the answer key

The lesson's benchmark tops out at 94.2% because 35 answer keys are wrong, but an auditor does not know which. Open the "Run it" tab and pick `exercise_4_audit_the_answer_key.py`. Five strong models have sat the benchmark. Flag the items that all five were marked wrong on, measure how many flagged items really have a wrong key and how many wrong keys were found, correct those keys, and recompute the ceiling and the scores. Then loosen the rule to "at least four of five". You are done when the script prints, for both rules, the number flagged, precision, recall, and the scores after correction.

<details>
<summary>Show answer</summary>

```python
import numpy as np

# --- The lesson's simulated benchmark ------------------------------------------------
N_ITEMS = 600
rng = np.random.default_rng(91)
difficulty = rng.normal(0.0, 2.0, N_ITEMS)
mislabelled = rng.random(N_ITEMS) < 0.06            # hidden from the auditor
SHARPNESS = 2.0

def chance_correct(ability):
    return 1.0 / (1.0 + np.exp(-SHARPNESS * (ability - difficulty)))

def sit_benchmark(ability, rng):
    """Returns, per item, whether the answer KEY marked this model correct."""
    truly = rng.random(N_ITEMS) < chance_correct(ability)
    lucky = rng.random(N_ITEMS) < 1 / 3
    return np.where(mislabelled, ~truly & lucky, truly)

def reported_score(ability, wrong_key):
    """Long-run reported score when the key is wrong on the items in wrong_key."""
    p = chance_correct(ability)
    return np.where(wrong_key, (1 - p) / 3, p).mean()

# --- Five strong models sit the benchmark ----------------------------------------------
PANEL = [3.0, 3.5, 4.0, 4.5, 5.0]
panel_rng = np.random.default_rng(4)
marks = np.array([sit_benchmark(ability, panel_rng) for ability in PANEL])   # 5 x 600

print("Before the audit:")
for ability in (3.0, 5.0, 9.0):
    print(f"  ability {ability:3.1f}: reported score {reported_score(ability, mislabelled):.1%}")

# --- The audit ---------------------------------------------------------------------------
for needed in (5, 4):
    # Flag an item when at least `needed` of the five strong models were marked wrong.
    flagged = (~marks).sum(axis=0) >= needed
    hits = int((flagged & mislabelled).sum())
    precision = hits / flagged.sum()
    recall = hits / mislabelled.sum()
    print(f"\nFlag items that at least {needed} of 5 strong models were marked wrong on:")
    print(f"  {int(flagged.sum())} of {N_ITEMS} items flagged for a person to check")
    print(f"  {hits} of them really have a wrong key (precision {precision:.0%})")
    print(f"  that is {hits} of the {int(mislabelled.sum())} wrong keys (recall {recall:.0%})")
    # The reviewer corrects the key on every flagged item that was really wrong.
    still_wrong = mislabelled & ~flagged
    print(f"  after correcting them: ceiling {1 - still_wrong.mean():.1%}, "
          f"ability 3.0 scores {reported_score(3.0, still_wrong):.1%}, "
          f"ability 5.0 scores {reported_score(5.0, still_wrong):.1%}")

print("\nReviewing a few dozen flagged items is far cheaper than re-checking all 600.")
```

```text
Before the audit:
  ability 3.0: reported score 86.3%
  ability 5.0: reported score 93.3%
  ability 9.0: reported score 94.2%

Flag items that at least 5 of 5 strong models were marked wrong on:
  35 of 600 items flagged for a person to check
  31 of them really have a wrong key (precision 89%)
  that is 31 of the 35 wrong keys (recall 89%)
  after correcting them: ceiling 99.3%, ability 3.0 scores 90.8%, ability 5.0 scores 98.4%

Flag items that at least 4 of 5 strong models were marked wrong on:
  40 of 600 items flagged for a person to check
  33 of them really have a wrong key (precision 82%)
  that is 33 of the 35 wrong keys (recall 94%)
  after correcting them: ceiling 99.7%, ability 3.0 scores 91.0%, ability 5.0 scores 98.7%

Reviewing a few dozen flagged items is far cheaper than re-checking all 600.
```

Agreement among strong models is a cheap pointer to bad labels: 35 items to review instead of 600, and nine in ten of them really are wrong. The few flagged items with a correct key are the very hard ones, which is why a person must review each flag and the key must never be changed automatically to whatever the models said. That would turn the benchmark into a measure of agreement with current models. After the correction the ceiling rises from 94.2% to over 99%, and the benchmark separates strong models again: the gap between abilities 3.0 and 5.0 was 7.0 points and is now 7.6, and the stronger model's score finally shows how few errors it makes. Loosening the rule to four of five finds two more wrong keys at the price of three more false flags. The audit cannot find a wrong key that the models happen to match, so some errors always remain.

</details>
