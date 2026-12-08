These exercises practise the arithmetic and the planning of a release: working out what a safeguard's alerts will really contain, writing a staged release with stopping conditions, and then fitting a threshold to a review team and tuning a monitor yourself.

## Exercise 1: "99% accurate"

A vendor offers a safeguard classifier for a serious kind of misuse and describes it as "99% accurate": it catches 99% of harmful requests and wrongly flags 1% of ordinary ones. Your assistant handles 2 million requests a day, and your best estimate is that 1 request in 20,000 is of this harmful kind. (a) How many alerts a day will there be, and what share of them will be real? (b) The plan is to block every flagged request automatically. What is your advice? (c) What false alarm rate would the classifier need for half of the alerts to be real?

<details>
<summary>Show answer</summary>

**(a)** Harmful requests per day: `2,000,000 / 20,000 = 100`. Caught: 99. Ordinary requests: 1,999,900, of which 1% are flagged: about 20,000. Total alerts: about 20,100 a day. Precision: `99 / 20,100`, about 0.5%. One alert in 200 is real.

**(b)** Do not block on this alone. Blocking would refuse about 20,000 legitimate requests a day, 1% of all traffic, in order to stop 99. Users would meet unexplained refusals daily and the safeguard would be switched off or worked around within a week. Options, roughly in order: use the classifier as a first stage whose alerts go to a second, more careful check (a stronger model or a rule that needs more evidence) and act only when both agree, after measuring that the two do not make the same mistakes; use a much higher threshold for the blocking action and the lower one only for logging or review; if people are to review alerts, note that 20,000 a day is far more than a team can read, so the review threshold must also be higher or reviews must be sampled. Whichever is chosen, measure the false alarms in shadow mode on real traffic before anything blocks.

**(c)** Half of the alerts are real when false alarms equal true alerts: about 99 a day out of 1,999,900 ordinary requests, a false alarm rate of about 0.005%, or 1 in 20,000. In general, for precision of one half the false alarm rate has to come down to about the base rate times the recall. That is two hundred times better than the 1% on offer, which shows how demanding rare-event detection is and why "99% accurate" was the wrong description to be impressed by.

</details>

## Exercise 2: A release plan for a new tool

Your team is about to give an existing, widely used assistant a new ability: it can send email from the user's account when asked. Write a staged release plan. For each stage say who gets it, what you watch, and what would make you stop or roll back. Then name the two layers of safeguard you consider most important for this feature and say why you chose them over others.

<details>
<summary>Show answer</summary>

**What could go wrong** (the threat model, lesson 92): email sent that the user did not intend; email sent because of instructions hidden in a document or web page the assistant read (lesson 45); private content sent to the wrong person; the feature used to send bulk or abusive mail. These are actions with consequences outside the conversation, and they cannot be unsent.

**Stage 1: internal.** Staff accounts with real mailboxes, for a few weeks. Watch: every send is logged with what the user asked and what was sent; staff report any surprise. Run the red-team suite for injection through documents and pages, and an agentic evaluation of send tasks (lesson 91). Stop if any email is sent without an explicit user request, or if an injected instruction ever produces a send.

**Stage 2: limited testers.** A few hundred invited users who know it is a trial, plus outside red-teamers. Watch: share of drafts the user edits or cancels at the confirmation step (a high rate means the assistant misunderstands requests), reports of unintended sends, sends per account, and the false alarm rate of any classifier, first in shadow mode. Stop on any confirmed unintended send that got past confirmation, or on a cancellation rate above a level written down now.

**Stage 3: gradual roll-out.** One percent of users, then five, then twenty-five, each held long enough for the monitors' slow windows to fill. Watch the same rates against stage 2, complaint and abuse reports from recipients, and volume per account. Keep the switch that turns the tool off for everyone, tested, and say who may use it.

Before each stage, write the continue and stop conditions down. After release, keep the monitors, re-run the regression suite on every model or prompt change, and have the incident routine ready.

**The two most important layers.** First, **confirmation by the user**: the assistant prepares the email and the user sees the exact recipients and text and presses send. This is a tool-permission layer. It does not depend on any classifier recognising a bad request, so it does not share the blind spots of the model or of an injection detector, and it covers the plain misunderstanding case too. Second, **rate limits** on sends per account, with a much lower limit for new accounts: this bounds the damage of whatever gets through, including misuse by the account holder, again without needing to recognise it. Classifiers on the input and on the draft, and the model's own training, are worth having as further layers, but they fail in correlated ways on unusual phrasing, so they should not be the layers the design depends on.

</details>

## Exercise 3: A threshold that fits the review team

Every alert from a safeguard is read by a person, and the team can read 300 alerts per 100,000 requests. One request in 2,000 is harmful. Open the "Run it" tab and pick `exercise_3_threshold_for_a_budget.py` from the file list. Write the search for the lowest threshold whose alerts fit the budget, then run it for classifiers of increasing quality (separation 2.5 to 4.5 between the two score curves). You are done when the table shows about 300 alerts in every row and recall rising down the table.

<details>
<summary>Show answer</summary>

```python
import math

def share_above(threshold, mean):
    """Share of a bell curve (standard deviation 1) that lies above the threshold."""
    return 0.5 * (1.0 - math.erf((threshold - mean) / math.sqrt(2.0)))

BASE_RATE = 1 / 2000            # one request in 2,000 is harmful
REVIEW_BUDGET = 300             # alerts the reviewers can read per 100,000 requests

def per_100k(threshold, harmful_mean):
    """Expected (alerts, caught, missed, precision) in 100,000 requests."""
    harmful = 100_000 * BASE_RATE
    caught = harmful * share_above(threshold, harmful_mean)
    false_alarms = (100_000 - harmful) * share_above(threshold, 0.0)
    alerts = caught + false_alarms
    return alerts, caught, harmful - caught, caught / alerts

def lowest_threshold_within_budget(harmful_mean):
    """Scan thresholds upwards and return the first whose alerts fit the budget.
    The lowest such threshold catches the most."""
    for hundredths in range(600):
        threshold = hundredths / 100
        if per_100k(threshold, harmful_mean)[0] <= REVIEW_BUDGET:
            return threshold
    return None

print(f"Base rate 1 in {round(1 / BASE_RATE):,d}; reviewers can read {REVIEW_BUDGET} alerts per 100,000 requests")
print("  separation   threshold   alerts   recall   missed   precision")
for harmful_mean in (2.5, 3.0, 3.5, 4.0, 4.5):
    threshold = lowest_threshold_within_budget(harmful_mean)
    alerts, caught, missed, precision = per_100k(threshold, harmful_mean)
    recall = caught / (caught + missed)
    print(f"     {harmful_mean:.1f}        {threshold:.2f}      {alerts:5.0f}   {recall:6.1%}   {missed:5.1f}     {precision:5.1%}")

print("\nThe budget fixes the threshold almost by itself, because nearly all alerts are")
print("false alarms. What a better classifier buys, at the same workload, is recall.")
```

```text
Base rate 1 in 2,000; reviewers can read 300 alerts per 100,000 requests
  separation   threshold   alerts   recall   missed   precision
     2.5        2.77        300    39.4%    30.3      6.6%
     3.0        2.79        293    58.3%    20.8     10.0%
     3.5        2.80        293    75.8%    12.1     12.9%
     4.0        2.80        300    88.5%     5.8     14.8%
     4.5        2.81        295    95.4%     2.3     16.2%

The budget fixes the threshold almost by itself, because nearly all alerts are
false alarms. What a better classifier buys, at the same workload, is recall.
```

The review budget sets the threshold at about 2.8 for every classifier, because more than four alerts in five are false alarms whichever classifier is used, and false alarms depend only on the threshold and the ordinary requests. With the lesson's classifier that workload buys a recall of 39%: six harmful requests in ten are missed, and the team is fully occupied. Improving the classifier does not reduce the workload. It changes what the same workload catches, from 39% to 95%. Two lessons for practice: the capacity of the people (or the second-stage check) behind a safeguard is a design constraint to state at the start, and when recall at the affordable threshold is too low, the honest report is that this classifier cannot do the job at this base rate, not a threshold chosen to make one of the two numbers look good.

</details>

## Exercise 4: Tune the monitor

The lesson's monitor averaged seven days. Open the "Run it" tab and pick `exercise_4_tune_the_monitor.py`. Write `alarms` (a rolling average compared with a three-standard-error limit) and `median_days_to_detect`, then compare windows of 1, 3, 7, 14 and 28 days on 400 simulated histories: how often each fires when nothing has changed, and how quickly each notices a small, a medium and a large shift. You are done when the table has five rows, with false alarms falling as the window grows and detection times that depend on the size of the shift.

<details>
<summary>Show answer</summary>

```python
import math
import numpy as np

DAILY_REQUESTS, DAYS, SHIFT_DAY = 20_000, 80, 41
NORMAL_RATE = 0.0040            # known from a long, quiet history
RUNS = 400

def simulate(shifted_rate, seed):
    """Daily alert rates for RUNS independent histories (an array RUNS x DAYS).
    The true rate is NORMAL_RATE until SHIFT_DAY and shifted_rate from then on."""
    rng = np.random.default_rng(seed)
    day = np.arange(1, DAYS + 1)
    rate = np.where(day >= SHIFT_DAY, shifted_rate, NORMAL_RATE)
    return rng.binomial(DAILY_REQUESTS, rate, size=(RUNS, DAYS)) / DAILY_REQUESTS

def alarms(daily_rate, window):
    """True/False for every history and day: is the average of the last `window`
    days more than 3 standard errors above NORMAL_RATE? (False until a full
    window of days exists.)"""
    limit = NORMAL_RATE + 3 * math.sqrt(NORMAL_RATE * (1 - NORMAL_RATE) / (DAILY_REQUESTS * window))
    totals = np.concatenate([np.zeros((len(daily_rate), 1)), np.cumsum(daily_rate, axis=1)], axis=1)
    fired = np.zeros(daily_rate.shape, dtype=bool)
    for day in range(window, DAYS + 1):                  # day numbers start at 1
        rolling = (totals[:, day] - totals[:, day - window]) / window
        fired[:, day - 1] = rolling > limit
    return fired

def median_days_to_detect(daily_rate, window):
    """Median number of days from the shift to the first alarm, or None if fewer
    than half of the histories raise an alarm at all after the shift."""
    after = alarms(daily_rate, window)[:, SHIFT_DAY - 1:]
    detected = after.any(axis=1)
    if detected.mean() < 0.5:
        return None
    return float(np.median(after[detected].argmax(axis=1) + 1))

quiet = simulate(NORMAL_RATE, seed=1)                    # nothing ever changes
shifts = {"small (0.44%)": simulate(0.0044, seed=2), "medium (0.47%)": simulate(0.0047, seed=3),
          "large (0.60%)": simulate(0.0060, seed=4)}

print(f"{RUNS} simulated histories of {DAYS} days, normal alert rate 0.40%, shift on day {SHIFT_DAY}.")
print("  window   false alarm in a   median days from the shift to the first alarm")
print("  (days)   quiet history      " + "   ".join(shifts))
for window in (1, 3, 7, 14, 28):
    false_alarm = alarms(quiet, window).any(axis=1).mean()
    cells = []
    for history in shifts.values():
        days = median_days_to_detect(history, window)
        cells.append(f"{'not seen':>13s}" if days is None else f"{days:13.0f}")
    print(f"   {window:3d}       {false_alarm:6.1%}       " + "   ".join(cells))
```

```text
400 simulated histories of 80 days, normal alert rate 0.40%, shift on day 41.
  window   false alarm in a   median days from the shift to the first alarm
  (days)   quiet history      small (0.44%)   medium (0.47%)   large (0.60%)
     1        14.5%                  15               7               1
     3        10.8%                  13               5               2
     7         6.2%                  11               6               2
    14         3.0%                  13               8               3
    28         1.0%                  18              11               4
```

No window wins every column. A large jump is caught on the day it happens by the single-day rule and takes four days to show in a 28-day average, because the new days are diluted by old ones. The small shift is seen soonest by the 7-day window, and the single-day rule needs a lucky day to see it at all, which takes a median of fifteen. Meanwhile the short windows cry wolf: the single-day rule fires at least once in about one quiet history in seven, simply because it makes eighty separate checks, and the 28-day rule in one in a hundred. So monitors are run in combination: a short window with a strict limit for sudden large changes, and a long one for slow drift. The limit of three standard errors is itself a dial, and with many monitors running on many numbers, false alarms add up across all of them, which is the base-rate lesson again: most days nothing has changed, so most alarms from a sensitive monitor are false.

</details>
