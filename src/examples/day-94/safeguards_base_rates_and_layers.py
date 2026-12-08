"""
Lesson 94 Example: Safeguards by the numbers

A safeguard classifier gives every request a suspicion score and raises an
alert when the score is above a threshold. Everything here is SYNTHETIC: the
scores are drawn from two bell curves, not from a real classifier or real
traffic. The arithmetic is what carries over.

  1. Base rates: the same classifier at the same threshold, when the thing it
     looks for is common and when it is rare.
  2. Choosing the threshold when harm is rare: recall, false alarms, alerts to
     review, and the cost of each kind of error.
  3. Two layers: what a second safeguard adds when its mistakes are independent
     of the first one's, and when they are not.
  4. Monitoring after release: noticing that the daily alert rate has shifted.
"""
import math
import numpy as np
import matplotlib.pyplot as plt

# --- The classifier, described by two bell curves ------------------------------------
# Ordinary requests score around 0, harmful ones around 2.5 (spread 1 for both).
HARMFUL_MEAN = 2.5

def share_above(threshold, mean):
    """Share of a bell curve (standard deviation 1) that lies above the threshold."""
    return 0.5 * (1.0 - math.erf((threshold - mean) / math.sqrt(2.0)))

def rates(threshold):
    recall = share_above(threshold, HARMFUL_MEAN)       # harmful requests caught
    false_alarm_rate = share_above(threshold, 0.0)      # ordinary requests flagged
    return recall, false_alarm_rate

def per_100k(threshold, base_rate):
    """Expected counts in 100,000 requests when a share base_rate is harmful."""
    recall, false_alarm_rate = rates(threshold)
    harmful = 100_000 * base_rate
    caught = harmful * recall
    false_alarms = (100_000 - harmful) * false_alarm_rate
    precision = caught / (caught + false_alarms)        # share of alerts that are real
    return harmful, caught, false_alarms, precision

# --- 1. Base rates -------------------------------------------------------------------
THRESHOLD = 2.0
recall, false_alarm_rate = rates(THRESHOLD)
print(f"PART 1. One classifier, threshold {THRESHOLD}: catches {recall:.0%} of harmful requests,")
print(f"        flags {false_alarm_rate:.1%} of ordinary ones. Per 100,000 requests:")
print("  harmful share    harmful   caught   missed   false alarms   precision")
base_rates = [0.1, 0.01, 0.001, 0.0001]
precisions = []
for base_rate in base_rates:
    harmful, caught, false_alarms, precision = per_100k(THRESHOLD, base_rate)
    precisions.append(precision)
    print(f"  1 in {round(1 / base_rate):6,d}     {harmful:7.0f}  {caught:7.0f}  {harmful - caught:7.0f}"
          f"      {false_alarms:7.0f}       {precision:6.1%}")

# --- 2. Choosing a threshold when harm is rare ---------------------------------------
BASE_RATE = 0.001
COST_MISS, COST_FALSE_ALARM = 300.0, 1.0      # one missed harm "costs" 300 false alarms
print(f"\nPART 2. Harmful share 1 in {round(1 / BASE_RATE):,d}. Per 100,000 requests:")
print("  threshold   recall   missed   alerts   precision   cost (miss=300, false alarm=1)")
THRESHOLDS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)

def total_cost(threshold, cost_miss):
    harmful, caught, false_alarms, _ = per_100k(threshold, BASE_RATE)
    return cost_miss * (harmful - caught) + COST_FALSE_ALARM * false_alarms

for threshold in THRESHOLDS:
    harmful, caught, false_alarms, precision = per_100k(threshold, BASE_RATE)
    print(f"     {threshold:.1f}     {caught / harmful:6.1%}  {harmful - caught:6.1f}  "
          f"{caught + false_alarms:7.0f}     {precision:6.1%}     {total_cost(threshold, COST_MISS):8.0f}")
for cost_miss in (30.0, 300.0, 3000.0):
    cheapest = min(THRESHOLDS, key=lambda t: total_cost(t, cost_miss))
    print(f"  if one miss costs as much as {cost_miss:4.0f} false alarms: lowest cost at threshold {cheapest}")

# --- 3. Two layers: independent and correlated mistakes ------------------------------
# Each layer alone misses 10% of harmful requests. A harmful request gets through
# only if BOTH miss it. How often that happens depends on whether the layers tend
# to be fooled by the same requests.
print("\nPART 3. Two layers, each missing 10% of harmful requests on its own")
rng = np.random.default_rng(94)
N_HARMFUL = 400_000
MISS_CUT = -1.2816                 # a standard bell curve is below this 10% of the time
shared = rng.normal(size=N_HARMFUL)                 # what makes a request hard for BOTH
own_a, own_b = rng.normal(size=N_HARMFUL), rng.normal(size=N_HARMFUL)
print("  overlap in what fools them   layer A misses   layer B misses   both miss   1 in ...")
both_missed = []
for overlap in (0.0, 0.5, 0.9, 1.0):
    # overlap = the share of each layer's variation that comes from the shared part.
    score_a = math.sqrt(overlap) * shared + math.sqrt(1 - overlap) * own_a
    score_b = math.sqrt(overlap) * shared + math.sqrt(1 - overlap) * own_b
    miss_a, miss_b = score_a < MISS_CUT, score_b < MISS_CUT
    both = float((miss_a & miss_b).mean())
    both_missed.append(both)
    print(f"            {overlap:.1f}                  {miss_a.mean():5.1%}            {miss_b.mean():5.1%}"
          f"         {both:5.1%}     {1 / both:5.0f}")
print("  independent layers multiply (10% x 10% = 1%). Fully overlapping layers add nothing.")

# --- 4. Monitoring: has the daily alert rate shifted? --------------------------------
print("\nPART 4. Sixty days of alerts, 20,000 requests a day")
DAILY_REQUESTS, DAYS, SHIFT_DAY = 20_000, 60, 41
rng = np.random.default_rng(4)
true_rate = np.where(np.arange(1, DAYS + 1) < SHIFT_DAY, 0.0040, 0.0047)
alerts = rng.binomial(DAILY_REQUESTS, true_rate).astype(float)
daily_rate = alerts / DAILY_REQUESTS

baseline = daily_rate[:14].mean()                   # the first two weeks set "normal"
def limit(n_days):
    """Three standard errors above the baseline, for an average over n_days."""
    return baseline + 3 * math.sqrt(baseline * (1 - baseline) / (DAILY_REQUESTS * n_days))

weekly = np.array([daily_rate[max(0, d - 6):d + 1].mean() for d in range(DAYS)])
day_alarms = [d + 1 for d in range(14, DAYS) if daily_rate[d] > limit(1)]
week_alarms = [d + 1 for d in range(14, DAYS) if weekly[d] > limit(7)]
print(f"  baseline alert rate {baseline:.2%}; from day {SHIFT_DAY} the true rate rises from 0.40% to 0.47%")
print(f"  single-day rule (limit {limit(1):.2%}): alarms on days {day_alarms or 'none'}")
print(f"  7-day average rule (limit {limit(7):.2%}): first alarm on day {week_alarms[0]}, "
      f"{sum(d < SHIFT_DAY for d in week_alarms)} alarms before the shift")
print(f"  average rate, days 15-40: {daily_rate[14:40].mean():.2%}; days 41-60: {daily_rate[40:].mean():.2%}")

# --- Figures -------------------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
left.plot(range(len(base_rates)), precisions, "o-")
left.set_xticks(range(len(base_rates)))
left.set_xticklabels([f"1 in {round(1 / b):,d}" for b in base_rates])
left.set_xlabel("share of requests that are harmful")
left.set_ylabel("share of alerts that are real (precision)")
left.set_title("Same classifier, rarer harm")
days = np.arange(1, DAYS + 1)
right.plot(days, daily_rate, ".", color="gray", label="daily alert rate")
right.plot(days, weekly, "-", label="7-day average")
right.axhline(limit(1), linestyle=":", color="gray", label="single-day limit")
right.axhline(limit(7), linestyle="--", label="7-day limit")
right.axvline(SHIFT_DAY, color="red", linewidth=1)
right.set_xlabel("day")
right.set_title("A small shift in the alert rate")
right.legend()
plt.tight_layout()
plt.show()
