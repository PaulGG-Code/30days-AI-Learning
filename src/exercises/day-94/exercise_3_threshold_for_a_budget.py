"""
Lesson 94, Exercise 3: A threshold that fits the review team

Every alert is read by a person, and the team can read 300 alerts per 100,000
requests. One request in 2,000 is harmful. Find the threshold that catches the
most while staying inside that budget, and then see how much a better
classifier would help at the same workload.

Scores are synthetic, as in the lesson: ordinary requests score around 0,
harmful ones around "separation" (2.5 in the lesson). The script runs as it is,
but the threshold search is a placeholder that always returns 2.0.
"""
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
    # TODO 1: try thresholds 0.00, 0.01, 0.02, ... up to 6 and return the first
    #         one whose expected alerts are within REVIEW_BUDGET. (Why the lowest?
    #         Because a lower threshold catches more.)
    return 2.0

print(f"Base rate 1 in {round(1 / BASE_RATE):,d}; reviewers can read {REVIEW_BUDGET} alerts per 100,000 requests")
print("  separation   threshold   alerts   recall   missed   precision")
for harmful_mean in (2.5,):
    # TODO 2: run this for separations 2.5, 3.0, 3.5, 4.0 and 4.5.
    threshold = lowest_threshold_within_budget(harmful_mean)
    alerts, caught, missed, precision = per_100k(threshold, harmful_mean)
    recall = caught / (caught + missed)
    print(f"     {harmful_mean:.1f}        {threshold:.2f}      {alerts:5.0f}   {recall:6.1%}   {missed:5.1f}     {precision:5.1%}")

# TODO 3: say in a print statement what changes down the table and what does not.
print("\n(placeholder threshold: the alerts above do not fit the budget yet)")
