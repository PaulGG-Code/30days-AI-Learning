"""
Lesson 94, Exercise 4: Tune the monitor

The lesson's monitor averaged the alert rate over 7 days. Was 7 a good choice?
Here you measure monitors with windows of 1, 3, 7, 14 and 28 days on 400
simulated histories: how often each raises a false alarm when nothing has
changed, and how many days each needs to notice a small, a medium and a large
shift.

The script runs as it is, but the monitor is a placeholder that never fires.
"""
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
    fired = np.zeros(daily_rate.shape, dtype=bool)
    # TODO 1: limit = NORMAL_RATE + 3 * sqrt(NORMAL_RATE * (1 - NORMAL_RATE)
    #                                      / (DAILY_REQUESTS * window)).
    #         For each day from `window` to DAYS, average the last `window` days
    #         of every history and set fired[:, day - 1] where it exceeds the limit.
    return fired

def median_days_to_detect(daily_rate, window):
    """Median number of days from the shift to the first alarm, or None if fewer
    than half of the histories raise an alarm at all after the shift."""
    # TODO 2: look only at the days from SHIFT_DAY on. For the histories with an
    #         alarm there, find the first one (argmax of a True/False row gives
    #         the position of the first True) and return the median, counting
    #         the shift day itself as day 1.
    return None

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

# TODO 3: which window would you run, and would you run only one?
