"""
Lesson 78, Exercise 4: How often to save and check

Exercise 3 checked after every step. Real checks cost something (running a
test suite, re-reading a file, asking another model), so checking every step
is wasteful and checking only at the end is ruinous. Somewhere between lies
the cheapest spacing.

The script runs as it is, but `average_cost` ignores `spacing`: it checks
only at the very end and, on failure, starts the whole task again. Every row
therefore prints the same (very large) simulated cost.
"""
import numpy as np

N_STEPS = 200        # length of the task
P_STEP = 0.98        # each step is right with this probability; a wrong step is silent
CHECK_COST = 4       # a check costs as much as 4 steps, and it catches every mistake
TASKS = 1000


def average_cost(spacing, rng):
    """Work in segments of `spacing` steps. After each segment run a check.
    If any step in the segment was wrong, go back to the last checkpoint (the
    start of the segment) and do the segment again. Returns the average total
    cost per task, in step-equivalents: steps done plus CHECK_COST per check."""
    # TODO 1: this version has ONE segment, the whole task. Loop over
    # N_STEPS // spacing segments of `spacing` steps each, so that a failed
    # check sends a task back only to the start of its current segment.
    cost = np.zeros(TASKS)
    unsettled = np.arange(TASKS)                        # tasks that have not passed yet
    while len(unsettled) > 0:
        cost[unsettled] += N_STEPS + CHECK_COST
        all_right = (rng.random((len(unsettled), N_STEPS)) < P_STEP).all(axis=1)
        unsettled = unsettled[~all_right]               # failed the check: start again
    return cost.mean()


def formula(spacing):
    # TODO 2: the expected cost, without simulating. A segment passes its check
    # with probability P_STEP ** spacing. How many attempts is that on average,
    # and what does each attempt cost?
    return float("nan")


rng = np.random.default_rng(7)
print(f"A {N_STEPS}-step task, steps right {P_STEP:.0%} of the time, a check costs {CHECK_COST} steps")
print("  check every   checks   average cost (simulated)   formula   times the bare 200 steps")
best = None
for spacing in [1, 2, 5, 10, 20, 40, 100, 200]:
    cost = average_cost(spacing, rng)
    if best is None or cost < best[1]:
        best = (spacing, cost)
    print(f"  {spacing:5d} steps  {N_STEPS // spacing:6d}   {cost:22,.0f}   {formula(spacing):9,.0f}   {cost / N_STEPS:12.1f}x")
print(f"\n  Cheapest: a check every {best[0]} steps, {best[1]:,.0f} step-equivalents.")
print(f"  A check only at the end costs {formula(200) / best[1]:.0f} times as much.")
