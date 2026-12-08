"""
Lesson 78, Exercise 3: How good does the check have to be?

A long task, a check after every step, and a retry whenever the check catches
a mistake. The simulation below is complete. The formulas are not: they
ignore the check, so they only agree with the simulation in the first row.
"""
import numpy as np


def simulate(p, n, detect, rng, tasks=4000):
    """Each step is right with probability p. A check after each step catches a
    wrong step with probability `detect`; a caught step is redone; an uncaught
    wrong step ruins the task. Returns (success rate, average steps taken)."""
    alive = np.ones(tasks, dtype=bool)
    steps_taken = np.zeros(tasks)
    for _ in range(n):
        unsettled = np.ones(tasks, dtype=bool)
        while unsettled.any():
            steps_taken += unsettled
            wrong = unsettled & (rng.random(tasks) >= p)
            caught = wrong & (rng.random(tasks) < detect)
            alive &= ~(wrong & ~caught)
            unsettled = caught
    return alive.mean(), steps_taken.mean()


def chance_of_finishing(p, n, detect):
    # TODO 1: the chance that all n steps end well, when a wrong step is caught
    # with probability `detect` and then redone. Hint: call x the chance that
    # one step ends well. Then x = p + (1 - p) * detect * x. Solve for x.
    return p ** n                    # placeholder: ignores the check


def expected_steps(p, n, detect):
    # TODO 2: the average number of steps taken, counting the redone ones.
    return float(n)                  # placeholder: ignores the retries


def detect_needed(p, n, goal):
    # TODO 3: the smallest detection rate (try 0.000, 0.001, ... 1.000) for
    # which chance_of_finishing(p, n, detect) >= goal. Return None if there is none.
    return None


N = 200
rng = np.random.default_rng(1)
print(f"A task of {N} steps, each right with probability 0.98")
print("  check catches   formula   simulated   steps taken (formula, simulated)")
for detect in [0.0, 0.5, 0.9, 0.99, 1.0]:
    rate, steps = simulate(0.98, N, detect, rng)
    print(f"  {detect:11.0%}   {chance_of_finishing(0.98, N, detect):8.1%}   {rate:8.1%}"
          f"   {expected_steps(0.98, N, detect):10.1f} {steps:8.1f}")

print("\nDetection rate needed to finish 90% of tasks:")
for p in [0.95, 0.98, 0.995]:
    for n in [50, 200, 1000]:
        need = detect_needed(p, n, 0.90)
        print(f"  p = {p:5.3f}, {n:4d} steps: " + (f"{need:.1%}" if need is not None else "impossible"))
