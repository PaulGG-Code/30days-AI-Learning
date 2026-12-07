"""
Lesson 66, Exercise 3: Fit a scaling line, hold runs back, and check the forecast

Eight training runs, each with 4 times the compute of the one before, and their
held-out losses. (The numbers are invented from a hidden rule with a little
noise, so that the right answer is known.)

Your job: fit a power law on the first five runs and predict the last three,
in two ways: a line through the loss itself, and a line through loss - floor,
where the floor is also found from the data.

The script runs as it is, but both fits are placeholders that predict the
average of the fitted losses for every run.
"""
import numpy as np

# --- Measurements: compute (FLOPs) and held-out loss of eight training runs ------------------
# Invented for this exercise from a hidden rule: loss = floor + a * compute ** (-b), plus a
# little noise, as if each run had been done once with one random seed.
rng = np.random.default_rng(0)
compute = 1e9 * 4.0 ** np.arange(8)                       # each run has 4 times the compute of the last
TRUE_FLOOR = 1.40
loss = TRUE_FLOOR + 900.0 * compute ** -0.30 * np.exp(rng.normal(0, 0.02, len(compute)))

N_FIT = 5                                                 # fit on the first 5 runs, predict the last 3


def fit_power_law(x, y):
    """Least-squares line through (log x, log y). Returns a function x -> prediction, and the slope."""
    # TODO 1: slope, intercept = np.polyfit(np.log(x), np.log(y), 1), then return a function
    #         that computes exp(intercept) * new_x ** slope, together with the slope.
    return (lambda new_x: np.full(np.shape(new_x), y.mean())), 0.0        # placeholder


def fit_with_floor(x, y):
    """Try many candidate floors; keep the one whose line fits the points best on log-log axes."""
    # TODO 2: for each candidate floor in np.arange(0.0, y.min(), 0.01):
    #           fit a power law to (x, y - floor)
    #           measure its error: the sum of squared differences between
    #           log(prediction) and log(y - floor)
    #         keep the floor with the smallest error. Return a function that gives
    #         prediction + floor, the slope, and the floor.
    predict, slope = fit_power_law(x, y)
    return predict, slope, 0.0                                            # placeholder


naive, slope_naive = fit_power_law(compute[:N_FIT], loss[:N_FIT])
floored, slope_floored, floor = fit_with_floor(compute[:N_FIT], loss[:N_FIT])

print(f"line through the loss itself: slope {slope_naive:.3f}")
print(f"line through loss - floor   : slope {slope_floored:.3f}, fitted floor {floor:.2f}"
      f" (the hidden rule used {TRUE_FLOOR:.2f} and slope -0.300)")
print("\n   compute   measured   naive fit   fit with floor")
for i in range(len(compute)):
    tag = "" if i < N_FIT else "   <- not used in the fit"
    print(f"   {compute[i]:.1e}   {loss[i]:>8.3f}   {naive(compute[i]):>9.3f}   {floored(compute[i]):>14.3f}{tag}")

far = compute[-1] * 1000
print(f"\n1000 times more compute than the largest run ({far:.1e} FLOPs):")
print(f"   naive fit predicts {naive(far):.3f}, the fit with a floor predicts {floored(far):.3f},"
      f" the hidden rule gives {TRUE_FLOOR + 900.0 * far ** -0.30:.3f}")
