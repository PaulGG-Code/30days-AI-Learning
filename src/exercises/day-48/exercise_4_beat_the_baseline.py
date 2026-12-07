"""
Lesson 48, Exercise 4: Beat the baseline with lag features

This extends exercise 3. Same monthly bike-rental series. The seasonal naive
baseline scores a mean absolute error of 14.6. It has a blind spot: the series
is rising, so "the same month last year" is always a little too low.

Your job: build lag features and train a linear regression inside a
walk-forward loop, so that it never sees a month from the future.

The script runs as it is, but the model's score is a placeholder of 0.0.
"""
import numpy as np
from sklearn.linear_model import LinearRegression

def make_rentals(n_months=144, seed=2):
    rng = np.random.default_rng(seed)
    month = np.arange(n_months)
    trend = 300 + 1.0 * month
    yearly = np.array([-60, -50, -20, 10, 40, 70, 90, 80, 40, 0, -40, -70])[month % 12]  # Jan..Dec
    wander = np.zeros(n_months)
    for i in range(1, n_months):
        wander[i] = 0.8 * wander[i - 1] + rng.normal(0, 6)
    return trend + yearly + wander + rng.normal(0, 3, n_months)

rentals = make_rentals()
TEST_MONTHS, N_FOLDS = 12, 4

# --- Lag features --------------------------------------------------------------------
# One row per month. The idea behind these three lags:
#   same month last year  +  (last month - the month before that, a year ago)
#   = last year's value, corrected by how much the level has moved since.
LAGS = [1, 12, 13]
months = np.arange(max(LAGS), len(rentals))     # months that have a full history
y = rentals[months]

# TODO 1: build X with one column per lag: the value of the series `lag` months
#         before each month in `months`. np.column_stack is your friend.
X = np.zeros((len(months), len(LAGS)))          # placeholder: all zeros

# --- Walk-forward validation -----------------------------------------------------------
naive_errors, model_errors = [], []
for fold in range(N_FOLDS):
    test_start = len(rentals) - (N_FOLDS - fold) * TEST_MONTHS
    test = (months >= test_start) & (months < test_start + TEST_MONTHS)
    naive_errors.append(np.abs(y[test] - rentals[months[test] - 12]).mean())

    # TODO 2: make a boolean mask `train` for the rows that come BEFORE test_start.
    # TODO 3: fit a LinearRegression on the training rows, predict the test rows,
    #         and append the mean absolute error to model_errors.
    model_errors.append(0.0)   # placeholder

print("Walk-forward mean absolute error (rentals per month):")
print(f"  seasonal naive:           {np.mean(naive_errors):.1f}")
print(f"  linear model on lags:     {np.mean(model_errors):.1f}")

# TODO 4: print the fitted coefficients of the last fold's model next to LAGS.
#         What do you expect them to be, roughly, if the idea above is right?
