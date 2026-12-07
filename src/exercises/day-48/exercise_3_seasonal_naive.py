"""
Lesson 48, Exercise 3: A baseline for a monthly series

A town's bike-rental scheme has 12 years of monthly rental counts (synthetic,
generated below): a rising trend, a strong yearly pattern (busy summers, quiet
winters) and some noise. Before anyone trains a model, you set the bar.

Your job: write the seasonal naive forecast for a series whose pattern repeats
every 12 months, and score it with walk-forward validation next to the
"last value" baseline.

The script runs as it is, but both scores are placeholders of 0.0.
"""
import numpy as np

# --- Synthetic data: 144 months of rentals ---------------------------------------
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
print("First year: ", rentals[:12].round(0))
print("Second year:", rentals[12:24].round(0))

# --- Two baselines: each forecasts one month from the months before it -----------
def last_value(series, month):
    """Forecast for `month`: whatever happened the month before."""
    return series[month - 1]

def seasonal_naive(series, month):
    """Forecast for `month`: the same calendar month one year earlier."""
    # TODO 1: return the right earlier value of the series.
    return 0.0   # placeholder

# --- Walk-forward validation --------------------------------------------------------
TEST_MONTHS, N_FOLDS = 12, 4      # the last four years, one year per fold

def walk_forward_mae(forecast_function):
    """Mean absolute error of a forecast function, averaged over the folds."""
    fold_errors = []
    for fold in range(N_FOLDS):
        test_start = len(rentals) - (N_FOLDS - fold) * TEST_MONTHS
        # TODO 2: for every month from test_start to test_start + TEST_MONTHS - 1,
        #         compute abs(rentals[month] - forecast_function(rentals, month)),
        #         then append the mean of those 12 errors to fold_errors.
        fold_errors.append(0.0)   # placeholder
    return float(np.mean(fold_errors))

print("\nWalk-forward mean absolute error (rentals per month):")
print(f"  last value:      {walk_forward_mae(last_value):.1f}")
print(f"  seasonal naive:  {walk_forward_mae(seasonal_naive):.1f}")
