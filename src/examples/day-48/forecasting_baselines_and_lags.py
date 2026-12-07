"""
Lesson 48 Example 1: Forecasting a daily series, honestly

A bakery wants to know how many loaves it will sell tomorrow. We:

  1. generate 60 weeks of daily sales (synthetic: trend + weekly pattern + noise)
  2. turn the series into a table of lag features for a regression model
  3. set up three baselines that need no machine learning at all
  4. score everything with walk-forward validation, written out by hand
  5. check that scikit-learn's TimeSeriesSplit makes the same folds
  6. see why percentage errors mislead when the true value is near zero

The data is invented in this file, so we know exactly what is in it.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

# --- 1. A synthetic series -------------------------------------------------------
def make_sales(n_days=420, seed=1):
    rng = np.random.default_rng(seed)
    day = np.arange(n_days)
    trend = 200 + 0.25 * day                                   # the bakery is slowly growing
    weekly = np.array([-20, -25, -15, 0, 25, 60, 40])[day % 7]  # Mon..Sun: weekends are busy
    # A level that wanders slowly (weather, roadworks, a rival's offer): each day
    # keeps 95% of yesterday's wander and adds a little new randomness.
    wander = np.zeros(n_days)
    for i in range(1, n_days):
        wander[i] = 0.95 * wander[i - 1] + rng.normal(0, 7)
    noise = rng.normal(0, 5, n_days)                           # day-to-day luck
    return trend + weekly + wander + noise

sales = make_sales()
print(f"{len(sales)} days of sales. First two weeks (Mon..Sun):")
print("  ", sales[:7].round(0))
print("  ", sales[7:14].round(0))

# --- 2. Lag features: the series becomes an ordinary table ------------------------
# To predict day t the model may look at sales 1, 2, 3, 7 and 14 days EARLIER,
# plus which weekday day t is (known in advance from the calendar).
# Every feature in a row comes from before that row's target. That is the rule.
LAGS = [1, 2, 3, 7, 14]

def make_table(series):
    days = np.arange(max(LAGS), len(series))        # the first 14 days have no full history
    lag_columns = [series[days - lag] for lag in LAGS]
    weekday_columns = np.eye(7)[days % 7]           # seven 0/1 columns, one per weekday
    return np.column_stack(lag_columns + [weekday_columns]), series[days], days

X, y, days = make_table(sales)
print(f"\nFeature table: {X.shape[0]} rows x {X.shape[1]} columns "
      f"({len(LAGS)} lags + 7 weekday flags)")

# --- 3. Baselines: forecasts that need no model -----------------------------------
def baseline_forecasts(series, target_days):
    return {
        "last value (yesterday)":     series[target_days - 1],
        "seasonal naive (7 days ago)": series[target_days - 7],
        "moving average (past week)": np.array([series[d - 7:d].mean() for d in target_days]),
    }

# --- 4. Walk-forward validation, by hand ------------------------------------------
# Never shuffle. Train on everything up to a cut-off day, test on the 28 days
# after it, then move the cut-off forward and repeat. The training window grows
# each time ("expanding window"). Every forecast is for one day ahead.
TEST_DAYS, N_FOLDS = 28, 5
models = {
    "linear regression on lags": LinearRegression(),
    "random forest on lags":     RandomForestRegressor(n_estimators=50, random_state=0),
}
scores = {}                                      # method name -> list of MAE, one per fold
print("\nWalk-forward folds:")
for fold in range(N_FOLDS):
    test_start = len(sales) - (N_FOLDS - fold) * TEST_DAYS
    train = days < test_start
    test = (days >= test_start) & (days < test_start + TEST_DAYS)
    print(f"  fold {fold + 1}: train on days {days[train][0]}-{days[train][-1]}, "
          f"test on days {days[test][0]}-{days[test][-1]}")
    for name, forecast in baseline_forecasts(sales, days[test]).items():
        scores.setdefault(name, []).append(mean_absolute_error(y[test], forecast))
    for name, model in models.items():
        model.fit(X[train], y[train])
        scores.setdefault(name, []).append(mean_absolute_error(y[test], model.predict(X[test])))

print("\nMean absolute error in loaves (lower is better):")
print(f"  {'method':<30}" + "".join(f"fold {f + 1:<3}" for f in range(N_FOLDS)) + "  mean")
for name, fold_scores in scores.items():
    print(f"  {name:<30}" + "".join(f"{s:<8.1f}" for s in fold_scores)
          + f"  {np.mean(fold_scores):.1f}")
print("  Yesterday and the weekly average ignore the weekday, so they do badly.")
print("  'Same weekday last week' is the baseline to beat. The linear model beats it")
print("  clearly; the forest, the more powerful model, only matches it.")

# --- 5. The same folds from scikit-learn -------------------------------------------
# TimeSeriesSplit never puts a training row after a test row. Rows must be in time order.
splitter = TimeSeriesSplit(n_splits=N_FOLDS, test_size=TEST_DAYS)
sk_scores = []
for train_rows, test_rows in splitter.split(X):
    model = LinearRegression().fit(X[train_rows], y[train_rows])
    sk_scores.append(mean_absolute_error(y[test_rows], model.predict(X[test_rows])))
print(f"\nTimeSeriesSplit, linear regression: mean MAE {np.mean(sk_scores):.1f} "
      f"(by hand: {np.mean(scores['linear regression on lags']):.1f})")

# --- 6. Why percentage errors mislead near zero -------------------------------------
# MAPE = average of |error| / |true value|. Fine for sales of a few hundred loaves.
# Now ask the SAME forecasts a different question: "how much will sales change
# compared with the same weekday last week?" The errors in loaves are identical,
# but the true change is often close to zero, and dividing by it explodes.
forecast = model.predict(X[test_rows])               # last fold, linear model
actual = y[test_rows]
error = np.abs(actual - forecast)
change = actual - sales[days[test_rows] - 7]         # true change vs a week earlier
print(f"\nLast fold. MAE: {error.mean():.1f} loaves in both cases")
print(f"  MAPE when predicting sales (around {actual.mean():.0f}):      "
      f"{np.mean(error / np.abs(actual)):.1%}")
print(f"  MAPE when predicting the weekly change (near 0): "
      f"{np.mean(error / np.abs(change)):.0%}")

# --- Figure: the last fold ------------------------------------------------------------
test_day_numbers = days[test_rows]
plt.figure(figsize=(10, 4))
plt.plot(test_day_numbers, actual, "k.-", label="actual sales")
plt.plot(test_day_numbers, forecast, color="tab:blue", label="linear model on lags")
plt.plot(test_day_numbers, sales[test_day_numbers - 7], color="tab:orange", linestyle="--",
         label="seasonal naive")
plt.title("One-day-ahead forecasts for the final 28 days")
plt.xlabel("day")
plt.ylabel("loaves sold")
plt.legend()
plt.tight_layout()
plt.show()
