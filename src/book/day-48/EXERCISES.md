These exercises practise the forecaster's habits: comparing against a baseline, choosing a metric that survives zeros, keeping the future out of the features, and testing by walking forward.

## Exercise 1: The museum at night

A small museum wants hourly visitor forecasts so it can plan staff. A consultant delivers a model and a report: "MAE 4.0 visitors per hour in walk-forward testing. MAPE could not be computed." You also learn two facts. The museum is closed from 18:00 to 09:00, when the count is always zero. And a forecast of "the same hour, one week ago" has an MAE of 3.8. Why could MAPE not be computed? Is the model worth using? What would you ask for next?

<details>
<summary>Show answer</summary>

MAPE divides each error by the true value. For fifteen hours of every day the true value is zero, so the division is impossible (and for hours with one or two visitors it would produce enormous percentages). MAPE is the wrong metric for a series that touches zero; MAE is the right one here.

The model is not worth using as it stands. The seasonal naive baseline, which costs nothing and needs no maintenance, scores 3.8 against the model's 4.0. A model has to beat the best baseline to justify itself.

Two things to ask for. First, scores for opening hours only: the closed hours are trivially predictable (always zero) and they dilute both numbers, so the comparison that matters is hidden. Second, the error at the horizon the museum needs. If staff rotas are fixed two weeks ahead, a one-hour-ahead error tells you little.

</details>

## Exercise 2: Find the future in the features

A colleague is forecasting a supermarket's daily sales seven days ahead and describes the pipeline: (a) every value is standardised using the mean and standard deviation of the full three years of data; (b) one feature is a "smoothed sales" column, the average of the three days before, the day itself and the three days after; (c) another feature is the temperature recorded on that day; (d) the rows are divided with `train_test_split(test_size=0.2)`. The reported error is excellent. List every place where the future leaks into the model, and say how to fix each.

<details>
<summary>Show answer</summary>

All four steps leak.

*   **(a) Scaling with the whole series.** The mean and standard deviation include the test period, so the training data has been shaped by numbers from the future. Fix: compute them inside each walk-forward fold, from the training part only. This leak is usually small, but it is free to remove.
*   **(b) The centred average.** It contains the day being predicted and three days after it. The model is being handed most of the answer. Fix: average only days that are at least seven days before the target, because the forecast is made seven days ahead.
*   **(c) The recorded temperature.** Seven days ahead, nobody knows the temperature; there is only a weather forecast, which is less accurate. Training on recorded temperatures makes the model look better than it can be in use. Fix: train on the weather forecasts that were available at the time, or leave the feature out.
*   **(d) The random split.** Test days are scattered among training days, so the model fills gaps instead of forecasting. Fix: walk-forward validation, with the test block after the training block.

A useful general test for any feature: "On the day I have to produce this forecast, will I have this number?" Note that even the lag features must respect the horizon: for a seven-day-ahead forecast, yesterday's sales are not available either.

</details>

## Exercise 3: A baseline for a monthly series

Open the "Run it" tab and pick `exercise_3_seasonal_naive.py` from the file list. It generates 12 years of monthly bike-rental counts with a rising trend and a strong yearly pattern, and prints two placeholder scores of 0.0. Complete `seasonal_naive` (the pattern repeats every 12 months, not every 7 days) and the loop inside `walk_forward_mae`. You are done when "last value" scores about 26 and "seasonal naive" scores clearly less. Before you run it, predict which will win and why.

<details>
<summary>Show answer</summary>

```python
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
    return series[month - 12]

# --- Walk-forward validation --------------------------------------------------------
TEST_MONTHS, N_FOLDS = 12, 4      # the last four years, one year per fold

def walk_forward_mae(forecast_function):
    """Mean absolute error of a forecast function, averaged over the folds."""
    fold_errors = []
    for fold in range(N_FOLDS):
        test_start = len(rentals) - (N_FOLDS - fold) * TEST_MONTHS
        errors = [abs(rentals[month] - forecast_function(rentals, month))
                  for month in range(test_start, test_start + TEST_MONTHS)]
        fold_errors.append(np.mean(errors))
    return float(np.mean(fold_errors))

print("\nWalk-forward mean absolute error (rentals per month):")
print(f"  last value:      {walk_forward_mae(last_value):.1f}")
print(f"  seasonal naive:  {walk_forward_mae(seasonal_naive):.1f}")
```

Output:

```text
First year:  [241. 247. 282. 306. 331. 370. 403. 384. 355. 313. 270. 248.]
Second year: [255. 265. 292. 327. 355. 385. 404. 398. 348. 324. 283. 255.]

Walk-forward mean absolute error (rentals per month):
  last value:      25.9
  seasonal naive:  14.6
```

Seasonal naive wins by a wide margin (14.6 against 25.9). Rentals swing by more than a hundred between winter and summer, so "the same as last month" is wrong by the size of the seasonal step almost every month, while "the same as this month last year" gets the season right. Its remaining error has a systematic part: the series rises by about 12 a year, so last year's value is usually too low. Exercise 4 goes after that.

Notice that neither baseline is trained, so walk-forward here only decides which months are scored. It still matters: the model in exercise 4 must be scored on exactly the same months.

</details>

## Exercise 4: Beat the baseline with lag features

Open the "Run it" tab and pick `exercise_4_beat_the_baseline.py`. This extends exercise 3: the same series, the same four test years, and the seasonal naive score of 14.6 to beat. Build the lag-feature table for lags 1, 12 and 13, then fit a `LinearRegression` inside the walk-forward loop using only rows before each test block. You are done when the model's mean absolute error is below 9, and you have printed the coefficients and can say why the lag-13 coefficient is negative.

<details>
<summary>Show answer</summary>

```python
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

X = np.column_stack([rentals[months - lag] for lag in LAGS])

# --- Walk-forward validation -----------------------------------------------------------
naive_errors, model_errors = [], []
for fold in range(N_FOLDS):
    test_start = len(rentals) - (N_FOLDS - fold) * TEST_MONTHS
    test = (months >= test_start) & (months < test_start + TEST_MONTHS)
    naive_errors.append(np.abs(y[test] - rentals[months[test] - 12]).mean())

    train = months < test_start                  # only the past
    model = LinearRegression().fit(X[train], y[train])
    model_errors.append(np.abs(y[test] - model.predict(X[test])).mean())

print("Walk-forward mean absolute error (rentals per month):")
print(f"  seasonal naive:           {np.mean(naive_errors):.1f}")
print(f"  linear model on lags:     {np.mean(model_errors):.1f}")

print("\nCoefficients of the last fold's model:")
for lag, coefficient in zip(LAGS, model.coef_):
    print(f"  rentals {lag:>2} months earlier: {coefficient:+.2f}")
```

Output:

```text
Walk-forward mean absolute error (rentals per month):
  seasonal naive:           14.6
  linear model on lags:     7.6

Coefficients of the last fold's model:
  rentals  1 months earlier: +0.62
  rentals 12 months earlier: +0.94
  rentals 13 months earlier: -0.57
```

The model roughly halves the baseline's error (7.6 against 14.6) with three features. The coefficients show what it learned: start from the same month last year (about +0.9 on lag 12), then add a share of how much the level has moved since then, which is last month minus the month before it a year ago (+0.6 on lag 1 and about -0.6 on lag 13). That difference is why lag 13 is negative: it is the "a year ago" half of a comparison. The share is 0.6 and not 1 because part of last month's surprise is noise that will not last.

The line that keeps this honest is `train = months < test_start`. Replace it with all rows and the score would still look fine, which is the trouble with leaks: nothing in the output warns you.

</details>
