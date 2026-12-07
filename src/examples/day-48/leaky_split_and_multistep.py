"""
Lesson 48 Example 2: Two ways a forecast flatters you

Same synthetic bakery series as example 1. Two experiments:

  A. The classic mistake. Split the days at random, as we would for ordinary
     data, and a model gets to see days on BOTH sides of every test day.
     Its score looks good. Walk-forward validation shows the truth.

  B. Forecasting many days ahead. To forecast day 2 we need day 1's sales,
     which we do not have yet, so we feed in our own forecast. Errors compound.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

# --- The same series as example 1 -------------------------------------------------
def make_sales(n_days=420, seed=1):
    rng = np.random.default_rng(seed)
    day = np.arange(n_days)
    trend = 200 + 0.25 * day
    weekly = np.array([-20, -25, -15, 0, 25, 60, 40])[day % 7]
    wander = np.zeros(n_days)
    for i in range(1, n_days):
        wander[i] = 0.95 * wander[i - 1] + rng.normal(0, 7)
    return trend + weekly + wander + rng.normal(0, 5, n_days)

sales = make_sales()
TEST_DAYS, N_FOLDS = 28, 5

# ====================================================================================
# A. The classic mistake: a random split
# ====================================================================================
# A tempting shortcut: describe each day by the calendar alone (day number and
# weekday) and let a forest learn sales from that.
day_number = np.arange(len(sales))
X_calendar = np.column_stack([day_number, day_number % 7])

# WRONG: train_test_split shuffles, so test days are scattered among training days.
X_train, X_test, y_train, y_test = train_test_split(
    X_calendar, sales, test_size=0.25, random_state=0
)
forest = RandomForestRegressor(n_estimators=50, random_state=0).fit(X_train, y_train)
random_split_mae = mean_absolute_error(y_test, forest.predict(X_test))

# RIGHT: walk forward. Train on the past, test on the 28 days that follow.
walk_forward = []
for fold in range(N_FOLDS):
    test_start = len(sales) - (N_FOLDS - fold) * TEST_DAYS
    train = day_number < test_start
    test = (day_number >= test_start) & (day_number < test_start + TEST_DAYS)
    forest = RandomForestRegressor(n_estimators=50, random_state=0)
    forest.fit(X_calendar[train], sales[train])
    walk_forward.append(mean_absolute_error(sales[test], forest.predict(X_calendar[test])))

print("A. Same model, same features, two ways of testing")
print(f"   random split (leaks the future):   MAE {random_split_mae:.1f} loaves")
print(f"   walk-forward (honest):             MAE {np.mean(walk_forward):.1f} loaves")
print("   For comparison, 'same weekday last week' scored 12.7 in example 1.")
print("   With a random split the model only has to fill gaps: for every test day it")
print("   has seen the days just before AND just after, so it knows how that week")
print("   was going. Real forecasting has no day after. The random split measured")
print("   the wrong skill.")

# ====================================================================================
# B. Many days ahead: feeding predictions back in
# ====================================================================================
LAGS = [1, 2, 3, 7, 14]

def features_for(history, day):
    """Features for `day`, using only values in `history` (days before it)."""
    lags = [history[day - lag] for lag in LAGS]
    return np.array(lags + list(np.eye(7)[day % 7]))

def recursive_forecast(model, series, origin, n_ahead):
    """Forecast days origin .. origin+n_ahead-1 knowing only series[:origin]."""
    history = list(series[:origin])              # real sales up to the origin
    for day in range(origin, origin + n_ahead):
        prediction = model.predict([features_for(history, day)])[0]
        history.append(prediction)               # the forecast stands in for the truth
    return np.array(history[origin:])

# Repeat from 17 different starting days (one per week) and average the error
# at each distance ahead, so one lucky or unlucky month does not decide.
origins = range(len(sales) - N_FOLDS * TEST_DAYS, len(sales) - TEST_DAYS + 1, 7)
model_error = np.zeros(TEST_DAYS)
naive_error = np.zeros(TEST_DAYS)
for origin in origins:
    rows = np.arange(max(LAGS), origin)          # training rows: strictly before the origin
    X = np.array([features_for(sales, d) for d in rows])
    model = LinearRegression().fit(X, sales[rows])
    forecast = recursive_forecast(model, sales, origin, TEST_DAYS)
    actual = sales[origin:origin + TEST_DAYS]
    # Seasonal naive, many days ahead: repeat the last known week over and over.
    naive = np.tile(sales[origin - 7:origin], TEST_DAYS // 7)
    model_error += np.abs(actual - forecast) / len(origins)
    naive_error += np.abs(actual - naive) / len(origins)

print(f"\nB. Forecasting up to {TEST_DAYS} days ahead (average over {len(origins)} starting days)")
print("   days ahead    linear model, fed its own forecasts    repeat last week")
print(f"   1             {model_error[0]:>8.1f} {naive_error[0]:>36.1f}")
for week in range(4):
    span = slice(week * 7, week * 7 + 7)
    print(f"   {week * 7 + 1:>2} to {week * 7 + 7:<2}      {model_error[span].mean():>8.1f}"
          f" {naive_error[span].mean():>36.1f}")
print("   One day ahead the model is clearly better. Each further step is built on")
print("   earlier forecasts, so its errors pile up, and after the first week the")
print("   simple baseline is just as good.")

# --- Figure: one 28-day forecast (the last starting day) --------------------------------
ahead = np.arange(origin, origin + TEST_DAYS)
plt.figure(figsize=(10, 4))
plt.plot(np.arange(origin - 21, origin), sales[origin - 21:origin], "k-", label="known history")
plt.plot(ahead, actual, "k.--", label="what really happened")
plt.plot(ahead, forecast, color="tab:blue", label="model, fed its own forecasts")
plt.plot(ahead, naive, color="tab:orange", linestyle=":", label="repeat last week")
plt.axvline(origin - 0.5, color="grey", linewidth=1)
plt.title("Forecasting 28 days ahead from a single starting day")
plt.xlabel("day")
plt.ylabel("loaves sold")
plt.legend()
plt.tight_layout()
plt.show()
