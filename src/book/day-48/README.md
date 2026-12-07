
# Lesson 48: Predicting the future: time series forecasting

## The one rule of the forecaster

Our explorer keeps a logbook: one line per day, the weather at dawn, written in order. Asked what tomorrow will bring, the explorer may read every line already written, and not one line that has not been written yet. That sounds too obvious to say. It is also the rule that forecasting projects break most often, usually without noticing.

A **time series** is a list of measurements taken in order at regular steps: sales per day, temperature per hour, visitors per month. **Forecasting** means predicting the values that come next. Day 9 mentioned time series as a use for recurrent networks. This lesson stays with simpler tools, because on the short series most people actually have, simple tools are hard to beat, and because the difficult part of forecasting is testing honestly.

## What makes time different

Everything since Day 3 has assumed that the rows of a dataset are interchangeable. Shuffle 150 iris flowers and nothing is lost, which is why `train_test_split` shuffles before it splits. A time series breaks that assumption in three ways.

*   **Order carries the information.** The best clue about tomorrow is today. Shuffle the days and the clue is gone.
*   **Neighbours resemble each other.** A busy Tuesday tends to be followed by a busy Wednesday. So a test day is never truly "unseen" if the days on either side of it were in the training set.
*   **The future may not resemble the past.** A flower measured next year is still a flower. Sales next year may sit at a level the model has never seen.

The consequence: **no shuffling, ever**. Training data must come before test data, in the model's features as well as in its rows.

## The worked example: a bakery's daily sales

We generate the data in the file, so we know what is in it: 420 days of loaves sold, built from four parts.

```python
    trend = 200 + 0.25 * day                                   # the bakery is slowly growing
    weekly = np.array([-20, -25, -15, 0, 25, 60, 40])[day % 7]  # Mon..Sun: weekends are busy
```

On top of the **trend** (a slow long-term rise) and the **seasonality** (a pattern that repeats with a fixed period, here seven days) the generator adds a level that wanders slowly from day to day, standing in for weather and local events, and plain day-to-day noise. Real series are made of the same ingredients; you just do not get to read the recipe.

```text
420 days of sales. First two weeks (Mon..Sun):
   [181. 177. 194. 210. 229. 269. 249.]
   [192. 183. 200. 217. 247. 276. 261.]
```

## Baselines first

A **baseline** is a forecast so simple that it needs no model. Any model you build must beat it to earn its keep. Three are standard:

```python
def baseline_forecasts(series, target_days):
    return {
        "last value (yesterday)":     series[target_days - 1],
        "seasonal naive (7 days ago)": series[target_days - 7],
        "moving average (past week)": np.array([series[d - 7:d].mean() for d in target_days]),
    }
```

**Last value** says tomorrow will be like today. **Seasonal naive** says tomorrow will be like the same weekday last week. The **moving average** says tomorrow will be like the average of the past week. Which is best depends on the series, so try all three.

## Lag features: turning a series into a table

Regression models want a table: one row per example, columns of features, one target. A series becomes a table through **lag features**: the value 1 day earlier, 2 days earlier, 7 days earlier, and so on.

```python
LAGS = [1, 2, 3, 7, 14]

def make_table(series):
    days = np.arange(max(LAGS), len(series))        # the first 14 days have no full history
    lag_columns = [series[days - lag] for lag in LAGS]
    weekday_columns = np.eye(7)[days % 7]           # seven 0/1 columns, one per weekday
    return np.column_stack(lag_columns + [weekday_columns]), series[days], days
```

Each row describes one day by what was known before it: recent sales, the same weekday in the previous two weeks, and which weekday it is (the calendar is known in advance, so that is allowed). After this step, any regression model from Day 3 can be used. The rule to hold on to: **every feature in a row must have been available before that row's target happened.**

## Walk-forward validation

Day 5's cross-validation shuffles the data into folds, which we have just forbidden. The replacement is **walk-forward validation**: train on everything up to a cut-off, test on the block that follows, move the cut-off forward, repeat. Because the training set grows each time, this version is called an **expanding window**.

```python
for fold in range(N_FOLDS):
    test_start = len(sales) - (N_FOLDS - fold) * TEST_DAYS
    train = days < test_start
    test = (days >= test_start) & (days < test_start + TEST_DAYS)
```

```text
  fold 1: train on days 14-279, test on days 280-307
  fold 2: train on days 14-307, test on days 308-335
  ...
  fold 5: train on days 14-391, test on days 392-419

Mean absolute error in loaves (lower is better):
  method                        fold 1  fold 2  fold 3  fold 4  fold 5    mean
  last value (yesterday)        24.1    25.3    27.5    23.9    22.5      24.7
  seasonal naive (7 days ago)   12.6    14.4    11.0    13.1    12.7      12.7
  moving average (past week)    27.7    29.3    28.9    26.8    27.8      28.1
  linear regression on lags     9.3     7.6     7.4     6.9     6.9       7.6
  random forest on lags         11.8    16.3    10.4    11.6    13.0      12.6
```

Three things to read from this table. First, two of the baselines are poor because they ignore the weekday; seasonal naive, at 12.7 loaves, is the one to beat. Second, the linear model beats it clearly, at 7.6. Third, the random forest, the more flexible model, only matches the baseline. One reason is specific to trees: a forest predicts by averaging target values it saw in training, so it can never forecast a number higher than any it has seen. On a rising series that is a handicap. A common remedy is to have the model predict the change since last week instead of the level.

scikit-learn has the same splitter built in. `TimeSeriesSplit` never puts a training row after a test row, provided your rows are in time order:

```python
splitter = TimeSeriesSplit(n_splits=N_FOLDS, test_size=TEST_DAYS)
sk_scores = []
for train_rows, test_rows in splitter.split(X):
    model = LinearRegression().fit(X[train_rows], y[train_rows])
    sk_scores.append(mean_absolute_error(y[test_rows], model.predict(X[test_rows])))
```

```text
TimeSeriesSplit, linear regression: mean MAE 7.6 (by hand: 7.6)
```

## Choosing a metric: MAE, and the trouble with percentages

We have been using the **mean absolute error** (MAE) from Day 5: the average size of the miss, in the units of the series. "Off by 7.6 loaves a day" is a sentence a baker can act on.

People often prefer a percentage, the **mean absolute percentage error** (MAPE): the average of `abs(error) / abs(true value)`. It reads well and compares across products. It also divides by the true value, and that breaks when the true value is near zero. The example shows it by asking the same forecasts a second question: not "how many loaves?" but "how many more than the same day last week?" The misses in loaves are identical.

```text
Last fold. MAE: 6.9 loaves in both cases
  MAPE when predicting sales (around 310):      2.2%
  MAPE when predicting the weekly change (near 0): 167%
```

Nothing got worse between those two lines except the denominator. Use MAPE only for quantities that stay well away from zero; never for changes, profits, temperatures in Celsius, or products that sell zero on some days. When in doubt, report MAE next to the MAE of the seasonal naive baseline. That ratio is a fair "percentage".

## The classic mistake: a random split

Here is the mistake from the opening, made on purpose in `leaky_split_and_multistep.py`. We describe each day by the calendar alone (day number and weekday), train a forest, and test it twice.

```python
# WRONG: train_test_split shuffles, so test days are scattered among training days.
X_train, X_test, y_train, y_test = train_test_split(
    X_calendar, sales, test_size=0.25, random_state=0
)
```

```text
A. Same model, same features, two ways of testing
   random split (leaks the future):   MAE 10.0 loaves
   walk-forward (honest):             MAE 16.7 loaves
   For comparison, 'same weekday last week' scored 12.7 in example 1.
```

The random split says the model beats the baseline. Walk-forward says it loses to it. Same model, same features. With a random split, every test day has training days just before and just after it, so the model only has to fill gaps: it knows how that week was going. Real forecasting has no day after. The random split measured a different, easier skill, and its number would have been the one in the report.

The same leak has quieter forms. A "7-day average" feature that includes the day being predicted. A scaler fitted on the whole series before splitting. A feature such as tomorrow's weather that will not be known when the forecast has to be made (you would have a weather forecast, which is less accurate). Each one lets a little of the future into the past.

## Forecasting several steps ahead

So far every forecast was for one day ahead, with real sales available up to yesterday. A baker ordering flour needs the next four weeks. To forecast day 2 the model needs day 1's sales as a lag feature, and that has not happened. The simplest answer is the **recursive forecast**: use the model's own prediction in its place.

```python
    history = list(series[:origin])              # real sales up to the origin
    for day in range(origin, origin + n_ahead):
        prediction = model.predict([features_for(history, day)])[0]
        history.append(prediction)               # the forecast stands in for the truth
```

Each step is now built on earlier forecasts, so earlier errors are carried forward and added to. Averaged over 17 starting days:

```text
   days ahead    linear model, fed its own forecasts    repeat last week
   1                  6.4                                 13.0
    1 to 7           10.4                                 12.6
    8 to 14          16.1                                 16.0
   15 to 21          19.3                                 18.6
   22 to 28          22.7                                 21.9
```

One day ahead the model's error is half the baseline's. Over the first week it is still ahead. From the second week on, "repeat last week's pattern" is just as good, because the model's edge came from knowing the last few days, and that knowledge goes stale. Always evaluate a forecast at the horizon you will use it for.

## When simple baselines win, and how to know your forecast works

Simple baselines win more often than newcomers expect:

*   **At long horizons**, as we just saw.
*   **On short series.** A model with twelve features and two years of monthly data has 24 rows to learn from.
*   **When the series is nearly all season and noise**, so there is nothing more to find.
*   **When the world shifts.** A model trained on last year's pattern can be confidently wrong; "same as last week" adapts within a week.

That is also when not to use a learned forecaster: if it cannot beat seasonal naive in walk-forward testing at your horizon, ship the baseline. It is free, and everyone can understand it.

The most common mistakes are the ones this lesson has staged: shuffling; features that contain the future; judging by one-step error when the forecast is used weeks ahead; and quoting MAPE on a series that touches zero. One more is quieter: reporting a single number. A forecast is a range, and the spread of your walk-forward errors tells you roughly how wide.

You know a forecast is working when it beats the best baseline in every fold, or nearly, and not just on average; when its error in real use matches its walk-forward error (a much worse real-world error means a leak); and when a plot of forecast against actual shows no pattern in the misses, such as always too low on Saturdays.

Other tools build on the same ingredients. Classical statistical methods such as exponential smoothing and ARIMA model level, trend, season and lags directly and are strong on short series. Neural networks, including Day 9's recurrent networks, can help when there are many related series to learn from together. Whatever the tool, the testing in this lesson does not change.

## Where this leads

The next lesson predicts something with no time axis at all: what a person will like. The data there is a table that is mostly empty, and the baseline to beat is "recommend what is popular". The habit carries over: set the bar with something simple, then test the way the model will really be used.

---

*"The logbook may be read as far back as you like, but never one line ahead."*

**End of Lesson 48**

---
