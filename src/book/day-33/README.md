
# Lesson 33: Building a stronger model: features, pipelines and tuning

## The quartermaster's question

Our explorer's expedition now runs on supplies carried up from the valley, and too many of those supply runs arrive late. The quartermaster has a ledger of 1,200 past runs and one question: can we tell in advance which runs will be late?

Day 25 built a first model in a dozen lines. This lesson is about the distance between a first model and a good one. There is no secret algorithm in that gap. It is a sequence of plain steps, each of which is measured, so that at the end we know what every step bought and can trust the final number:

1. Set a baseline.
2. Put the preprocessing inside a pipeline.
3. Engineer features.
4. Compare model families.
5. Tune hyperparameters.
6. Evaluate once on held-out data.
7. Study the errors.

Everything below comes from one runnable file, `stronger_model_step_by_step.py`. Its data is generated inside the file from hidden rules plus a good deal of chance, because the browser has no internet. Real tables are messier, but the method does not change.

## Three rules before we start

**The test set is locked away first and opened once.** Day 5 and Day 25 both said this. Here we hold to it through many more decisions than before.

**Every decision is made with cross-validation on the training data.** Which features, which model, which settings: each is judged by the 5-fold cross-validation of Day 5, never by the test set.

**Every score is printed with its spread.** Five folds give five scores. Their range tells us how much a score moves by chance alone, and that is what lets us tell a real improvement from luck.

The script's `report` function enforces the last two rules:

```python
def report(name, model, features):
    """5-fold cross-validation on the TRAINING data only. Print mean and spread."""
    scores = cross_val_score(model, features, y_train, cv=5)
    results[name] = scores
    print(f"   {name:<34} {scores.mean():.3f}  (folds from {scores.min():.3f} to {scores.max():.3f})")
```

## Look at the data and set a baseline

```text
   distance_km  load_kg  porters  leader_years  start_hour terrain season  late
0         39.4     70.0        4          13.0          10   ridge    wet     0
1         54.3    296.0        3           4.0           6  valley   snow     0
2         47.7    146.0        9           NaN           5  forest    wet     0
3         17.4    364.0        4          17.0           5  forest    wet     0
   1200 runs, 48% late, 100 missing leader_years
   900 runs to work with, 300 locked away until step 6
```

Five numeric columns, two text columns, a yes/no target, and gaps in one column. This is what ordinary tabular data looks like.

A **baseline** is the simplest thing that could possibly work. It tells you what score you get for no effort, so that later numbers mean something. We use two. The first ignores the features and always predicts the commonest answer. The second is a logistic regression on the numeric columns only, with gaps filled by the median.

```text
   always guess the commonest answer  0.524  (folds from 0.522 to 0.528)
   plain: numeric columns only        0.650  (folds from 0.567 to 0.683)
```

So 0.524 is worthless and 0.650 is the number to beat. Notice the spread already: the plain model's five folds range from 0.567 to 0.683. (The `solver="liblinear"` you will see in the code just selects a fitting method that is quick on small tables.)

## Preprocessing belongs inside the pipeline

The plain model threw away terrain and season because a logistic regression cannot read text. It also used unscaled numbers. Three standard repairs:

*   **Imputation** fills the gaps (Lesson 31 did this by hand with the median).
*   **Scaling** puts every numeric column on a comparable scale, as Day 4 explained.
*   **One-hot encoding** turns a text column into one 0/1 column per category, so `terrain` becomes four columns: is it valley, is it forest, is it ridge, is it glacier.

Different columns need different treatment. A `ColumnTransformer` routes each group of columns through its own preparation, and a `Pipeline` chains the preparation and the model into a single object:

```python
def make_pipeline(model, numeric_columns):
    prepare = ColumnTransformer([
        ("numbers", Pipeline([("fill_gaps", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numeric_columns),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prepare", prepare), ("model", model)])
```

```text
   + preprocessing pipeline           0.699  (folds from 0.672 to 0.728)
```

From 0.650 to 0.699, mostly because the model can now see terrain and season.

### Why not just prepare the table once, up front?

It is tempting to fill the gaps and scale the whole table at the start and then cross-validate. The trouble is that the median, the mean and the standard deviation are **learned from data**. If they are computed on all the rows, then every validation fold has already influenced how the training folds were prepared. Information has crossed from the rows we are testing on to the rows we are training on. That is called **leakage**, and it makes scores look better than they will be on new data.

When the whole pipeline is handed to `cross_val_score`, scikit-learn refits every step on the training folds only, each time, and applies it to the held-out fold as if those rows were new. Nothing crosses over.

How much does it matter? For scaling a table of this size, honestly, very little. It matters enormously for any step that looks at the labels, such as choosing the "best" columns. Exercise 3 shows the extreme case: on data that is pure noise, selecting columns before cross-validation reports 0.94 accuracy, and moving the same step inside the pipeline gives the true answer, 0.51. Since you cannot always tell in advance which steps are dangerous, the habit is simple: **anything that learns from more than one row goes inside the pipeline.**

There is a second, practical benefit. The pipeline is one object. When a new supply run arrives, `pipeline.predict` applies the same medians, the same scaling and the same encoding automatically. There is no separate preparation script to forget or to get out of step.

## Feature engineering

**Feature engineering** means building new columns that express what you know, or have noticed, about the problem. It is often the most valuable step. Start by looking, on the training data only:

```python
late_by_hour = X_train.assign(late=y_train).groupby("start_hour")["late"].mean()
```

```text
   3h: 0.77  4h: 0.63  5h: 0.39  6h: 0.27  7h: 0.26  8h: 0.22  9h: 0.38  10h: 0.62  11h: 0.80
```

Runs that leave around seven in the morning are rarely late. Runs that leave much earlier (in the dark) or much later (into the afternoon weather) often are. A logistic regression gives each column one weight, so it can only say "later is worse" or "later is better". It cannot say "the middle is best". We can say it for the model, with a column measuring distance from the best hour. A second idea comes from thinking about the work itself: what matters is probably not the total load but the load each porter carries.

```python
def add_features(table):
    """Each new column is computed from the row's own values, so no leakage."""
    table = table.copy()
    table["hours_from_7"] = (table["start_hour"] - 7).abs()
    table["load_per_porter"] = table["load_kg"] / table["porters"]
    return table
```

```text
   + two engineered features          0.786  (folds from 0.739 to 0.833)
```

From 0.699 to 0.786: the largest single gain in the lesson, from two lines of arithmetic. Note the docstring. These features are computed row by row from each row's own values, so they are safe to add outside the pipeline. (Choosing the number 7 did use the training data, which is why we looked at the training rows only.)

Did both features help? Exercise 4 takes them apart, and the answer is instructive. The logistic regression gets its whole gain from `hours_from_7` and nothing from `load_per_porter`. A boosted-tree model is the other way round: it can find the dip around seven by itself with two thresholds, but it cannot divide one column by another, so the ratio is the feature it needs. Which features help depends on what the model cannot work out alone.

## Compare model families

With the features fixed, we swap the last step of the pipeline for the two tree ensembles from Lesson 32:

```python
forest = RandomForestClassifier(n_estimators=30, random_state=42)
boosted = GradientBoostingClassifier(n_estimators=40, max_depth=2, random_state=42)
report("random forest", make_pipeline(forest, numeric_fe), X_train_fe)
report("gradient boosting", make_pipeline(boosted, numeric_fe), X_train_fe)
```

```text
   random forest                      0.797  (folds from 0.761 to 0.833)
   gradient boosting                  0.816  (folds from 0.778 to 0.856)
```

Gradient boosting leads at 0.816, against 0.786 for the logistic regression. The hidden rules contain combinations (a heavy load matters much more on high ground), and trees can represent "if this and that" where a logistic regression cannot. The gap is about the size of the spread across folds, so this is a reasonable choice, not a proven one. Trees do not need the scaling step, but it does them no harm, and keeping one pipeline for every model keeps the comparison fair.

## Tune the hyperparameters

**Hyperparameters** are the settings chosen before training, such as tree depth and learning rate. `GridSearchCV` tries every combination in a grid, cross-validates each one, and keeps the best:

```python
grid = {"model__max_depth": [2, 3], "model__learning_rate": [0.1, 0.3]}
search = GridSearchCV(make_pipeline(boosted, numeric_fe), grid, cv=5)
search.fit(X_train_fe, y_train)
```

The name `model__max_depth` (two underscores) means "the `max_depth` setting of the pipeline step called `model`". Because the search wraps the whole pipeline, the preprocessing is refitted inside every fold here too.

```text
   depth 2, learning rate 0.1:  0.816  (std across folds 0.026)
   depth 3, learning rate 0.1:  0.809  (std across folds 0.025)
   depth 2, learning rate 0.3:  0.824  (std across folds 0.021)
   depth 3, learning rate 0.3:  0.806  (std across folds 0.026)
   Best: {'model__learning_rate': 0.3, 'model__max_depth': 2}  ->  0.824
```

Read this table with care. The best setting scores 0.824 and the one we started with scores 0.816. The difference is 0.008. The standard deviation across folds is about 0.02 to 0.03. The four settings are, for practical purposes, tied, and "the best" is partly whichever one got lucky on these folds. Tuning bought us almost nothing here, and it would be dishonest to present 0.824 as a hard-won improvement.

That is the usual order of things: the data and the features matter most, the choice of model family next, and tuning last. When a grid has many settings, `RandomizedSearchCV` tries a random sample of combinations instead of all of them, which is usually the better use of time.

## The one final evaluation

All decisions are made, so the test set can be opened, once:

```python
final_model = search.best_estimator_
test_accuracy = final_model.score(X_test_fe, y_test)
```

```text
6. Test accuracy of the final model, measured once: 0.803
```

The test score, 0.803, is a little below the cross-validated 0.824. That is expected for two reasons. We picked the highest of several noisy cross-validation scores, and the highest of several noisy numbers tends to flatter. And 300 test runs is a small sample: a score near 0.80 measured on 300 examples is uncertain by roughly two percentage points either way. The honest summary is "about 80%", up from 65% for the plain baseline.

Whatever the number is, it stands. If we now went back, changed something and tested again, the test set would start to become part of the training process, and its score would stop being an honest estimate.

## Error analysis

A single accuracy number hides where the model fails. The last step is always to look at the mistakes.

```text
   on time, predicted on time: 133    on time, predicted late:  24
   late, predicted on time:     35    late, predicted late:    108
   59 mistakes. 33 were close calls (probability between 0.3 and 0.7); 26 were confident and wrong.
   Error rate on close calls: 0.38   on confident predictions: 0.12
   Error rate by terrain:
   forest: 0.25 (of 79)   glacier: 0.13 (of 60)   ridge: 0.19 (of 52)   valley: 0.19 (of 109)
```

Three things to read from this.

First, the confusion matrix from Day 5: the model misses late runs (35) more often than it raises false alarms (24). If a missed late run costs more than a false alarm, we could lower the probability at which we predict "late", trading one kind of error for the other.

Second, the model knows when it is unsure. More than half of the mistakes are close calls, where the error rate is 0.38. On confident predictions it is 0.12. In practice that suggests acting on the confident predictions and sending the close calls to a person.

Third, the errors are not spread evenly: forest runs are wrong a quarter of the time. That is a lead, not a conclusion (79 runs is a small group), but it is where to look next for a missing feature or a data problem. With real data, reading the confident mistakes one by one is often the most useful hour of a project. Some turn out to be wrong labels, and others reveal something the columns do not record.

There is also a limit that no model can pass. Because this data was generated, we can check: a model that knew the hidden rules exactly would still score only 0.833 on this test set, because chance decides the rest. Our 0.803 is close to that ceiling. With real data you never know the ceiling, which is one more reason not to chase the last half a percentage point.

## Common mistakes, and when not to bother

*   **Tuning on the test set.** Any choice made by looking at test scores, even "just checking", spends the test set. Use cross-validation for choices.
*   **Leakage.** Preparation fitted on all rows, features built from the label, or columns that would not be known at prediction time (an `arrival_time` column in this table would predict lateness perfectly and be useless). A score that looks too good is the main warning sign.
*   **Chasing noise.** A rough rule: if the gap between two candidates is smaller than the spread across folds, treat them as tied and keep the simpler one.
*   **Skipping the baseline.** Without the 0.524 and the 0.650, the 0.803 would have no meaning.

Not every problem deserves all seven steps. If the plain baseline is already good enough for the decision it supports, stop. More machinery brings more ways to go wrong.

You know the process worked when the cross-validated score and the test score roughly agree, when each improvement you kept is larger than the fold-to-fold noise, and when you can explain in one sentence what each step added.

## Where this leads

Everything so far in the course has learned from a fixed table of examples with the answers attached. In Lesson 34 our explorer meets a different kind of learner, one that has no table at all. It acts, sees what happens, and improves from reward alone.

---

*"A stronger model is rarely a cleverer algorithm; it is the same algorithm, fed better features and judged more honestly."*

**End of Lesson 33**

---
