
# Lesson 47: Opening the box: explaining what a model learned

## A guide who cannot say why

Our explorer has hired a guide who is right about the weather nine days out of ten but cannot say how. That is fine until the day the guide is wrong, or until someone else has to decide whether to trust the guide with their own expedition. A trained model is that guide. Day 5 taught us to measure how often it is right. This lesson is about the other question: what is it looking at?

Day 23 listed the reasons explanations matter: trust, accountability, debugging and compliance. In practice the order is different. The reason you will meet first, and most often, is **debugging**. A test score tells you that a model works on your test set. It does not tell you whether it works for a reason that will still hold next month. Explanations are how you find out before your users do. They also support **fairness** work (is the model leaning on a proxy for a protected group, as on Day 23?), and in fields such as lending, insurance, hiring and healthcare, rules often require that a person affected by an automated decision can be told the main reasons for it.

## Two kinds of question

Explanations come in two sizes.

*   A **global** explanation describes the model as a whole: across all the data, which features does it rely on, and in what way?
*   A **local** explanation describes one prediction: why did this patient get this score?

They answer different questions and can disagree. A feature can matter little on average and decide everything for one unusual person.

We carry one example through the lesson: the diabetes dataset that ships with scikit-learn. It has 442 patients and ten measurements taken at a first visit (age, sex, body mass index `bmi`, blood pressure `bp`, and six blood tests `s1` to `s6`). The target is a score for how far the disease had progressed a year later. To test our tools, we add an eleventh column, `noise`, filled with random numbers. An honest explanation method should say it is worthless. This is a teaching example, not medical advice.

## Reading a linear model, and why scale matters

Day 3's linear regression predicts with a weighted sum: `prediction = intercept + coef_1 * feature_1 + coef_2 * feature_2 + ...`. Each **coefficient** says how far the prediction moves when its feature goes up by one unit, with the others held still. That makes a linear model its own global explanation. There is one trap: one unit of what?

```python
raw_model = LinearRegression().fit(X_train, y_train)

# After standardising, one unit means "one standard deviation" for every feature,
# so the coefficients can be compared with each other.
scaler = StandardScaler().fit(X_train)
std_model = LinearRegression().fit(scaler.transform(X_train), y_train)
```

```text
   feature   typical spread   raw coefficient   standardised coefficient
   sex              0.50            -18.32                 -9.2
   bmi              4.48              6.25                 28.0
   bp              13.85              0.94                 13.0
   s1              34.43             -0.69                -23.6
   s2              30.39              0.37                 11.2
   s5               0.54             65.55                 35.3
   noise            1.03             -1.16                 -1.2
```

(Six of the eleven rows are shown.) Read the raw column and `s5` looks ten times as important as `bmi`, and `bp` looks negligible. But `s5` is on a log scale and barely varies (a typical spread of 0.54), while `bmi` differs by several points from one patient to the next. Standardising (Day 25, step 3) puts every feature in the same unit, "one typical step for this feature", and the picture changes: `bmi` and `s5` lead, `bp` is third among the measurements that push the score up, and `noise` is near zero. **Never rank raw coefficients of features measured in different units.**

Notice also `s1` and `s2`: large coefficients with opposite signs. They are two cholesterol measurements that rise and fall together, and the model is playing one off against the other. We return to this under limits.

## Two importance scores that disagree

Most models are not a weighted sum. For a random forest (many decision trees voting, Day 3) we need another tool. Day 25's example ended by printing `feature_importances_`. That number is **impurity-based importance**: while each tree was built, how much did splits on this feature reduce the error? It is free, and it has two flaws. It is computed from the training data only, and it favours features with many distinct values, because they offer more places to split.

**Permutation importance** asks a more direct question. Take the test set, shuffle one column so it no longer lines up with the right patients, and measure how far the score falls. If the model was not using that feature, nothing happens.

```python
impurity = forest.feature_importances_

# Permutation importance: shuffle one column of the TEST data, so that feature
# no longer carries information, and measure how much the score drops.
perm = permutation_importance(forest, X_test, y_test, n_repeats=10, random_state=0)
```

```text
2. Random forest: train R^2 = 0.92, test R^2 = 0.32
   feature   impurity-based   permutation (drop in test R^2, +/- spread)
   bmi             0.300          0.174 +/- 0.024
   s5              0.293          0.212 +/- 0.070
   bp              0.093          0.040 +/- 0.014
   s3              0.059         -0.017 +/- 0.013
   s6              0.053         -0.004 +/- 0.009
   noise           0.050          0.001 +/- 0.012
   age             0.042          0.012 +/- 0.012
```

Both agree on the leaders. Look at `noise`, though. Impurity ranks our random numbers sixth of eleven, above age and sex. The forest's deep trees used the noise column to memorise individual training patients (train R^2 of 0.92 against 0.32 on the test set is the overfitting gap from Day 5), and impurity counts that memorising as importance. Permutation on the test set is not fooled: shuffling noise changes nothing.

Three reading notes. The `+/-` is the spread over ten shuffles; a value smaller than its spread is indistinguishable from zero. A slightly negative value means a shuffle happened to help, which is chance. And permutation importance works for any model, since it needs only predictions and a score.

## Partial dependence: the shape of an effect

Importance says how much a feature matters, not how. **Partial dependence** shows the shape. The recipe: pick a value, give every patient that value for the feature while leaving the rest of their row alone, predict, and average. Repeat over a range.

```python
for value in grid:
    X_changed = X_test.copy()
    X_changed[:, bmi] = value            # everyone gets this bmi, all else unchanged
    partial_dependence.append(forest.predict(X_changed).mean())
```

```text
   bmi = 20.1  ->  average predicted score 130.9
   bmi = 24.1  ->  average predicted score 132.2
   bmi = 28.0  ->  average predicted score 172.4
   bmi = 31.9  ->  average predicted score 184.1
```

The forest has learned something the linear model could not express: almost no change below about 24, then a sharp rise. The example plots the full curve.

## A local explanation for one patient

The same perturbing idea works for a single prediction. Take the test patient with the highest predicted score, replace one feature at a time with a typical value (the training median), and see how far the prediction moves.

```python
effects = []
for i in range(len(names)):
    changed = patient.copy()
    changed[i] = typical[i]
    effects.append(prediction - forest.predict([changed])[0])
```

```text
4. One patient: predicted score 290 (the average patient scores 152). Why so high?
   bmi    =   37.8 (typical   25.6)  adds +102.0 to the prediction
   s5     =    5.0 (typical    4.6)  adds  +55.5 to the prediction
   bp     =  119.0 (typical   93.0)  adds  +12.2 to the prediction
   age    =   62.0 (typical   50.0)  adds   +6.5 to the prediction
```

This is a sentence you could say to a person: "mostly your bmi, then this blood test." It is a rough tool. The effects need not add up to the gap between 290 and 152, because features interact and we only changed one at a time.

## Right for the wrong reason

Now the reason all of this is worth learning. The second example, `right_for_the_wrong_reason.py`, turns the task into a yes/no question (will this patient progress more than is typical?) and makes a classic mistake on purpose. The training table contains a column that was filled in after the outcome was known: the number of follow-up appointments during the year. Patients who got worse were called back more often, so the column gives the answer away. A feature that carries information from the future like this is called a **leak**. (The column is invented for the lesson.)

```text
1. Model trained on all 11 columns
   Test accuracy: 0.89   (looks like a great model)

2. Permutation importance (drop in test accuracy when a column is shuffled):
   follow_ups  +0.370
   s5          +0.024
   bmi         +0.008
   s3          +0.006
```

The test set cannot catch this, because it came from the same table and contains the same shortcut. Permutation importance can: one column carries almost everything, and it is a consequence of the outcome, not a cause. On the day of a first visit nobody has had a follow-up yet, so for a real new patient that column is 0:

```python
X_first_visit = X_test.copy()
X_first_visit[:, -1] = 0
leaky_real_accuracy = leaky.score(X_first_visit, y_test)
```

```text
   leaky model, test set with the leak:   0.89
   leaky model, real use without it:      0.54
   honest model, test set and real use:   0.71
   Always guessing the more common answer would score 0.50.
```

Accuracy collapses from 0.89 to 0.54, barely better than a coin. A model trained without the column scores 0.71: worse on paper, far better in use, and it leans on `s5` and `bmi`, the same features as before. The same pattern appears without any leak when a feature is merely **spurious**: correlated with the label in your data by accident of how it was collected, such as which hospital a scan came from.

The habit to take away: when a score looks too good, or one feature dominates, ask of that feature "would I really have this value at the moment of prediction, and why would it relate to the answer?"

## Beyond these tools: SHAP, saliency and probing

Three names you will meet, in outline only.

**SHAP-style attribution** is the careful version of our local explanation. It borrows Shapley values, an idea from game theory for sharing a payout fairly among players. The features are the players and the payout is the gap between this prediction and the average prediction. Each feature's share is its contribution averaged over the many orders in which features could be revealed, so interactions are shared out, and the shares add up exactly to the gap. That costs far more computation than our one-at-a-time loop.

For neural networks, a **saliency map** uses gradients. Day 6's backpropagation computes how the loss changes with each weight; the same machinery can compute how the output changes with each input pixel. Drawn over the image, it highlights the pixels the prediction is most sensitive to. Saliency maps can look convincing without being faithful to what the network computes, so treat one as a hint to test, not as proof.

**Probing** asks what a network represents inside. You record the numbers in a hidden layer for many inputs and train a small, simple model (the probe) to predict some property from them, such as whether a word is a noun. If the probe succeeds, the information is present in that layer. It does not prove the network uses it.

## Limits, common mistakes, and how to know it is working

**Correlated features.** When two features carry the same information, shuffling one hardly hurts because the model reads it from the other, so both can look unimportant when together they are essential (exercise 4 shows this). Linear models split the credit unstably, as with `s1` and `s2`. Partial dependence invents patients who cannot exist, such as a bmi of 20 alongside the blood tests of a much heavier person.

**Explanations are not causes.** The bmi curve describes how the model's prediction changes with bmi. It does not say what would happen to a patient who lost weight. Only an experiment, or careful causal analysis, can say that.

**An explanation is only as good as the model.** Our forest explains about a third of the variation in the test set. Its explanations are a faithful account of a mediocre model.

Common mistakes: ranking raw coefficients; computing importance on training data; trusting one run without looking at the spread; and reading "low importance" as "safe to delete" among correlated features.

How do you know your explanation is working? Plant a noise column and check it scores near zero. Repeat with a different seed or split and check the ranking holds. Remove the feature the explanation calls vital, retrain, and check the score falls. And show it to someone who knows the domain: either it matches what they expect, or you have found something worth investigating.

When not to bother: if a small linear model or a shallow tree scores about as well as a complex model, use the simple one and read it directly. That beats explaining a black box after the fact.

## Where this leads

The next lesson takes on data where the shortcut is time itself: forecasting, where the most common leak is letting the model see the future. And the capstone in Lesson 50 puts an explanation check into the list of things to do before anything ships.

---

*"A guide who is right earns your trust for a day; a guide who can show you why earns it for the journey."*

**End of Lesson 47**

---
