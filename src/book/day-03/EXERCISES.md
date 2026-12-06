These exercises practise telling regression from classification, reading train and test scores, and training a model two ways: with scikit-learn and with your own gradient descent.

## Exercise 1: Regression or classification?

For each task, say whether it is regression or classification, and name what the label would be in the training data.

1. Estimating how many minutes a food delivery will take.
2. Deciding whether a bank transaction is fraudulent.
3. Sorting photos of handwritten digits into 0 to 9.
4. Predicting tomorrow's highest temperature.
5. Predicting whether tomorrow's highest temperature will be above 30°C.

<details>
<summary>Show answer</summary>

1. **Regression.** The label is the delivery time in minutes, a number on a continuous scale.
2. **Classification.** The label is one of two categories: fraud or not fraud.
3. **Classification.** The label is one of ten categories. The categories happen to be digits, but they are names, not amounts: a "7" is not "more" than a "3" here.
4. **Regression.** The label is the temperature.
5. **Classification.** The label is yes or no. Tasks 4 and 5 use the same data, which shows that the type of problem is decided by the question you ask, not by the data.

</details>

## Exercise 2: Read the scores

Three teams train a model to predict whether a customer will renew a subscription. Each reports accuracy on the training set and on the test set:

- Team A: training 99%, test 71%
- Team B: training 68%, test 67%
- Team C: training 88%, test 86%

Which model would you use? What has gone wrong for each of the other two, and what is one thing each team could try?

<details>
<summary>Show answer</summary>

Use **Team C's** model. It has the best test score, and the test score is the one that estimates how the model will do on new customers. Its training and test scores are close, which shows it has learned patterns that carry over.

**Team A is overfitting.** The model is nearly perfect on examples it has seen and much worse on new ones, so it has memorized the training data. They could collect more training data or use a simpler model.

**Team B is underfitting.** The scores are close to each other but both are low, so the model is too simple to capture the pattern (or the features do not contain enough information). They could try a more flexible model or add more useful features.

A common mistake is to pick Team A because 99% is the biggest number. The training score only tells you how well the model remembers.

</details>

## Exercise 3: Train and test a linear regression

Open the "Run it" tab and pick `exercise_3_study_hours.py` from the file list. It creates data for 60 students: hours studied and exam score. Follow the `# TODO` comments to:

1. split the data, keeping 20% for testing (`random_state=42`),
2. train a `LinearRegression` model on the training part,
3. print the slope and intercept,
4. print the R² score on the test part,
5. predict the score for a student who studied 7.5 hours.

You are done when your program prints a slope close to 5 and an intercept close to 40, which are the values used to generate the data.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

rng = np.random.default_rng(0)
hours = rng.uniform(0, 10, 60)
scores = 40 + 5 * hours + rng.normal(0, 5, 60)

X = hours.reshape(-1, 1)
y = scores

# 1. Hold back 20% of the students for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Train on the training data only
model = LinearRegression()
model.fit(X_train, y_train)

# 3. What did the model learn?
print(f"Trained on {len(X_train)} students, tested on {len(X_test)}")
print(f"Slope: {model.coef_[0]:.2f} points per hour")
print(f"Intercept: {model.intercept_:.2f} points")

# 4. How good is it on students it has never seen?
predictions = model.predict(X_test)
print(f"R² on the test set: {r2_score(y_test, predictions):.3f}")

# 5. Use it
new_score = model.predict(np.array([[7.5]]))[0]
print(f"Predicted score for 7.5 hours: {new_score:.1f}")
```

Expected output:

```
Trained on 48 students, tested on 12
Slope: 4.86 points per hour
Intercept: 41.65 points
R² on the test set: 0.908
Predicted score for 7.5 hours: 78.1
```

The data was generated as `40 + 5 × hours` plus random noise, and the model recovered almost exactly that: about 4.9 points per extra hour, starting from about 42. It is not exactly 5 and 40 because of the noise and because the model saw only 48 students. The R² of 0.91 was measured on the 12 students the model never saw during training, so it is an honest estimate.

</details>

## Exercise 4: Fit the same line with gradient descent

Open the "Run it" tab and pick `exercise_4_gradient_descent.py`. It uses the same students, but there is no `LinearRegression`. The loop already computes the predictions, the errors and the loss (mean squared error). As it stands the slope `w` and intercept `b` never change, so the loss stays at 4557.972.

Follow the `# TODO` comments to compute the two gradients and take a step downhill on every pass through the loop. You are done when the loss falls to about 25 and the final line is close to the one from Exercise 3. Then change `learning_rate` to `0.04` and run again. What happens, and why?

<details>
<summary>Show answer</summary>

```python
import numpy as np

rng = np.random.default_rng(0)
hours = rng.uniform(0, 10, 60)
scores = 40 + 5 * hours + rng.normal(0, 5, 60)

w = 0.0               # slope: start with a guess of 0
b = 0.0               # intercept: start with a guess of 0
learning_rate = 0.02  # size of each step
steps = 1000

for step in range(steps + 1):
    predictions = w * hours + b
    errors = predictions - scores
    loss = np.mean(errors ** 2)  # mean squared error

    if step % 200 == 0:
        print(f"step {step:4d}  w = {w:6.3f}  b = {b:6.3f}  loss = {loss:9.3f}")

    # Gradients: which way is uphill for each parameter, and how steep?
    grad_w = np.mean(2 * errors * hours)
    grad_b = np.mean(2 * errors)

    # Step downhill
    w = w - learning_rate * grad_w
    b = b - learning_rate * grad_b

print(f"\nFinal line: score = {w:.2f} * hours + {b:.2f}")
```

Expected output:

```
step    0  w =  0.000  b =  0.000  loss =  4557.972
step  200  w =  5.736  b = 35.404  loss =    32.350
step  400  w =  5.069  b = 39.903  loss =    25.570
step  600  w =  4.981  b = 40.501  loss =    25.450
step  800  w =  4.969  b = 40.581  loss =    25.448
step 1000  w =  4.967  b = 40.591  loss =    25.448

Final line: score = 4.97 * hours + 40.59
```

The loss drops quickly at first, when the slope of the hill is steep, and then barely moves once the bottom is reached. The line it finds, about `4.97 × hours + 40.59`, is the best line for all 60 students. Exercise 3 found a slightly different line (4.86 and 41.65) because there the model was trained on only 48 of them.

With `learning_rate = 0.04` the numbers grow instead of shrinking: `w` and `b` become absurdly large, the loss is printed as `inf`, and you will see overflow warnings. The step is so large that each update jumps right across the valley and lands higher up on the other side, further away than before. This is the "too large" case from the lesson's foggy hillside.

</details>
