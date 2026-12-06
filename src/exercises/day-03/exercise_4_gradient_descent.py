"""
Day 3, Exercise 4: Fit a line with gradient descent, by hand

Same students as Exercise 3. This time there is no LinearRegression:
you will find the slope w and intercept b of the line

    predicted score = w * hours + b

by walking downhill on the loss (the mean squared error).
"""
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

    # TODO 1: compute the gradient of the loss with respect to w.
    #         It is the mean of 2 * errors * hours.
    grad_w = 0.0

    # TODO 2: compute the gradient of the loss with respect to b.
    #         It is the mean of 2 * errors.
    grad_b = 0.0

    # TODO 3: take one step downhill:
    #         new value = old value - learning_rate * gradient
    #         (do this for both w and b)

print(f"\nFinal line: score = {w:.2f} * hours + {b:.2f}")
