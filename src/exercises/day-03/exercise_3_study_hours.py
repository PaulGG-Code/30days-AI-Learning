"""
Day 3, Exercise 3: Train and test a linear regression model

We have 60 students: how many hours each one studied and their exam score.
Train a model on some of them and check it on the rest.
"""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Made-up data: score is roughly 40 + 5 * hours, plus some random noise
rng = np.random.default_rng(0)
hours = rng.uniform(0, 10, 60)
scores = 40 + 5 * hours + rng.normal(0, 5, 60)

X = hours.reshape(-1, 1)  # scikit-learn wants a 2D array of features
y = scores

# TODO 1: split X and y into training and test sets with train_test_split.
#         Keep 20% for testing and use random_state=42.

# TODO 2: create a LinearRegression model and fit it on the TRAINING data only.

# TODO 3: print the slope (model.coef_[0]) and the intercept (model.intercept_).

# TODO 4: predict the scores for the TEST data and print the R² score
#         with r2_score(y_test, predictions).

# TODO 5: predict the score of a student who studied 7.5 hours.

print(f"Students: {len(X)}")
print("Model not trained yet. Follow the TODO comments.")
