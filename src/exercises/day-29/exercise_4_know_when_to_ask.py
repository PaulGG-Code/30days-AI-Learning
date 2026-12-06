"""
Day 29, Exercise 4: Add "know when to ask" to the digit reader

The classifier from exercise 3 goes to work reading digits on forms. Wrong
digits are costly, so it may pass any image it is unsure about to a person
(Day 28). You find how many images it must pass on to be at least 99%
accurate on the ones it keeps.

The script runs as it is, but the table is filled with placeholders.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data, digits.target, test_size=0.25, random_state=29, stratify=digits.target
)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X_train, y_train)
y_pred = model.predict(X_test)

# TODO 1: confidence = the largest predicted probability for each test image.
#         Use model.predict_proba(X_test) and .max(axis=1).
confidence = np.ones(len(y_test))      # placeholder: "always certain"

print("threshold   kept   passed to a person   accuracy on kept")
chosen = None
for threshold in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
    # TODO 2: keep = images whose confidence is at least the threshold.
    #         Compute how many are kept and the accuracy on the kept images.
    kept, kept_accuracy = 0, 0.0
    print(f"{threshold:>9.2f}   {kept:>4}   {len(y_test) - kept:>18}   {kept_accuracy:>16.3f}")
    # TODO 3: remember the FIRST threshold whose kept_accuracy is at least 0.99.

print(f"\nLowest threshold that reaches 99% on the kept images: {chosen}")
