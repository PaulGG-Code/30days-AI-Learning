"""
Day 5, Exercise 3: Compute classification metrics yourself

A spam filter looked at 20 emails. y_true says what each email really was,
y_pred says what the filter predicted (1 = spam, 0 = not spam).
Fill in the confusion matrix counts and the four metrics, then check
your numbers against scikit-learn.
"""
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

y_true = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
y_pred = np.array([1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])

# TODO 1: count the four cells of the confusion matrix.
#         Hint: np.sum((y_true == 1) & (y_pred == 1)) counts the true positives.
tp = 0  # really spam, predicted spam
fn = 0  # really spam, predicted not spam
fp = 0  # really not spam, predicted spam
tn = 0  # really not spam, predicted not spam

# TODO 2: compute the metrics from tp, fn, fp, tn using the formulas in the lesson.
accuracy = 0.0
precision = 0.0
recall = 0.0
f1 = 0.0

print(f"TP = {tp}, FN = {fn}, FP = {fp}, TN = {tn}")
print(f"            mine   scikit-learn")
print(f"Accuracy    {accuracy:.3f}  {accuracy_score(y_true, y_pred):.3f}")
print(f"Precision   {precision:.3f}  {precision_score(y_true, y_pred):.3f}")
print(f"Recall      {recall:.3f}  {recall_score(y_true, y_pred):.3f}")
print(f"F1-score    {f1:.3f}  {f1_score(y_true, y_pred):.3f}")
