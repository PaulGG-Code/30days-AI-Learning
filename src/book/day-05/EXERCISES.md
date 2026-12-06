These exercises practise computing and choosing metrics, and using training, validation and test sets to catch overfitting.

## Exercise 1: Metrics from a confusion matrix

A screening test for a disease is tried on 1,000 people, 50 of whom have the disease ("positive" means "has the disease").

|                     | Predicted positive | Predicted negative |
| :------------------ | :----------------- | :----------------- |
| **Actually positive** | 40                 | 10                 |
| **Actually negative** | 30                 | 920                |

1. Calculate accuracy, precision, recall and F1-score.
2. A second "test" simply tells everyone they are healthy. What are its accuracy and its recall?
3. What do the two answers together tell you about accuracy?

<details>
<summary>Show answer</summary>

Here TP = 40, FN = 10, FP = 30 and TN = 920.

1. The four metrics:
   - Accuracy = (40 + 920) / 1000 = **0.96**
   - Precision = 40 / (40 + 30) = 40 / 70 ≈ **0.571**
   - Recall = 40 / (40 + 10) = 40 / 50 = **0.80**
   - F1 = 2 × (0.571 × 0.80) / (0.571 + 0.80) ≈ **0.667**
2. Telling everyone they are healthy is right for the 950 healthy people and wrong for the 50 ill ones: accuracy = 950 / 1000 = **0.95**. It finds none of the ill people, so recall = 0 / 50 = **0**.
3. A useless test scores 95% accuracy and the real test scores 96%, so accuracy barely distinguishes them. The reason is that the classes are imbalanced: only 5% of people are positive. Recall (0.80 against 0) and precision show the real difference. The precision of 0.571 also says something practical: of every 7 people told they have the disease, 3 do not, so a positive result should lead to a second, more careful test, not straight to treatment.

</details>

## Exercise 2: Which error costs more?

For each system, say whether you would mainly watch precision or recall, and name the error you are trying to avoid.

1. A filter that moves suspected spam out of the inbox, where the user never looks at the spam folder.
2. A smoke detector.
3. A system that picks the 10 best matching CVs out of 2,000 for a recruiter to read.
4. A scanner that flags possible tumours for a doctor to examine.

<details>
<summary>Show answer</summary>

1. **Precision.** The costly error is a false positive: a real email (a job offer, an invoice) hidden as spam and never seen. A few spam messages reaching the inbox are only an annoyance.
2. **Recall.** The costly error is a false negative: a fire that is missed. An occasional false alarm from burnt toast is acceptable.
3. **Precision.** The recruiter will read only the 10 that are chosen, so each of them should be a good match. Missing some other good candidates (lower recall) matters less to the recruiter, although it matters to those candidates, which is a fairness question the course returns to later.
4. **Recall.** A missed tumour is far worse than a healthy patient being looked at by a doctor, who can dismiss the false alarm.

The rule of thumb: when a false alarm is expensive, watch precision; when a miss is expensive, watch recall.

</details>

## Exercise 3: Compute the metrics yourself

Open the "Run it" tab and pick `exercise_3_metrics_by_hand.py` from the file list. It contains the true labels and a spam filter's predictions for 20 emails. Follow the `# TODO` comments to count TP, FN, FP and TN with numpy, then compute accuracy, precision, recall and F1 from those four numbers.

You are done when the "mine" column matches the "scikit-learn" column on every row.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

y_true = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
y_pred = np.array([1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])

# 1. The four cells of the confusion matrix
tp = np.sum((y_true == 1) & (y_pred == 1))  # really spam, predicted spam
fn = np.sum((y_true == 1) & (y_pred == 0))  # really spam, predicted not spam
fp = np.sum((y_true == 0) & (y_pred == 1))  # really not spam, predicted spam
tn = np.sum((y_true == 0) & (y_pred == 0))  # really not spam, predicted not spam

# 2. The metrics, straight from the formulas
accuracy = (tp + tn) / (tp + tn + fp + fn)
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)

print(f"TP = {tp}, FN = {fn}, FP = {fp}, TN = {tn}")
print(f"            mine   scikit-learn")
print(f"Accuracy    {accuracy:.3f}  {accuracy_score(y_true, y_pred):.3f}")
print(f"Precision   {precision:.3f}  {precision_score(y_true, y_pred):.3f}")
print(f"Recall      {recall:.3f}  {recall_score(y_true, y_pred):.3f}")
print(f"F1-score    {f1:.3f}  {f1_score(y_true, y_pred):.3f}")
```

Expected output:

```
TP = 4, FN = 2, FP = 3, TN = 11
            mine   scikit-learn
Accuracy    0.750  0.750
Precision   0.571  0.571
Recall      0.667  0.667
F1-score    0.615  0.615
```

The filter caught 4 of the 6 spam emails (recall 0.667) and raised 3 false alarms, so only 4 of its 7 "spam" verdicts were right (precision 0.571). Accuracy of 0.75 sounds reasonable, but a filter that marked nothing as spam would score 14 / 20 = 0.70 on these emails, so the filter is only a little better than doing nothing.

</details>

## Exercise 4: Catch overfitting with a validation set

Open the "Run it" tab and pick `exercise_4_spot_overfitting.py`. It creates 600 noisy points in two classes and splits them into training (360), validation (120) and test (120) sets. A decision tree becomes more complex as its `max_depth` grows. Follow the `# TODO` comments to:

1. train a tree for each depth in the list,
2. print its accuracy on the training set and on the validation set,
3. remember the depth with the best validation accuracy,
4. train a tree of that depth and print its accuracy on the test set.

You are done when you can point to the rows of your table that show underfitting and the rows that show overfitting.

<details>
<summary>Show answer</summary>

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_moons(n_samples=600, noise=0.35, random_state=0)

X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, random_state=0)
print(f"Training: {len(X_train)}, validation: {len(X_val)}, test: {len(X_test)}")

depths = [1, 2, 3, 5, 8, 12, 20]
best_depth = None
best_val_accuracy = 0.0

print("\ndepth  train acc  validation acc")
for depth in depths:
    # 1. Train a tree of this depth on the training set only
    model = DecisionTreeClassifier(max_depth=depth, random_state=0)
    model.fit(X_train, y_train)

    # 2. Compare what it scores on data it has seen and data it has not
    train_accuracy = model.score(X_train, y_train)
    val_accuracy = model.score(X_val, y_val)
    print(f"{depth:5d}  {train_accuracy:9.3f}  {val_accuracy:14.3f}")

    # 3. Keep track of the depth that does best on the validation set
    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        best_depth = depth

# 4. The final exam: the chosen model meets the test set once
final_model = DecisionTreeClassifier(max_depth=best_depth, random_state=0)
final_model.fit(X_train, y_train)
print(f"\nBest depth: {best_depth}")
print(f"Test accuracy at that depth: {final_model.score(X_test, y_test):.3f}")
```

Expected output:

```
Training: 360, validation: 120, test: 120

depth  train acc  validation acc
    1      0.775           0.792
    2      0.886           0.900
    3      0.886           0.900
    5      0.919           0.867
    8      0.964           0.850
   12      0.992           0.833
   20      1.000           0.817

Best depth: 2
Test accuracy at that depth: 0.850
```

- **Depth 1 underfits.** Both scores are low (about 0.78): a single yes/no question is too simple for this data.
- **Depths 2 and 3** are the best balance: training and validation accuracy are close and validation accuracy is at its highest (0.900).
- **From depth 5 onwards the tree overfits.** Training accuracy keeps climbing until it reaches a perfect 1.000 at depth 20, while validation accuracy falls from 0.900 to 0.817. The tree is memorizing the noise in the training points.

If you had chosen by training accuracy you would have picked depth 20, the worst of the overfit models. The validation set picked depth 2. The test accuracy of 0.850 is the number to report. It is lower than the validation score of 0.900, and that is normal: the depth was chosen because it did well on the validation set, so the validation score is slightly flattering. That is exactly why the test set is kept apart and used once.

</details>
