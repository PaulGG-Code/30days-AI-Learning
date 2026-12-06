These exercises practise the machine learning pipeline from today's lesson: splitting data honestly, training, evaluating, and choosing between models without spoiling the test set.

## Exercise 1: The perfect score

A friend trains a decision tree on all 150 Iris flowers, then asks it to predict the species of the same 150 flowers and proudly reports 100% accuracy. Explain what is wrong with this number, which step of the pipeline was skipped, and what your friend should do to get a number they can trust.

<details>
<summary>Show answer</summary>

The model was tested on the very flowers it learned from, so the score only shows that it memorised them. A decision tree with no depth limit can memorise almost any training set, so 100% here says nothing about new flowers. The skipped step is step 4, data splitting.

The fix: split the data before training (for example 70% training, 30% test), train on the training part only, and report accuracy on the test part. That number estimates how the model will do on flowers it has never seen.

</details>

## Exercise 2: Twenty tries at the test set

You train a decision tree with `max_depth` set to each value from 1 to 20. For each one you measure accuracy on the test set. Depth 7 scores highest, 0.96, so you write in your report: "Our model reaches 96% accuracy on unseen data." Is that sentence honest? What should you have done instead?

<details>
<summary>Show answer</summary>

Not quite. The test set was used 20 times to make a choice, so it is no longer unseen: you picked the depth that happened to suit these particular test flowers, and part of that 0.96 is luck. The true accuracy on new data is probably a little lower.

Instead, choose the depth using only the training data, either with a separate validation set or with cross-validation (as in today's runnable example). Once the depth is fixed, measure accuracy on the test set a single time and report that.

</details>

## Exercise 3: Your own pipeline on a new dataset

Open the "Run it" tab and pick `exercise_3_wine_pipeline.py` from the file list. It loads the Wine dataset (178 wines, 13 chemical measurements, 3 grape varieties) and prints a placeholder accuracy of 0.00. Complete the three TODOs: split the data (30% test, `random_state=42`, stratified), train a `DecisionTreeClassifier(random_state=42)`, and evaluate it on the test set. You are done when the script reports 124 training wines, 54 test wines, a real test accuracy, and a classification report.

<details>
<summary>Show answer</summary>

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Data collection
wine = load_wine()
X, y = wine.data, wine.target
print(f"{X.shape[0]} wines, {X.shape[1]} measurements, classes: {[str(n) for n in wine.target_names]}")

# Data splitting
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Model selection and training
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Evaluation on the unseen test set
y_pred = model.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)

print(f"Training wines: {len(X_train)}   Test wines: {len(X_test)}")
print(f"Test accuracy: {test_accuracy:.2f}")
print(classification_report(y_test, y_pred, target_names=wine.target_names))
```

Expected output:

```
178 wines, 13 measurements, classes: ['class_0', 'class_1', 'class_2']
Training wines: 124   Test wines: 54
Test accuracy: 0.96
              precision    recall  f1-score   support

     class_0       1.00      0.94      0.97        18
     class_1       0.91      1.00      0.95        21
     class_2       1.00      0.93      0.97        15

    accuracy                           0.96        54
   macro avg       0.97      0.96      0.96        54
weighted avg       0.97      0.96      0.96        54
```

The tree gets 52 of the 54 test wines right. `stratify=y` keeps the three varieties in the same proportions in both parts, which matters on a dataset this small.

</details>

## Exercise 4: Does scaling matter?

Open the "Run it" tab and pick `exercise_4_scaling_and_model_choice.py`. This extends exercise 3. The Wine measurements live on very different scales (one goes above 1,500, another stays below 2). Add a third candidate, k-nearest neighbours with a `StandardScaler` in front, score all three candidates with 5-fold cross-validation on the training set, then train the best one and report its test accuracy. You are done when three real scores are printed and the best candidate has been tested once. Before you run it, predict: which of the two k-NN versions will do better, and why?

<details>
<summary>Show answer</summary>

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

wine = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    wine.data, wine.target, test_size=0.3, random_state=42, stratify=wine.target
)

print("Largest value of 'proline':", X_train[:, 12].max())
print("Largest value of 'hue':    ", X_train[:, 10].max())

candidates = {
    "decision tree": DecisionTreeClassifier(random_state=42),
    "k-NN, raw features": KNeighborsClassifier(n_neighbors=5),
    "k-NN, scaled features": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
}

print("\nCross-validated accuracy on the training set:")
scores = {}
for name, candidate in candidates.items():
    scores[name] = cross_val_score(candidate, X_train, y_train, cv=5).mean()
    print(f"  {name:<24} {scores[name]:.3f}")

best_name = max(scores, key=scores.get)
best_model = candidates[best_name].fit(X_train, y_train)
print(f"\nBest candidate: {best_name}")
print(f"Test accuracy of the best candidate: {best_model.score(X_test, y_test):.3f}")
```

Expected output:

```
Largest value of 'proline': 1515.0
Largest value of 'hue':     1.71

Cross-validated accuracy on the training set:
  decision tree            0.862
  k-NN, raw features       0.710
  k-NN, scaled features    0.959

Best candidate: k-NN, scaled features
Test accuracy of the best candidate: 0.944
```

k-NN decides by distance. On raw features the distance is dominated by `proline`, simply because its numbers are the largest, so the other twelve measurements are almost ignored and accuracy is poor (0.710). After scaling, every feature counts equally and k-NN becomes the best of the three (0.959). The decision tree does not care about scale, because it only asks "is this value above or below a threshold?".

Notice the order of work: the choice was made with cross-validation on the training set, and the test set was opened once, at the end.

</details>
