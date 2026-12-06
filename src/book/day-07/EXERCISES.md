These exercises practise the whole Week 1 pipeline on the Iris flowers: choosing an approach, reading a confusion matrix, and comparing models fairly.

## Exercise 1: Pick the approach

For each task, say whether it calls for supervised regression, supervised classification, or unsupervised clustering, and name one metric or check from Day 5 you would use to judge the result (where one applies).

1. A garden centre has measured 5,000 plants and recorded the species of each. It wants a tool that names the species of a new plant from its measurements.
2. The same garden centre wants to predict how tall a seedling will be after six months, in centimetres.
3. A botanist has measurements of 800 wild flowers from an unexplored valley. Nobody knows how many species there are.

<details>
<summary>Show answer</summary>

1. **Supervised classification.** There are labeled examples (the species) and the answer is a category. Judge it with accuracy, plus precision, recall and a confusion matrix to see which species get mixed up.
2. **Supervised regression.** There are labeled examples (past heights) and the answer is a number. Judge it with MAE or RMSE, which tell you how many centimetres the prediction is off by.
3. **Unsupervised clustering.** There are no labels at all, so the algorithm can only group similar flowers. There is no "accuracy" to compute, because there are no right answers to compare with; you inspect the groups and ask whether they make sense.

The deciding questions are always the same two: do I have labels, and is the thing I want to predict a category or a number?

</details>

## Exercise 2: Read a confusion matrix

A classifier was tested on 30 Iris flowers, 10 of each species. Rows are the true species, columns are the predicted species, in the order setosa, versicolor, virginica:

```
[[10  0  0]
 [ 0  8  2]
 [ 0  1  9]]
```

Work out by hand: (a) the accuracy, (b) the precision and recall for versicolor, and (c) which two species the model confuses. Then say why the accuracy alone would not have told you (c).

<details>
<summary>Show answer</summary>

(a) Correct predictions are on the diagonal: 10 + 8 + 9 = 27 out of 30, so the accuracy is **0.90**.

(b) For versicolor:

- Recall asks "of the real versicolor flowers, how many were found?" Row 2 holds the 10 real versicolors, and 8 were predicted correctly: 8 / 10 = **0.80**.
- Precision asks "of the flowers called versicolor, how many really were?" Column 2 holds everything predicted as versicolor: 8 + 1 = 9, of which 8 are right: 8 / 9 = **0.89**.

(c) The model confuses **versicolor and virginica**: two versicolors were called virginica and one virginica was called versicolor. Setosa is never involved in a mistake.

Accuracy squeezes the whole table into one number. It says 3 flowers were wrong, but not which ones. The confusion matrix shows that all the trouble is between two species, which tells you where to look for better features or more data.

</details>

## Exercise 3: How many neighbours?

Open the "Run it" tab and pick `exercise_3_knn_neighbors.py` from the file list. It loads the Iris data, splits it, and prints a table of zeros. Complete the function `knn_accuracy(k)` so that it trains a `KNeighborsClassifier` with `k` neighbours and returns the accuracy on the training set and on the test set.

You are done when the table shows real accuracies for k = 1, 3, 5, 15, 50 and 100. Then answer: which value of k shows a sign of memorizing the training data, and which one underfits?

<details>
<summary>Show answer</summary>

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=3, stratify=iris.target)


def knn_accuracy(k):
    """Train a KNN classifier with k neighbours; return (train accuracy, test accuracy)."""
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    return train_acc, test_acc


print(f"{'k':>4}{'train acc':>11}{'test acc':>10}")
for k in [1, 3, 5, 15, 50, 100]:
    train_acc, test_acc = knn_accuracy(k)
    print(f"{k:>4}{train_acc:>11.3f}{test_acc:>10.3f}")
```

Expected output:

```
   k  train acc  test acc
   1      1.000     0.933
   3      0.975     0.933
   5      0.975     0.933
  15      0.992     0.933
  50      0.908     0.933
 100      0.650     0.633
```

With **k = 1** the training accuracy is a perfect 1.000, because every training flower is its own nearest neighbour. The model has simply memorized the training set, which is the pattern behind overfitting from Day 5 (here the test accuracy happens to survive, because Iris is an easy dataset). With **k = 100** the model underfits: the training set has only 40 flowers of each species, so at most 40 of the 100 voters can be of the right species and the vote is easily lost; both accuracies collapse. The values in between all reach the same test accuracy: with only 30 test flowers, the test set cannot tell them apart.

</details>

## Exercise 4: Which measurements matter?

Open the "Run it" tab and pick `exercise_4_which_features.py` from the file list. Complete `evaluate(columns, name)` so that it trains a `LogisticRegression` using only the listed feature columns and prints the test accuracy and the confusion matrix. Then call it three times: with all four features, with only the sepal measurements (columns 0 and 1), and with only the petal measurements (columns 2 and 3).

You are done when you can say which pair of measurements carries the useful information, and which species are hard to separate without it.

<details>
<summary>Show answer</summary>

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=3, stratify=iris.target)


def evaluate(columns, name):
    """Train on the given feature columns only and print the results."""
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train[:, columns], y_train)
    y_pred = model.predict(X_test[:, columns])
    print(f"{name}: accuracy {accuracy_score(y_test, y_pred):.3f}")
    print(confusion_matrix(y_test, y_pred))


evaluate([0, 1, 2, 3], "All four features")
evaluate([0, 1], "Sepal length and width only")
evaluate([2, 3], "Petal length and width only")
```

Expected output:

```
All four features: accuracy 0.900
[[10  0  0]
 [ 0  8  2]
 [ 0  1  9]]
Sepal length and width only: accuracy 0.700
[[9 1 0]
 [0 6 4]
 [0 4 6]]
Petal length and width only: accuracy 0.900
[[10  0  0]
 [ 0  8  2]
 [ 0  1  9]]
```

The petal measurements alone do exactly as well as all four features, while the sepal measurements alone drop to 0.700. In the sepal-only confusion matrix, versicolor and virginica are mixed up almost at random (4 mistakes in each direction): their sepals are simply too similar. This is the Day 2 lesson in action: the quality of the data you feed in matters more than the algorithm. It also shows that more features are not automatically better; two good ones were enough.

</details>
