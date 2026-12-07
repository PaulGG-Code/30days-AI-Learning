
# Lesson 32: Decision trees and forests: models that ask questions

## A guide who only asks yes-or-no questions

Imagine our explorer meets a guide who identifies every plant on the mountain by asking short questions. Are the leaves longer than a hand? Is the stem woody? Three or four answers later the guide names the plant. Nothing is multiplied, nothing is weighted, and anyone can follow the reasoning.

That is a **decision tree**. Day 3 mentioned trees in a list of models and Day 25 trained one in two lines. This lesson opens the box. We will work out by hand how a tree chooses its questions, watch one overfit, see why a single tree cannot be trusted much, and then meet the two ways of combining many trees, **random forests** and **gradient boosting**, which are among the most useful models there are for data that comes in tables.

One dataset runs through the lesson: the breast cancer data from Day 5 (569 tumours, 30 measurements each, labelled 0 for malignant or 1 for benign). The two runnable files are `gini_split_by_hand.py` and `trees_forests_boosting.py`.

## How a tree picks a question

A tree is built from the top down. It starts with all the training examples in one group and looks for the question that splits them into two groups that are each as pure as possible, meaning each is mostly one class. Then it repeats the search inside each group.

### Measuring how mixed a group is

To compare questions we need a number for "how mixed". The usual one is **Gini impurity**: one minus the sum of the squared class shares. For two classes:

```python
def gini(labels):
    """0.0 means the group is pure (one class only). 0.5 is a 50/50 mix."""
    if len(labels) == 0:
        return 0.0
    share_benign = labels.mean()              # labels are 0 or 1, so the mean is a share
    share_malignant = 1 - share_benign
    return 1 - share_benign ** 2 - share_malignant ** 2
```

A group that is all benign scores `1 - 1 - 0 = 0`. An even mix scores `1 - 0.25 - 0.25 = 0.5`, the worst possible with two classes. One way to read the number: it is the chance that two labels drawn at random from the group (putting the first back before drawing the second) are different. Our 398 training tumours are 250 benign and 148 malignant, which gives 0.467.

### Scoring one question by hand

A question has the form "is this feature at or below this threshold?". It sends each example left (yes) or right (no). The score of a question is the Gini impurity of the two groups, averaged with weights equal to their sizes, so a large messy group counts for more than a small one:

```python
    goes_left = X_train[:, column] <= threshold          # True = answer is yes
    left, right = y_train[goes_left], y_train[~goes_left]
    weighted = (len(left) * gini(left) + len(right) * gini(right)) / n
```

For the question "is mean radius at or below 15.0?" the script prints:

```text
Candidate question: is mean radius <= 15.0?
  yes: 278 tumours, 244 benign,  34 malignant  -> Gini 0.215
  no:  120 tumours,   6 benign, 114 malignant  -> Gini 0.095
  weighted average Gini after the question: 0.179
```

Impurity fell from 0.467 to 0.179. Small tumours are mostly benign and large ones mostly malignant, so one question has done a lot of sorting.

### Trying every question

Is that the best question? The tree does not guess. It tries them all. For each of the 30 features, the candidate thresholds are the midpoints between neighbouring values found in the training data:

```python
for column in range(X_train.shape[1]):
    values = np.unique(X_train[:, column])               # sorted, no repeats
    for threshold in (values[:-1] + values[1:]) / 2:
        score = score_question(column, threshold)
        questions_tried += 1
        if score < best_score:
            best_score, best_column, best_threshold = score, column, threshold
```

```text
Tried 11010 questions across 30 features.
Best question: is worst radius <= 16.795?
  yes: 267 tumours, 244 benign,  23 malignant  -> Gini 0.157
  no:  131 tumours,   6 benign, 125 malignant  -> Gini 0.087
  weighted average Gini after the question: 0.134

scikit-learn's one-question tree chose: worst radius <= 16.795
```

Our forty lines of numpy and scikit-learn's `DecisionTreeClassifier` agree exactly. There is no hidden cleverness in a tree: it is an exhaustive search for the question that most reduces impurity, done again and again.

Two things follow from this mechanism. First, a tree only ever compares a feature with a threshold, so the scale of a feature does not matter. Trees need no standardising, which is why Day 25 skipped it. Second, the search is **greedy**: it takes the best question now and never goes back to reconsider, even if a slightly worse first question would have led to a better tree overall.

### Reading a printed tree

`export_text` prints a trained tree as indented rules. Here is one allowed two questions in a row:

```text
|--- worst radius <= 16.80
|   |--- worst concave points <= 0.14
|   |   |--- weights: [4.00, 237.00] class: 1
|   |--- worst concave points >  0.14
|   |   |--- weights: [19.00, 7.00] class: 0
|--- worst radius >  16.80
|   |--- texture error <= 0.45
|   |   |--- weights: [0.00, 3.00] class: 1
|   |--- texture error >  0.45
|   |   |--- weights: [125.00, 3.00] class: 0
```

Each indented level is one more question. The lines ending in `class:` are **leaves**, where the questions stop. The weights are the training tumours that ended up there, as `[malignant, benign]`, and the leaf predicts whichever is larger. The first leaf holds 237 benign and 4 malignant tumours, so anything landing there is called benign. This readability is the best reason to use a single tree: you can hand it to a specialist and ask whether the rules make sense.

Look at the third leaf, though. The tree spent a whole question separating out three tumours. That is the first sign of a problem.

## Depth and overfitting

`max_depth` limits how many questions a tree may ask in a row. With no limit, a tree keeps splitting until every leaf is pure, which means it can memorise almost any training set. The second script grows the tree deeper step by step:

```text
   depth  leaves  train accuracy  test accuracy
       1       2           0.927          0.912
       2       4           0.965          0.918
       3       7           0.980          0.924
       4      12           0.992          0.924
       5      14           0.995          0.930
       6      16           1.000          0.918
       7      16           1.000          0.918
```

Training accuracy climbs steadily to a perfect 1.000. Test accuracy barely moves after the first question and wobbles between 0.918 and 0.930, which on 171 test tumours is a difference of two tumours. Everything the tree learned after depth 1 or 2 was mostly about these particular 398 tumours, not about tumours in general. That widening gap between the two columns is overfitting, exactly as Day 5 described it. The later questions are fitted to tiny groups, like the three tumours above, where chance patterns look like rules.

The controls are `max_depth`, `min_samples_leaf` (the smallest group a leaf may hold) and a few similar settings. As always, choose them with cross-validation on the training data, not by looking at the test set.

## Why a single tree is unstable

There is a second weakness, and it is the one that leads to forests. Because every question depends on the ones above it, a small change in the data can change the first question, and then everything beneath it changes too. To see this, the script trains five full trees, each on a **bootstrap sample**: 398 tumours drawn at random from the training set with replacement, so some appear twice and some are left out.

```text
   tree 1: first question is about 'worst perimeter', test accuracy 0.936
   tree 2: first question is about 'worst radius', test accuracy 0.912
   tree 3: first question is about 'mean concave points', test accuracy 0.906
   tree 4: first question is about 'worst concave points', test accuracy 0.912
   tree 5: first question is about 'mean concave points', test accuracy 0.901
   The five trees disagree on 32 of 171 test tumours.
   Majority vote of the five trees: test accuracy 0.942
```

Same data source, same algorithm, four different opening questions, and disagreement on almost a fifth of the test tumours. A model whose answers depend this much on which examples it happened to see is said to have high **variance**.

The last line shows the way out. The trees make different mistakes, so when they vote, many individual mistakes are outvoted. The vote scores 0.942, better than any of the five trees alone.

## Forests: many trees vote

Training many models on bootstrap samples and combining their answers is called **bagging** (short for bootstrap aggregating). A **random forest** is bagging with trees plus one more trick. At every split, each tree may only choose among a random handful of the features (for classification, scikit-learn uses about the square root of the number of features by default). This forces the trees to differ from one another even more, and votes help most when the voters do not all make the same mistakes.

```python
for n_trees in [1, 5, 25, 100]:
    forest = RandomForestClassifier(n_estimators=n_trees, random_state=42).fit(X_train, y_train)
    print(f"   {n_trees:3d} trees: test accuracy {forest.score(X_test, y_test):.3f}")
```

```text
     1 trees: test accuracy 0.912
     5 trees: test accuracy 0.936
    25 trees: test accuracy 0.942
   100 trees: test accuracy 0.936
```

Most of the gain arrives with the first few trees, and then the score flattens. The dip from 25 to 100 trees is one test tumour, which is noise. Adding trees to a forest does not cause overfitting. It only costs time and memory, so the usual advice is to use a few hundred and stop worrying. A forest gives up the readability of a single tree: nobody can read a hundred trees.

## Boosting: each tree fixes the last one's mistakes

A forest builds its trees independently and lets them vote. **Gradient boosting** builds them in sequence, and each one has a job that depends on the ones before it.

The model starts with a single constant guess for everyone. Then it looks at its errors: for each training example, the gap between the true label and the probability the model currently predicts. A small tree is trained to predict those gaps, and a fraction of its output (the **learning rate**) is added to the model as a correction. Now the errors are a little smaller. A second small tree is trained on the errors that remain, and so on. Each tree is weak on its own. The strength is in the sum.

```python
boosted = GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.1,
                                     random_state=42).fit(X_train, y_train)
train_wrong = [int((pred != y_train).sum()) for pred in boosted.staged_predict(X_train)]
test_wrong = [int((pred != y_test).sum()) for pred in boosted.staged_predict(X_test)]
```

`staged_predict` replays the model's predictions after 1 tree, 2 trees, and so on:

```text
   trees so far  training mistakes  test mistakes
              1                148             64
              5                 11             12
             10                  9             14
             25                  6             12
             50                  2             12
            100                  0             10
   Final test accuracy: 0.942
```

After one small correction the model still calls every tumour benign, so it is wrong on all 148 malignant training tumours. Four trees later it is wrong on 11. By 100 trees it makes no training mistakes at all, and 10 on the test set.

Unlike a forest, boosting can overfit if you keep adding trees, because each one tries harder to fix the last few training errors, some of which are noise. The number of trees and the learning rate work together: a smaller learning rate needs more trees and usually generalises a little better. Watch a validation score as trees are added and stop when it stops improving. scikit-learn also offers `HistGradientBoostingClassifier`, a faster version of the same idea for larger tables.

## Feature importances and their limits

Tree models can report how much each feature contributed. The standard measure adds up, for each feature, the impurity reduction from every split that used it, and scales the totals to sum to 1.

```text
5. Random forest feature importances (top 5 of 30)
   worst concave points   0.159
   worst area             0.147
   worst perimeter        0.086
   worst radius           0.079
   mean radius            0.078
```

This is a helpful first look, but it is easy to read too much into it. The script demonstrates one limit by adding three exact copies of the top feature and training again:

```text
   After adding three exact copies of 'worst concave points':
   importance of the original column: 0.079   (was 0.159)
   importance of each copy:           0.097  0.074  0.123
```

The measurement is exactly as informative as it was, yet its importance halved, because four identical columns now share the credit. Real data is full of near-copies. Here radius, perimeter and area all measure size, so their importances are split in the same way. Keep three cautions in mind:

*   **Correlated features share importance.** A low number does not mean a feature is useless, and the ranking can change with the random seed.
*   **Importances describe the model, not the world.** They say what this model used on the training data. They do not say that changing a feature would change the outcome.
*   **Features with many distinct values are favoured,** because they offer more thresholds to try. A column of unique ID numbers can score well in a deep tree while being worthless on new data.

A sturdier check is **permutation importance**: shuffle one column of the test data and see how much the test score drops. scikit-learn provides it as `sklearn.inspection.permutation_importance`.

## When trees win, and when they do not

**Trees do well on tabular data**: rows and columns where each column means something different, such as age, price, a category code or a lab result. On tables like that, forests and boosted trees are very often as accurate as neural networks or better, and they are far less work. They need no scaling, they are hard to break with odd values, they train in seconds on a laptop for small tables, and their default settings are usually decent. For a new tabular problem, a forest or a boosted model is a sensible first serious attempt.

**Trees do poorly on raw perceptual data**: images, audio and text. A question about one pixel says almost nothing, and the useful features (edges, shapes, the meaning of a phrase) have to be built up from thousands of raw inputs working together. Building such features layer by layer is what neural networks are good at, which is why the second half of the core course was about them.

Two further limits are worth knowing. A tree's prediction is always put together from the training examples that landed in its leaves, so a tree model predicting a number cannot follow a trend beyond the range it saw in training: past the edge of the data its predictions go flat. A linear model can extend a trend, but a tree cannot. And a smooth straight-line relationship, which a linear model captures with one weight, takes a tree many staircase steps to approximate.

## Common mistakes, and how to know it is working

*   **Trusting a perfect training score.** A full-depth tree, a forest and a boosted model can all reach 1.000 on their training data. That number carries no information. Judge by cross-validation or held-out data only.
*   **Reading one tree as the truth.** We saw four different opening questions from five samples. Before you draw conclusions from a tree's rules, retrain it on a different sample and see what survives.
*   **Treating importances as explanations.** See the three cautions above.

You know a tree model is working when the gap between its training and validation scores is modest, when the validation score is stable across cross-validation folds, when it clearly beats a simple baseline (the one-question tree scored 0.912 here, so that is the number to beat), and when the features it leans on make sense to someone who knows the subject.

## Where this leads

Our explorer now has a strong, low-effort model for any table of data. Lesson 33 puts it to work: we take a messy table, build an honest baseline, and improve it step by step with pipelines, new features and tuning, checking at every step how much was really gained.

---

*"One guide can be wrong; a hundred guides who learned on different paths are rarely wrong in the same way."*

**End of Lesson 32**

---
