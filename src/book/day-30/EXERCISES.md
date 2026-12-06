These exercises practise planning your next steps: judging whether a learning resource is worth your time, scoping a first project, and starting one.

## Exercise 1: Is this resource worth your time?

You find three resources while searching for "learn deep learning":

1. A video course with excellent reviews, last updated seven years ago, built on a version of a framework that has since been replaced. Its final chapter covers "the newest language models".
2. A free university textbook on the mathematics of machine learning, published several years ago.
3. A blog post from last month titled "The 10 AI tools that make every other tool obsolete", with no links to papers or code.

For each, decide whether to use it and for what. What rule separates the first from the second, given that both are old?

<details>
<summary>Show answer</summary>

1. **Mostly skip.** Reviews tell you it was good when it was made. The code will not run on current versions of the framework, and its picture of "the newest" models is years out of date. If you use it at all, use it only for the conceptual explanations.
2. **Use it.** Linear algebra, calculus and probability have not changed. An older textbook on fundamentals is as valid as the day it was written.
3. **Skip.** It makes sweeping claims, gives nothing you can check, and describes the fastest-changing part of the field. Today's lesson suggests preferring sources that link to the paper or code they describe.

The rule: ask how fast the subject changes. Foundations (mathematics, the idea of training and testing, how attention works) age slowly, so the age of the resource hardly matters. Tools, library versions and "latest model" lists age within a year or two, so for those, check the date first.

</details>

## Exercise 2: Choose a first project

You have finished the course and have about five hours a week for the next month. Which of these is the best first project, and what is wrong with the other two?

1. Train your own large language model from scratch to compete with the commercial ones.
2. Build a classifier that sorts your own saved articles or emails into three or four categories you care about, and measure how well it works.
3. "Do something with AI in healthcare."

<details>
<summary>Show answer</summary>

**Project 2.** It is small enough to finish in a month, it uses data you have and understand, and it has a clear measure of success (accuracy on held-out examples). It exercises the whole pipeline from Day 25: collect, label, split, train, evaluate, improve. And because the result is useful to you, you are more likely to finish it.

Project 1 is impossible at this scale. Day 26 showed that pre-training needs enormous data, thousands of accelerators and a specialist team. A realistic version would be to fine-tune a small existing model.

Project 3 is not a project yet. It has no defined problem, no data and no measure of success, which is step 1 of the pipeline. It would also need data you probably cannot get and carries real ethical weight (Day 23). To make it workable, narrow it until it fits in a sentence like project 2 does.

</details>

## Exercise 3: Turn a self-assessment into a study plan

Open the "Run it" tab and pick `exercise_3_study_plan.py` from the file list. It holds a self-rating from 1 to 5 for each part of the course and a budget of 6 hours a week for 4 weeks. Complete the TODOs so the script shares out the 24 hours in proportion to how far each topic is below the target rating of 4, gives no time to topics already at the target, and prints the topics from weakest to strongest. You are done when the hours add up to 24. Then replace the ratings with your own.

<details>
<summary>Show answer</summary>

```python
# How confident you feel about each part of the course: 1 = lost, 5 = could teach it.
SELF_RATINGS = {
    "Data, training and evaluation (Days 1-7)": 4,
    "Neural networks and CNNs/RNNs (Days 8-9)": 2,
    "Text, embeddings and Transformers (Days 10-14)": 3,
    "LLMs, prompting and fine-tuning (Days 15-19)": 4,
    "Agents and multi-agent systems (Days 20-22)": 2,
    "Ethics, deployment and monitoring (Days 23-28)": 5,
}
HOURS_PER_WEEK = 6
WEEKS = 4
TARGET = 4          # the rating you want to reach everywhere

total_hours = HOURS_PER_WEEK * WEEKS

# The gap is how far each rating is below the target (never negative).
gaps = {topic: max(0, TARGET - rating) for topic, rating in SELF_RATINGS.items()}

# Share out the hours in proportion to the gaps.
total_gap = sum(gaps.values())
hours = {}
for topic, gap in gaps.items():
    hours[topic] = round(total_hours * gap / total_gap, 1) if total_gap > 0 else 0.0

print(f"Study plan: {total_hours} hours over {WEEKS} weeks\n")
for topic in sorted(gaps, key=gaps.get, reverse=True):
    print(f"  {hours[topic]:>5.1f} h  {topic}  (rating {SELF_RATINGS[topic]})")

print(f"\nHours planned: {sum(hours.values()):.1f} of {total_hours}")
if total_gap == 0:
    print("Every topic is at the target. Time to start a project instead.")
```

Expected output:

```
Study plan: 24 hours over 4 weeks

    9.6 h  Neural networks and CNNs/RNNs (Days 8-9)  (rating 2)
    9.6 h  Agents and multi-agent systems (Days 20-22)  (rating 2)
    4.8 h  Text, embeddings and Transformers (Days 10-14)  (rating 3)
    0.0 h  Data, training and evaluation (Days 1-7)  (rating 4)
    0.0 h  LLMs, prompting and fine-tuning (Days 15-19)  (rating 4)
    0.0 h  Ethics, deployment and monitoring (Days 23-28)  (rating 5)

Hours planned: 24.0 of 24
```

The two topics rated 2 are each two points below the target, and the topic rated 3 is one point below, so the 24 hours are split 2 : 2 : 1. The `max(0, ...)` keeps a topic rated 5 from getting a negative gap, and the check on `total_gap` avoids dividing by zero when every topic is already at the target.

</details>

## Exercise 4: Capstone starter

Open the "Run it" tab and pick `exercise_4_capstone_starter.py`. It is the skeleton of a complete small project on the breast cancer dataset that ships with scikit-learn (569 tumours, 30 measurements, benign or malignant). Complete the four TODOs: split the data, compare three models with cross-validation on the training set, test the best one once on the test set, then package it with pickle, reload it, and confirm the reloaded model gives the same predictions. You are done when the script prints three real scores, a classification report, and "identical predictions = True".

<details>
<summary>Show answer</summary>

```python
import pickle
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

data = load_breast_cancer()
X, y = data.data, data.target            # 0 = malignant, 1 = benign
print(f"{X.shape[0]} tumours, {X.shape[1]} measurements each")

# 1. Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=30, stratify=y
)

candidates = {
    "decision tree": DecisionTreeClassifier(max_depth=4, random_state=30),
    "k-nearest neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
}

# 2. Compare with cross-validation on the training set only
scores = {name: cross_val_score(candidate, X_train, y_train, cv=5).mean()
          for name, candidate in candidates.items()}
print("\nCross-validated accuracy:")
for name, score in scores.items():
    print(f"  {name:<22} {score:.3f}")

# 3 + 4. Pick the best and test it once
best_name = max(scores, key=scores.get)
best_model = candidates[best_name].fit(X_train, y_train)
print(f"\nBest model: {best_name}")
print(classification_report(y_test, best_model.predict(X_test), target_names=data.target_names))

# 5 + 6. Package, reload, and check the reloaded model behaves the same
blob = pickle.dumps({"name": best_name, "model": best_model})
reloaded = pickle.loads(blob)
same = (reloaded["model"].predict(X_test) == best_model.predict(X_test)).all()
print(f"Packaged and reloaded '{reloaded['name']}': identical predictions = {same}")
```

Expected output:

```
569 tumours, 30 measurements each

Cross-validated accuracy:
  decision tree          0.930
  k-nearest neighbours   0.972
  logistic regression    0.974

Best model: logistic regression
              precision    recall  f1-score   support

   malignant       0.98      0.98      0.98        53
      benign       0.99      0.99      0.99        90

    accuracy                           0.99       143
   macro avg       0.99      0.99      0.99       143
weighted avg       0.99      0.99      0.99       143

Packaged and reloaded 'logistic regression': identical predictions = True
```

This is the whole workflow of Days 5, 25 and 27 in about forty lines. Logistic regression and k-nearest neighbours finish almost level in cross-validation; with scores this close, either would be a reasonable choice. Look at the report by class, not just the accuracy: for a medical task the number that matters most is recall on the malignant class (0.98 here, meaning one malignant tumour in the test set was missed). A real system for this task would be a candidate for the human-in-the-loop pattern from Day 28.

To turn this starter into your own capstone, replace the dataset with one you care about and keep everything else.

</details>
