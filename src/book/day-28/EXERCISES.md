These exercises practise thinking concretely about humans and AI working together: who should decide what, and how to tell whether the human in the loop is really adding anything.

## Exercise 1: Is this human oversight?

A bank uses a model to approve or reject loan applications. To keep "a human in the loop", every decision is shown to a reviewer who clicks Confirm or Override. The logs show that reviewers spend about four seconds per case and confirm the model's decision 99.7% of the time. Is this meaningful human oversight? Name the problem from the lesson and suggest two changes that would make the human's role real.

<details>
<summary>Show answer</summary>

No. Four seconds is not enough to read an application, and a 99.7% confirmation rate means the reviewers are passing the model's decisions through. This is automation bias: people tend to accept what the machine suggests. The bank has the appearance of oversight, and the accountability problem that goes with it, without the benefit.

Changes that would help (any two):

- Send the human only the cases where the model is unsure, and give them enough time for each, instead of asking them to rubber-stamp everything.
- Have the reviewer form their own judgment before seeing the model's suggestion, at least on a sample of cases.
- Measure the reviewers: slip in cases with known correct answers and check whether wrong model decisions get overridden.
- Give rejected applicants a route to a human who is free to reverse the decision.

</details>

## Exercise 2: Who should decide which cases?

Today's runnable example printed how accurate the model is at each level of its own confidence:

| Model confidence | Cases | Model accuracy |
|---|---|---|
| 0.5 to 0.6 | 176 | 60.2% |
| 0.6 to 0.7 | 200 | 74.5% |
| 0.7 to 0.8 | 250 | 82.8% |
| 0.8 to 0.9 | 325 | 89.2% |
| 0.9 to 1.0 | 1049 | 95.0% |

A human expert is right 90% of the time on any case. (a) Which confidence bands should go to the human if the goal is the most accurate team? (b) Without running code, estimate the team's accuracy if the human takes every case below 0.8. (c) Why would it be a mistake to send everything to the human?

<details>
<summary>Show answer</summary>

(a) Send a band to the human when the human (90%) beats the model there: the three bands below 0.8 (60.2%, 74.5%, 82.8%). The 0.8 to 0.9 band is a near tie (89.2% against 90%), so it is not worth the human's time. Above 0.9 the model (95%) is better than the human and should keep those cases.

(b) Expected correct answers: human on 176 + 200 + 250 = 626 cases at 90% gives about 563. Model on 325 cases at 89.2% gives about 290, and on 1049 cases at 95.0% gives about 997. Total about 1,850 of 2,000, or roughly 92.5%. (The example's simulated human got 91.8% at this threshold; the difference is chance in which cases the human got wrong.) Either way it beats the model alone (87.5%) and the human alone (about 90%).

(c) The human is worse than the model on the 1,049 high-confidence cases, so sending those over would lower accuracy from about 92% to 90%, and it would cost three times as much human time.

</details>

## Exercise 3: The human only has time for 200 cases

Open the "Run it" tab and pick `exercise_3_limited_human_time.py` from the file list. The model screens 2,000 cases and one human expert (right 90% of the time) can review only 200. Complete the TODOs to compare two ways of choosing those 200: at random, and the 200 the model is least confident about. Then print the model's own accuracy on those 200 least confident cases. You are done when the three accuracy lines show different, real numbers.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# --- The same simulated task as in today's example ------------------------------
X, y = make_classification(n_samples=6000, n_features=8, n_informative=4, n_redundant=1,
                           class_sep=0.8, flip_y=0.03, random_state=28)
X_train, X_cases, y_train, y_cases = train_test_split(X, y, test_size=2000, random_state=28)

model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
prob_yes = model.predict_proba(X_cases)[:, 1]
model_answer = (prob_yes >= 0.5).astype(int)
confidence = np.maximum(prob_yes, 1 - prob_yes)     # 0.5 = coin flip, 1.0 = certain

def simulate_human(accuracy, seed=32):
    """A human who is right with the given probability on every case."""
    rng = np.random.default_rng(seed)
    is_right = rng.random(len(y_cases)) < accuracy
    return np.where(is_right, y_cases, 1 - y_cases)

human_answer = simulate_human(0.90)
BUDGET = 200

def team_accuracy(sent_to_human):
    """sent_to_human: array of case numbers the human reviews; the model decides the rest."""
    answers = model_answer.copy()
    answers[sent_to_human] = human_answer[sent_to_human]
    return (answers == y_cases).mean()

nobody = np.array([], dtype=int)
print(f"Model alone:                         {team_accuracy(nobody):.1%}")

# Strategy 1: the human reviews 200 cases picked at random.
random_cases = np.random.default_rng(2).choice(len(y_cases), size=BUDGET, replace=False)
print(f"Human reviews 200 random cases:      {team_accuracy(random_cases):.1%}")

# Strategy 2: the human reviews the 200 cases the model is least sure about.
unsure_cases = np.argsort(confidence)[:BUDGET]
print(f"Human reviews 200 least sure cases:  {team_accuracy(unsure_cases):.1%}")

model_on_unsure = (model_answer[unsure_cases] == y_cases[unsure_cases]).mean()
print(f"\nModel's own accuracy on those 200 least sure cases: {model_on_unsure:.1%}")
print(f"Highest confidence among them: {confidence[unsure_cases].max():.2f}")
```

Expected output:

```
Model alone:                         87.5%
Human reviews 200 random cases:      87.5%
Human reviews 200 least sure cases:  90.4%

Model's own accuracy on those 200 least sure cases: 61.5%
Highest confidence among them: 0.61
```

Random review barely changes anything: on a typical case the model is already right 87.5% of the time, so swapping in a 90% human gains almost nothing. The same 200 reviews spent on the least confident cases lift the team to 90.4%, because on those cases the model is right only 61.5% of the time and the human's 90% is a large improvement. The human's time is the scarce resource; the model's confidence tells you where to spend it.

</details>

## Exercise 4: When does deferring stop helping?

Open the "Run it" tab and pick `exercise_4_when_deferring_stops_helping.py`. This extends exercise 3. The model always hands its 400 least confident cases to a human, and you vary how accurate that human is, from 55% to 99%. Complete the TODOs to compute the team's accuracy for each human and print whether deferring helps or hurts compared with the model alone. You are done when the table is filled in. Then state the rule: how good does the human need to be?

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# --- The same simulated task as in today's example ------------------------------
X, y = make_classification(n_samples=6000, n_features=8, n_informative=4, n_redundant=1,
                           class_sep=0.8, flip_y=0.03, random_state=28)
X_train, X_cases, y_train, y_cases = train_test_split(X, y, test_size=2000, random_state=28)

model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
prob_yes = model.predict_proba(X_cases)[:, 1]
model_answer = (prob_yes >= 0.5).astype(int)
confidence = np.maximum(prob_yes, 1 - prob_yes)     # 0.5 = coin flip, 1.0 = certain

def simulate_human(accuracy, seed=32):
    """A human who is right with the given probability on every case."""
    rng = np.random.default_rng(seed)
    is_right = rng.random(len(y_cases)) < accuracy
    return np.where(is_right, y_cases, 1 - y_cases)

model_alone = (model_answer == y_cases).mean()
handed_over = np.argsort(confidence)[:400]            # the 400 least confident cases
model_on_those = (model_answer[handed_over] == y_cases[handed_over]).mean()
print(f"Model alone: {model_alone:.1%}")
print(f"Model's accuracy on the 400 cases it hands over: {model_on_those:.1%}\n")

print("human accuracy   team accuracy   verdict")
for human_accuracy in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90, 0.99]:
    human_answer = simulate_human(human_accuracy)
    answers = model_answer.copy()
    answers[handed_over] = human_answer[handed_over]
    team = (answers == y_cases).mean()
    verdict = "helps" if team > model_alone else "hurts"
    print(f"{human_accuracy:>14.0%}   {team:>13.1%}   {verdict}")
```

Expected output:

```
Model alone: 87.5%
Model's accuracy on the 400 cases it hands over: 68.8%

human accuracy   team accuracy   verdict
           55%           84.7%   hurts
           60%           86.0%   hurts
           65%           87.2%   hurts
           70%           87.9%   helps
           75%           88.8%   helps
           80%           90.0%   helps
           90%           91.9%   helps
           99%           93.4%   helps
```

The model is right on 68.8% of the cases it hands over. Deferring helps when the human does better than that on those cases and hurts when the human does worse: the switch from "hurts" to "helps" happens between 65% and 70%. The rule is that the human must be more accurate than the model **on the cases being handed over**, not more accurate than the model overall. A human who is right 75% of the time is worse than the model on average (87.5%) and still improves the team.

The reverse also holds. A tired, rushed or poorly informed reviewer (55% to 65% here) makes the team worse than the model alone. Putting a human in the loop is only a safeguard if the human is in a position to judge well.

</details>
