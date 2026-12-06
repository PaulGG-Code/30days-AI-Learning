"""
Day 28, Exercise 3: The human only has time for 200 cases

A model screens 2,000 cases. One human expert (right 90% of the time) can
review only 200 of them. Which 200 should the human see?

The script runs as it is, but both strategies are placeholders that send
nothing to the human, so every line shows the model's own accuracy.
"""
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
# TODO 1: pick BUDGET different case numbers at random with
#         np.random.default_rng(2).choice(len(y_cases), size=BUDGET, replace=False).
random_cases = nobody
print(f"Human reviews 200 random cases:      {team_accuracy(random_cases):.1%}")

# Strategy 2: the human reviews the 200 cases the model is least sure about.
# TODO 2: np.argsort(confidence) lists the case numbers from least to most confident.
#         Take the first BUDGET of them.
unsure_cases = nobody
print(f"Human reviews 200 least sure cases:  {team_accuracy(unsure_cases):.1%}")

# TODO 3: print the model's own accuracy on the cases in unsure_cases, to see why
#         these are the right cases to hand over.
