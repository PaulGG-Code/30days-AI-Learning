"""
Day 28, Exercise 4: When does deferring stop helping?

Deferring to a human is only worth it if the human is better than the model
on the cases handed over. Here the model always hands over its 400 least
confident cases. You vary how good the human is and find the break-even point.

The script runs as it is, but the team accuracy is a placeholder (0.0%).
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

model_alone = (model_answer == y_cases).mean()
handed_over = np.argsort(confidence)[:400]            # the 400 least confident cases
model_on_those = (model_answer[handed_over] == y_cases[handed_over]).mean()
print(f"Model alone: {model_alone:.1%}")
print(f"Model's accuracy on the 400 cases it hands over: {model_on_those:.1%}\n")

print("human accuracy   team accuracy   verdict")
for human_accuracy in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90, 0.99]:
    human_answer = simulate_human(human_accuracy)
    # TODO 1: build the team's answers: start from model_answer.copy() and replace
    #         the handed_over cases with the human's answers.
    # TODO 2: compute the team's accuracy against y_cases.
    team = 0.0
    # TODO 3: set verdict to "helps" if the team beats the model alone, else "hurts".
    verdict = "?"
    print(f"{human_accuracy:>14.0%}   {team:>13.1%}   {verdict}")
