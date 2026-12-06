"""
Day 28 Example: When Should the Model Defer to a Human?

The lesson argues that the best future is humans and AI working together.
This simulation makes that concrete. A model screens 2,000 cases (think: loan
applications or medical scans). A human expert can also judge any case, but
their time is limited. We compare three ways of working:

  - the model decides everything
  - the human decides everything
  - the model decides when it is confident and hands the rest to the human

Everything is simulated, so the numbers illustrate the idea; they are not
measurements of real people or real systems.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(28)

# --- A noisy yes/no task -----------------------------------------------------
X, y = make_classification(
    n_samples=6000, n_features=8, n_informative=4, n_redundant=1,
    class_sep=0.8, flip_y=0.03, random_state=28,
)
X_train, X_cases, y_train, y_cases = train_test_split(X, y, test_size=2000, random_state=28)

# --- The model: fast, cheap, and it knows how sure it is ----------------------
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
prob_yes = model.predict_proba(X_cases)[:, 1]
model_answer = (prob_yes >= 0.5).astype(int)
confidence = np.maximum(prob_yes, 1 - prob_yes)      # 0.5 = coin flip, 1.0 = certain

# --- The human expert: right 90% of the time, on easy and hard cases alike -----
HUMAN_ACCURACY = 0.90
human_is_right = rng.random(len(y_cases)) < HUMAN_ACCURACY
human_answer = np.where(human_is_right, y_cases, 1 - y_cases)

model_acc = (model_answer == y_cases).mean()
human_acc = (human_answer == y_cases).mean()
print(f"Model alone: {model_acc:.1%} correct, 0 cases need a human")
print(f"Human alone: {human_acc:.1%} correct, {len(y_cases)} cases need a human")

# --- The model is much better when it is confident ----------------------------
print("\nModel accuracy by its own confidence:")
for low, high in [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]:
    in_band = (confidence >= low) & (confidence < high)
    acc = (model_answer[in_band] == y_cases[in_band]).mean()
    print(f"  confidence {low:.1f}-{min(high, 1.0):.1f}: {in_band.sum():4d} cases, {acc:.1%} correct")

# --- Teamwork: defer to the human below a confidence threshold ----------------
print("\nModel decides when confident, human decides the rest:")
print("  threshold   sent to human   team accuracy")
thresholds = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]
shares, accuracies = [], []
for threshold in thresholds:
    defer = confidence < threshold
    team_answer = np.where(defer, human_answer, model_answer)
    team_acc = (team_answer == y_cases).mean()
    shares.append(defer.mean())
    accuracies.append(team_acc)
    label = "all" if threshold > 1 else f"{threshold:.2f}"
    print(f"  {label:>9}   {defer.mean():>12.0%}   {team_acc:>12.1%}")

# Pick the best accuracy; among near-ties prefer the one that needs less human time.
best = int(np.argmax(np.round(accuracies, 3)))
print(f"\nBest team: {accuracies[best]:.1%} correct with the human seeing only "
      f"{shares[best]:.0%} of the cases.")
print("That beats the model alone AND the human alone, because each handles")
print("the cases it is better at. Deferring helps only while the human is more")
print("reliable than the model on the cases being handed over.")

plt.figure(figsize=(7, 4))
plt.plot(shares, accuracies, marker="o", label="model + human team")
plt.axhline(model_acc, color="gray", linestyle="--", label="model alone")
plt.axhline(human_acc, color="orange", linestyle=":", label="human alone")
plt.xlabel("Share of cases sent to the human")
plt.ylabel("Accuracy")
plt.title("Deferring uncertain cases to a human")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
