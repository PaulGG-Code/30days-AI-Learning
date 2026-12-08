"""
Lesson 53, Exercise 4: How many questions does a comparison need?

The lesson measured ONE model. Usually you are comparing two: is version B
better than version A? This exercise finds out, by simulation, how often an
evaluation of a given size reaches the right verdict, and how often it
"finds" an improvement that is not there.

The script runs as it is, but prints only the standard error of one score.
"""
import numpy as np

rng = np.random.default_rng(0)
RUNS = 20_000                                     # simulated evaluations per setting

def simulate_scores(true_accuracy, n_questions):
    """RUNS measured accuracies of one model, each on n_questions fresh questions."""
    return rng.binomial(n_questions, true_accuracy, RUNS) / n_questions

print("standard error of ONE accuracy of about 0.8, by formula:")
for n in (50, 200, 500, 1000, 2000, 5000):
    print(f"   n = {n:>4}: {np.sqrt(0.8 * 0.2 / n):.4f}")

# TODO 1: write verdicts(acc_a, acc_b, n). Simulate RUNS evaluations of each
#         model with simulate_scores. For each run compute
#             difference = score_b - score_a
#             se_difference = sqrt(score_a * (1 - score_a) / n + score_b * (1 - score_b) / n)
#         (variances of independent estimates ADD) and return the share of
#         runs in which difference > 2 * se_difference: "we declare B better".

# TODO 2: print a table for n = 50, 200, 500, 1000, 2000, 5000 with two columns:
#         how often B is declared better when it truly is (0.80 against 0.84),
#         and how often when the two are identical (0.80 against 0.80).

# TODO 3: print the smallest n in the list that detects the real improvement
#         at least 80% of the time.

# TODO 4: an impatient team runs a 200-question evaluation of an unchanged
#         model against the baseline TEN times (ten "new versions" that are
#         all really the same) and reports the best one. How often does at
#         least one of the ten get declared better? Simulate it, and compare
#         with 1 - (1 - false_alarm_rate) ** 10.
print("\ncomparison not simulated yet (complete the TODOs)")
