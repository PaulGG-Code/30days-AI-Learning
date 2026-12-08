"""
Lesson 96, Exercise 4: Twelve prompts, one winner, and a confirmation run

Extends exercise 3. One assistant is evaluated with a baseline prompt and
twelve reworded prompts on 300 development questions. In this simulation NONE
of the twelve is truly better than the baseline. The script already finds the
"best" one. Your job is to judge it honestly, three ways.
"""
import numpy as np

# --- One assistant, a baseline prompt and twelve reworded prompts (simulated) -----------
# NONE of the twelve is truly better: every prompt has the same bar. Each prompt
# has its own luck on each question, as different wordings do.
# (The seed below was picked to give an unlucky search, the kind this exercise is about.)
N_QUESTIONS, N_VARIANTS, N_RESAMPLES = 300, 12, 10000
rng = np.random.default_rng(8)


def answer(ease):
    """1 where this prompt gets the question right, else 0."""
    return (ease + 0.3 * rng.normal(size=len(ease)) > -0.55).astype(float)


dev_ease = rng.normal(size=N_QUESTIONS)            # 300 questions used for choosing
held_ease = rng.normal(size=N_QUESTIONS)           # 300 questions locked away
dev_base, held_base = answer(dev_ease), answer(held_ease)
dev_variants = [answer(dev_ease) for _ in range(N_VARIANTS)]
held_variants = [answer(held_ease) for _ in range(N_VARIANTS)]


def paired_interval(differences, level, seed=0):
    """Bootstrap interval for the mean of per-question differences.
    level is in percent: 95 means the middle 95% of the resampled means."""
    # TODO 1: as in exercise 3. Make boot = np.random.default_rng(seed), draw
    #         picks of shape (N_RESAMPLES, len(differences)), take the mean of
    #         differences[picks] along axis 1, and return the two percentiles
    #         that cut off (100 - level) / 2 percent at each end.
    return np.array([0.0, 0.0])                    # placeholder


def verdict(low, high):
    return "excludes zero" if low > 0 or high < 0 else "includes zero"


# 1. The search: every variant against the baseline on the dev questions.
gains = np.array([(v - dev_base).mean() for v in dev_variants])
print(f"baseline prompt, dev accuracy {dev_base.mean():.1%}")
print("dev gain of each variant: " + " ".join(f"{g:+.1%}" for g in gains))
best = int(np.argmax(gains))
print(f"best: variant {best + 1}, {gains[best]:+.1%}")

# TODO 2: the naive judgement. Print the 95% paired interval for the best
#         variant's gain on the dev questions, and whether it excludes zero.

# TODO 3: the judgement corrected for twelve tries. If each of twelve comparisons
#         is allowed 5% / 12 of false alarms, the whole search has at most 5%.
#         So use level = 100 - 5 / N_VARIANTS instead of 95.

# TODO 4: the confirmation run. Compute the best variant's gain on the HELD-OUT
#         questions (held_variants[best] against held_base) with a 95% interval.
#         Only this one variant is tested there, so no correction is needed.
print("judgement: not made yet")
