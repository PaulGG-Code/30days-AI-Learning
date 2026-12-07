"""
Lesson 44, Exercise 3: A regression gate

The lesson's golden set has 30 questions in three categories. Below are a
person's verdicts (1 = correct, 0 = wrong) for the old prompt (baseline) and
the new prompt (candidate). Decide automatically whether the new prompt may ship.

The script runs as it is, but the gate only looks at the overall score, so it
says SHIP. Complete the two TODOs and it should change its mind.
"""
import numpy as np

CATEGORY = np.array(["facts"] * 12 + ["numbers"] * 12 + ["not in handbook"] * 6)
BASELINE = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0,     # facts
                     1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0,     # numbers
                     1, 1, 1, 1, 1, 1])                      # not in handbook
CANDIDATE = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1,
                      1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1,
                      1, 0, 0, 1, 0, 1])


def category_scores(results):
    """Return {category: share correct} for one version's results."""
    # TODO 1: build a dictionary with one entry per category in CATEGORY.
    #         The value is the mean of `results` over that category's questions.
    #         Hint: results[CATEGORY == "facts"] selects the facts questions.
    return {}   # placeholder: no categories


def regression_gate(baseline, candidate, max_drop=0.10):
    """Return a list of (category, old score, new score) that fell by more than max_drop."""
    # TODO 2: compute the category scores of both versions and return a list of
    #         (category, old score, new score) for every category whose score
    #         dropped by more than max_drop.
    return []   # placeholder: nothing ever fails


print(f"Overall: baseline {BASELINE.mean():.2f} -> candidate {CANDIDATE.mean():.2f}")
print("\nBy category:")
old, new = category_scores(BASELINE), category_scores(CANDIDATE)
for cat in old:
    print(f"  {cat:<16} {old[cat]:.2f} -> {new[cat]:.2f}   ({new[cat] - old[cat]:+.2f})")

failures = regression_gate(BASELINE, CANDIDATE)
if CANDIDATE.mean() <= BASELINE.mean():
    print("\nVerdict: BLOCK (the overall score did not improve)")
elif failures:
    print("\nVerdict: BLOCK")
    for cat, was, now in failures:
        print(f"  '{cat}' fell from {was:.2f} to {now:.2f}")
else:
    print("\nVerdict: SHIP")
