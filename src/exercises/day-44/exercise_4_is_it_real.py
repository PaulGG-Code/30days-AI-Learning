"""
Lesson 44, Exercise 4: Is the improvement real? Is the regression real?

Same verdicts as exercise 3. This time put an uncertainty range on every
difference, then find out how many questions a trustworthy answer would need.

The script runs as it is, but every interval is "+0.00 to +0.00" until you
complete TODO 1, and only the first row of Part 1 is printed until TODO 2.
"""
import numpy as np

CATEGORY = np.array(["facts"] * 12 + ["numbers"] * 12 + ["not in handbook"] * 6)
BASELINE = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0,     # facts
                     1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0,     # numbers
                     1, 1, 1, 1, 1, 1])                      # not in handbook
CANDIDATE = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1,
                      1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1,
                      1, 0, 0, 1, 0, 1])


def bootstrap_interval(a, b, size=None, n_resamples=5000, seed=0):
    """95% interval for mean(b) - mean(a) over resampled test sets of `size` questions."""
    size = size or len(a)
    # TODO 1: the paired bootstrap, as in the lesson's example.
    #   - make a random generator: rng = np.random.default_rng(seed)
    #   - draw question numbers: rng.integers(0, len(a), size=(n_resamples, size))
    #     (each row is one resampled test set; the same questions are used for a and b)
    #   - for every row compute mean(b) - mean(a)
    #   - return the 2.5th and 97.5th percentiles of those differences,
    #     rounded to 2 decimals
    return np.array([0.0, 0.0])   # placeholder


def describe(label, a, b):
    low, high = bootstrap_interval(a, b)
    verdict = "includes 0: not settled" if low <= 0 <= high else "excludes 0: a real change"
    print(f"  {label:<16} n={len(a):<3} difference {b.mean() - a.mean():+.2f}   "
          f"95% interval {low:+.2f} to {high:+.2f}   {verdict}")


print("Part 1: the difference candidate - baseline, with its uncertainty")
describe("all questions", BASELINE, CANDIDATE)
# TODO 2: call describe() once for each category ("facts", "numbers",
#         "not in handbook"), passing only that category's questions.
#         Hint: mask = CATEGORY == "facts" selects them; BASELINE[mask] uses the mask.

print("\nPart 2: if the same pattern held on a bigger test set, how wide would")
print("the interval for 'all questions' be?")
for size in [30, 100, 300, 1000]:
    low, high = bootstrap_interval(BASELINE, CANDIDATE, size=size)
    print(f"  {size:>5} questions: {low:+.2f} to {high:+.2f}   (width {high - low:.2f})")
