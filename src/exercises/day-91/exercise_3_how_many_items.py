"""
Lesson 91, Exercise 3: How many items does a comparison need?

Model B is truly a little better than model A. How large must the benchmark be
before a comparison notices? You will measure the DETECTION RATE: over many
simulated benchmarks of a given size, the share in which the 95% interval for
"B minus A" lies entirely above zero.

The script runs as it is, but both comparisons are placeholders that never
detect anything.
"""
import numpy as np

SHARPNESS = 2.0
ABILITY_A, ABILITY_B = 1.0, 1.3

def sit_benchmark(ability, difficulty, rng):
    """One model answers every item once. Returns True/False per item."""
    chance = 1.0 / (1.0 + np.exp(-SHARPNESS * (ability - difficulty)))
    return rng.random(len(difficulty)) < chance

def unpaired_detects(a, b):
    """True if the UNPAIRED 95% interval for mean(b) - mean(a) is entirely above 0."""
    # TODO 1: standard error = sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n);
    #         detect when the difference is larger than 1.96 standard errors.
    return False

def paired_detects(a, b):
    """True if the PAIRED 95% interval for mean(b) - mean(a) is entirely above 0."""
    # TODO 2: per-item differences b - a (as floats); standard error =
    #         their standard deviation (ddof=1) / sqrt(n); same 1.96 rule.
    return False

def detection_rates(n_items, repeats=400, seed=0):
    rng = np.random.default_rng(seed)
    found_unpaired = found_paired = 0
    for _ in range(repeats):
        difficulty = rng.normal(0.0, 2.0, n_items)      # a fresh benchmark each time
        a = sit_benchmark(ABILITY_A, difficulty, rng)
        b = sit_benchmark(ABILITY_B, difficulty, rng)
        found_unpaired += unpaired_detects(a, b)
        found_paired += paired_detects(a, b)
    return found_unpaired / repeats, found_paired / repeats

print("items   unpaired detects   paired detects")
for n_items in (100, 200, 400, 800, 1600, 3200):
    unpaired, paired = detection_rates(n_items)
    print(f"{n_items:5d}       {unpaired:6.1%}          {paired:6.1%}")

# TODO 3: print the smallest size in the table at which each comparison detects
#         the difference at least 80% of the time (or say that none does).
print("\n(placeholders: fill in the TODOs)")
