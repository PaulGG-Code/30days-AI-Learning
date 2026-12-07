"""
Lesson 91, Exercise 4: Audit the answer key

The lesson's benchmark has a ceiling of 94.2% because 35 of its 600 answer keys
are wrong. A real auditor does not know WHICH keys are wrong. One practical way
to find candidates: items on which several strong models were all marked wrong.
Either the item is very hard, or the key is.

The script runs as it is, but the audit flags nothing.
"""
import numpy as np

# --- The lesson's simulated benchmark ------------------------------------------------
N_ITEMS = 600
rng = np.random.default_rng(91)
difficulty = rng.normal(0.0, 2.0, N_ITEMS)
mislabelled = rng.random(N_ITEMS) < 0.06            # hidden from the auditor
SHARPNESS = 2.0

def chance_correct(ability):
    return 1.0 / (1.0 + np.exp(-SHARPNESS * (ability - difficulty)))

def sit_benchmark(ability, rng):
    """Returns, per item, whether the answer KEY marked this model correct."""
    truly = rng.random(N_ITEMS) < chance_correct(ability)
    lucky = rng.random(N_ITEMS) < 1 / 3
    return np.where(mislabelled, ~truly & lucky, truly)

def reported_score(ability, wrong_key):
    """Long-run reported score when the key is wrong on the items in wrong_key."""
    p = chance_correct(ability)
    return np.where(wrong_key, (1 - p) / 3, p).mean()

# --- Five strong models sit the benchmark ----------------------------------------------
PANEL = [3.0, 3.5, 4.0, 4.5, 5.0]
panel_rng = np.random.default_rng(4)
marks = np.array([sit_benchmark(ability, panel_rng) for ability in PANEL])   # 5 x 600

print("Before the audit:")
for ability in (3.0, 5.0, 9.0):
    print(f"  ability {ability:3.1f}: reported score {reported_score(ability, mislabelled):.1%}")

# --- The audit ---------------------------------------------------------------------------
# TODO 1: flag every item that ALL FIVE panel models were marked wrong on
#         (marks is True where the key marked the model correct).
flagged = np.zeros(N_ITEMS, dtype=bool)

# TODO 2: using the hidden truth (mislabelled), print how many items were flagged,
#         how many of those really have a wrong key (precision), and what share
#         of all wrong keys the audit found (recall).
print(f"\n{int(flagged.sum())} items flagged (placeholder: nothing is flagged yet)")

# TODO 3: a reviewer corrects the key on every flagged item that was really wrong.
#         Build still_wrong = mislabelled & ~flagged, then print the new ceiling
#         and the new reported scores for abilities 3.0 and 5.0.

# TODO 4: repeat with "at least 4 of the 5 models marked wrong". What changes?
