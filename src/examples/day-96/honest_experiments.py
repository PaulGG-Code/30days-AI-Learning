"""
Lesson 96 Example: Experiments that could prove you wrong

To study experimental method we need a world where the TRUTH is known. So
this file does not train anything. It SIMULATES training runs:

    score of a run = true quality of the recipe
                   + what the seed contributes (the same for every recipe
                     run on that seed: data order, starting weights, split)
                   + leftover noise (different for every run)

Because we set the true quality ourselves, we can see when a method of
comparison gets the right answer and when it is fooled.

  1. the noise: ten runs of the same recipe
  2. a real +0.4 improvement: an unpaired comparison misses it, a paired one finds it
  3. a bootstrap confidence interval, built from scratch
  4. how many seeds? (power), and how often the 2-standard-error rule cries wolf
  5. twenty variants with NO real difference: the best one "wins", then fails on fresh seeds
  6. an ablation of a two-part recipe whose parts interact
"""
import numpy as np

SEED_SD, NOISE_SD = 1.0, 0.3        # spread from the seed, and leftover spread per run
BASELINE = 70.0                     # true quality of the baseline recipe (think: accuracy, %)


def run(true_quality, seed, recipe_id=0):
    """One simulated training run. Same seed -> same seed contribution."""
    seed_part = np.random.default_rng(1000 + seed).normal(0, SEED_SD)
    leftover = np.random.default_rng([recipe_id, seed]).normal(0, NOISE_SD)
    return true_quality + seed_part + leftover


def runs(true_quality, seeds, recipe_id=0):
    return np.array([run(true_quality, s, recipe_id) for s in seeds])


def mean_and_error(values):
    """Mean, and its standard error: spread / sqrt(number of values)."""
    return values.mean(), values.std(ddof=1) / np.sqrt(len(values))


def row(label, values):
    return f"   {label:<11}" + "".join(f"{v:7.2f}" for v in values)


# --- 1. The noise ---------------------------------------------------------------------
ten = runs(BASELINE, range(10))
print("1. The same recipe, ten seeds")
print(row("baseline", ten))
print(f"   mean {ten.mean():.2f}, standard deviation {ten.std(ddof=1):.2f}: "
      f"two single runs can easily differ by {ten.max() - ten.min():.1f}")

# --- 2. A real improvement of +0.4: unpaired against paired -----------------------------
# Hypothesis, written first: "the new warm-up raises the score by at least 0.3".
NEW = BASELINE + 0.4                # the truth, which the experimenter cannot see
seeds = range(8)
base = runs(BASELINE, seeds, recipe_id=0)
new_other_seeds = runs(NEW, range(8, 16), recipe_id=1)      # unpaired: different seeds
new_same_seeds = runs(NEW, seeds, recipe_id=1)              # paired: the same seeds

print("\n2. A recipe that really is 0.4 better, eight runs each")
print(row("baseline", base) + "   (seeds 0-7)")
print(row("new", new_other_seeds) + "   (seeds 8-15)")
gap = new_other_seeds.mean() - base.mean()
gap_error = np.sqrt(base.var(ddof=1) / 8 + new_other_seeds.var(ddof=1) / 8)
print(f"   UNPAIRED: difference of the two means {gap:+.2f}, standard error {gap_error:.2f}"
      f" ({gap / gap_error:.1f} standard errors)")

differences = new_same_seeds - base                         # one difference per seed
print(row("new", new_same_seeds) + "   (seeds 0-7 again)")
print(row("difference", differences))
paired, paired_error = mean_and_error(differences)
print(f"   PAIRED:   mean of the differences    {paired:+.2f}, standard error {paired_error:.2f}"
      f" ({paired / paired_error:.1f} standard errors)")

# --- 3. The bootstrap: a confidence interval by resampling ------------------------------
def bootstrap_interval(values, n_resamples=10000, seed=0):
    """95% interval for the mean of `values`. Draw len(values) of them at random
    WITH replacement, take the mean, repeat; report the middle 95% of those means."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(values), size=(n_resamples, len(values)))
    means = values[picks].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


low, high = bootstrap_interval(differences)
print("\n3. Bootstrap 95% confidence interval for the improvement")
print(f"   paired differences (8 seeds): {paired:+.2f}, interval [{low:+.2f}, {high:+.2f}]"
      f" -> {'excludes' if low > 0 or high < 0 else 'includes'} zero")
rng = np.random.default_rng(1)
many = 0.1 + NOISE_SD * np.sqrt(2) * rng.normal(size=1000)   # 1000 paired differences, true gain 0.1
low, high = bootstrap_interval(many)
print(f"   a true gain of 0.1, 1000 seeds:  {many.mean():+.2f}, interval [{low:+.2f}, {high:+.2f}]"
      f" -> {'excludes' if low > 0 or high < 0 else 'includes'} zero. Whether 0.1 matters is not a statistical question.")

# --- 4. Power: how many seeds, and how often is the rule fooled? -------------------------
def detection_rate(true_gain, n_seeds, paired, n_experiments=4000, seed=2):
    """Share of simulated experiments in which gain > 2 standard errors."""
    rng = np.random.default_rng(seed)
    shape = (n_experiments, n_seeds)
    seed_a, seed_b = rng.normal(0, SEED_SD, shape), rng.normal(0, SEED_SD, shape)
    a = seed_a + rng.normal(0, NOISE_SD, shape)
    b = true_gain + (seed_a if paired else seed_b) + rng.normal(0, NOISE_SD, shape)
    if paired:
        d = b - a
        gain, error = d.mean(axis=1), d.std(axis=1, ddof=1) / np.sqrt(n_seeds)
    else:
        gain = b.mean(axis=1) - a.mean(axis=1)
        error = np.sqrt(a.var(axis=1, ddof=1) / n_seeds + b.var(axis=1, ddof=1) / n_seeds)
    return np.mean(gain > 2 * error)


print("\n4. Out of 4000 simulated experiments, how often does 'gain > 2 standard errors' fire?")
print("   seeds    real +0.4, unpaired   real +0.4, paired   NO real gain, paired (false alarm)")
for n in (3, 5, 8, 20, 50):
    print(f"   {n:>5}    {detection_rate(0.4, n, False):>18.0%}   {detection_rate(0.4, n, True):>17.0%}"
          f"   {detection_rate(0.0, n, True):>19.1%}")

# --- 5. The garden of forking paths: twenty variants, none of them better ---------------
# (These seeds were picked to show an unlucky search. The last two lines of this
#  section say how often a search is unlucky, whatever the seeds.)
search_seeds, fresh_seeds = range(80, 85), range(85, 90)
base5 = runs(BASELINE, search_seeds)
results = []
for variant in range(1, 21):                      # every variant has the baseline's true quality
    d = runs(BASELINE, search_seeds, recipe_id=variant) - base5
    results.append((d.mean() / (d.std(ddof=1) / np.sqrt(5)), d.mean(), variant))
results.sort(reverse=True)
print("\n5. Twenty variants with NO real difference, five paired seeds each. The top three:")
for strength, gain, variant in results[:3]:
    print(f"   variant {variant:>2}: {gain:+.2f} ({strength:.1f} standard errors)")
print(f"   variants that scored above the baseline: {sum(r[1] > 0 for r in results)} of 20"
      " (they all share the same five baseline runs)")
best = results[0][2]
d = runs(BASELINE, fresh_seeds, recipe_id=best) - runs(BASELINE, fresh_seeds)
print(f"   variant {best} again, on five FRESH seeds: {d.mean():+.2f} "
      f"({d.mean() / (d.std(ddof=1) / np.sqrt(5)):.1f} standard errors)")

# How often does this happen, and what bar would make it rare? 4000 simulated searches.
rng = np.random.default_rng(3)
base_noise = rng.normal(0, NOISE_SD, (4000, 1, 5))               # the shared baseline runs
d = rng.normal(0, NOISE_SD, (4000, 20, 5)) - base_noise          # 20 variants x 5 paired seeds
strength = d.mean(axis=2) / (d.std(axis=2, ddof=1) / np.sqrt(5))
best_strength = strength.max(axis=1)                              # the winner of each search
print(f"   searches whose best variant clears 2 standard errors: {np.mean(best_strength > 2):.0%}")
print(f"   bar the best of 20 must clear to be wrong only 5% of the time: "
      f"{np.percentile(best_strength, 95):.1f} standard errors")

# --- 6. An ablation where the parts interact ---------------------------------------------
# True qualities: warm-up alone +0.2, a higher learning rate alone -1.0, both together +2.0.
TRUE = {(0, 0): 70.0, (1, 0): 70.2, (0, 1): 69.0, (1, 1): 72.0}
cell = {key: runs(q, range(8), recipe_id=30 + i).mean() for i, (key, q) in enumerate(TRUE.items())}
print("\n6. A recipe with two parts, every combination measured on the same eight seeds")
print("                       learning rate as before   higher learning rate")
print(f"   no warm-up          {cell[0, 0]:>23.2f}   {cell[0, 1]:>20.2f}")
print(f"   warm-up             {cell[1, 0]:>23.2f}   {cell[1, 1]:>20.2f}")
full, plain = cell[1, 1], cell[0, 0]
print(f"   full recipe against baseline:           {full - plain:+.2f}")
print(f"   ablation, remove warm-up from full:     {cell[0, 1] - full:+.2f}")
print(f"   ablation, remove higher rate from full: {cell[1, 0] - full:+.2f}"
      f"   (the two losses add up to {abs(cell[0, 1] - full) + abs(cell[1, 0] - full):.2f}, not {full - plain:.2f})")
print(f"   add warm-up alone to baseline:          {cell[1, 0] - plain:+.2f}")
print(f"   add higher rate alone to baseline:      {cell[0, 1] - plain:+.2f}")
print(f"   interaction (full - both singles + baseline): {full - cell[1, 0] - cell[0, 1] + plain:+.2f}")
