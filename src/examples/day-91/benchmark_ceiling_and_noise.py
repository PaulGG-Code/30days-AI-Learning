"""
Lesson 91 Example: What a benchmark score can and cannot tell you

We SIMULATE a benchmark so that we know the truth and can compare it with what
the score reports. Nothing here is a real model or a real test set.

  1. An item-response model: 600 questions with different difficulties, models
     with different abilities, and an answer key that is wrong on some items.
     The score flattens BELOW 100% however able the model becomes.
  2. A score is an estimate: the 95% interval for different test-set sizes.
  3. Two models on the SAME questions: an unpaired comparison cannot see the
     difference, a paired one can.
  4. A grader that makes mistakes squeezes every score towards the middle.
  5. Tasks with many steps: per-step reliability compounds as p ** n, and what
     changes when the steps are not independent.
"""
import numpy as np
import matplotlib.pyplot as plt

# --- 1. A simulated benchmark -------------------------------------------------------
N_ITEMS = 600
rng = np.random.default_rng(91)
difficulty = rng.normal(0.0, 2.0, N_ITEMS)          # one number per question
mislabelled = rng.random(N_ITEMS) < 0.06            # the answer key is wrong here
SHARPNESS = 2.0                                     # how steeply an item separates models
ceiling = 1.0 - mislabelled.mean()

def chance_correct(ability):
    """Item-response model: the chance of a truly correct answer on each item.
    Ability far above the difficulty -> near 1. Far below -> near 0."""
    return 1.0 / (1.0 + np.exp(-SHARPNESS * (ability - difficulty)))

def sit_benchmark(ability, rng):
    """One model answers every item once. Returns two arrays of True/False:
    whether each answer was truly correct, and whether the KEY marked it correct."""
    truly = rng.random(N_ITEMS) < chance_correct(ability)
    # Four options per question. On a mislabelled item the key points at a wrong
    # option: a correct answer is marked wrong, and a wrong answer happens to
    # match the wrong key one time in three.
    lucky = rng.random(N_ITEMS) < 1 / 3
    marked = np.where(mislabelled, ~truly & lucky, truly)
    return truly, marked

def expected_scores(ability):
    """Long-run averages (no sampling noise): true accuracy and reported score."""
    p = chance_correct(ability)
    reported = np.where(mislabelled, (1 - p) / 3, p)
    return p.mean(), reported.mean()

print("PART 1. The score curve flattens below 100%")
print(f"  {N_ITEMS} items, {mislabelled.sum()} with a wrong answer key "
      f"-> the highest score a perfect model can get is {ceiling:.1%}")
print("  ability   true accuracy   reported score   items still undecided")
abilities = np.arange(-2, 8)
curve = []
for a in abilities:
    true_acc, reported = expected_scores(a)
    # "Undecided": the model's chance on the item is between 5% and 95%, so the
    # item can still tell this model apart from a slightly better or worse one.
    p = chance_correct(a)
    undecided = int(((p > 0.05) & (p < 0.95) & ~mislabelled).sum())
    curve.append((true_acc, reported))
    print(f"   {a:5d}      {true_acc:6.1%}          {reported:6.1%}            {undecided:4d}")
curve = np.array(curve)

# --- 2. A score is an estimate ------------------------------------------------------
print("\nPART 2. The same model, test sets of different sizes (ability 1.0)")
_, marked = sit_benchmark(1.0, np.random.default_rng(1))
for n in (50, 200, 600):
    score = marked[:n].mean()
    # Standard error of a share: sqrt(p * (1 - p) / n). 95% is about +-1.96 of them.
    half = 1.96 * np.sqrt(score * (1 - score) / n)
    print(f"  first {n:3d} items: score {score:.1%}, 95% interval {score - half:.1%} to {score + half:.1%}"
          f"  (+-{half:.1%})")

# --- 3. Comparing two models: unpaired and paired -----------------------------------
def compare(a_marked, b_marked):
    """Difference B - A with a 95% half-width, computed two ways."""
    n = len(a_marked)
    pa, pb = a_marked.mean(), b_marked.mean()
    diff = pb - pa
    # Unpaired: pretend the two scores came from two different test sets.
    half_unpaired = 1.96 * np.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
    # Paired: one number per item (+1 B only, -1 A only, 0 both the same).
    per_item = b_marked.astype(float) - a_marked.astype(float)
    half_paired = 1.96 * per_item.std(ddof=1) / np.sqrt(n)
    return diff, half_unpaired, half_paired

print("\nPART 3. Model A (ability 1.0) against model B (ability 1.3), same 600 items")
rng3 = np.random.default_rng(5)
_, a_marked = sit_benchmark(1.0, rng3)
_, b_marked = sit_benchmark(1.3, rng3)
diff, half_u, half_p = compare(a_marked, b_marked)
both = int((a_marked & b_marked).sum())
neither = int((~a_marked & ~b_marked).sum())
only_a = int((a_marked & ~b_marked).sum())
only_b = int((b_marked & ~a_marked).sum())
print(f"  the truth (long-run reported scores): A {expected_scores(1.0)[1]:.1%}, "
      f"B {expected_scores(1.3)[1]:.1%}")
print(f"  this run: A scores {a_marked.mean():.1%}, B scores {b_marked.mean():.1%}, difference {diff:+.1%}")
print(f"  both right {both}, both wrong {neither}, only A right {only_a}, only B right {only_b}")
print(f"  unpaired 95% interval: {diff - half_u:+.1%} to {diff + half_u:+.1%}"
      f"   -> {'includes 0' if abs(diff) < half_u else 'excludes 0'}")
print(f"  paired   95% interval: {diff - half_p:+.1%} to {diff + half_p:+.1%}"
      f"   -> {'includes 0' if abs(diff) < half_p else 'excludes 0'}")

# One run could be luck. Repeat the whole experiment and count detections.
REPEATS = 2000
rng_rep = np.random.default_rng(33)
found_u = found_p = false_alarm = 0
for _ in range(REPEATS):
    _, a = sit_benchmark(1.0, rng_rep)
    _, b = sit_benchmark(1.3, rng_rep)
    d, hu, hp = compare(a, b)
    found_u += d > hu
    found_p += d > hp
    _, twin = sit_benchmark(1.0, rng_rep)            # a second run of model A itself
    d0, _, hp0 = compare(a, twin)
    false_alarm += abs(d0) > hp0
print(f"  over {REPEATS} repeats: unpaired detects B's lead in {found_u / REPEATS:.0%},"
      f" paired in {found_p / REPEATS:.0%}")
print(f"  paired test on two runs of the SAME model: 'difference' declared in "
      f"{false_alarm / REPEATS:.0%} (5% expected)")

# --- 4. A grader with its own error rate --------------------------------------------
print("\nPART 4. A model-graded benchmark: the grader passes 10% of wrong answers")
print("        and fails 4% of right ones")
PASS_WRONG, FAIL_RIGHT = 0.10, 0.04
for true_acc in (0.50, 0.80, 0.90, 0.99):
    reported = true_acc * (1 - FAIL_RIGHT) + (1 - true_acc) * PASS_WRONG
    # If the two error rates are known (measured against people), undo them:
    corrected = (reported - PASS_WRONG) / (1 - FAIL_RIGHT - PASS_WRONG)
    print(f"  true accuracy {true_acc:.0%} -> reported {reported:.1%}"
          f"   corrected with known error rates: {corrected:.0%}")

# --- 5. Many-step tasks -------------------------------------------------------------
print("\nPART 5. A task succeeds only if every step does: success = p ** n")
lengths = [1, 5, 10, 20, 50, 100]
print("  per-step p   " + "".join(f"{n:>4d} steps" for n in lengths) + "   50% horizon")
for p in (0.90, 0.95, 0.99, 0.999):
    horizon = np.log(0.5) / np.log(p)               # the n at which p ** n = 0.5
    print(f"    {p:5.3f}     " + "".join(f"{p ** n:9.1%} " for n in lengths) + f"   {horizon:5.0f} steps")

def run_tasks(n_steps, rng, n_tasks=4000, p_step=0.95, repair=0.0, spread=False):
    """Simulate agents working through tasks. Returns the share finished correctly.
    repair: chance that a failed step is noticed and redone correctly.
    spread: per-step reliability differs from task to task (same average)."""
    p = np.full(n_tasks, p_step)
    if spread:                                      # half easy tasks, half hard ones
        p = np.where(rng.random(n_tasks) < 0.5, 0.995, 0.905)
    ok = rng.random((n_tasks, n_steps)) < p[:, None]
    fixed = rng.random((n_tasks, n_steps)) < repair
    return (ok | fixed).all(axis=1).mean()

print("\n  Simulated agents, average per-step reliability 0.95 in every row:")
print("  steps   formula p**n   independent   notices+repairs half   tasks differ")
rng5 = np.random.default_rng(5)
sim = []
for n in (5, 10, 20, 50):
    row = (0.95 ** n, run_tasks(n, rng5), run_tasks(n, rng5, repair=0.5),
           run_tasks(n, rng5, spread=True))
    sim.append(row)
    print(f"  {n:5d}     {row[0]:6.1%}        {row[1]:6.1%}          {row[2]:6.1%}"
          f"            {row[3]:6.1%}")

# --- Figures ------------------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
left.plot(abilities, curve[:, 0], "o-", label="true accuracy")
left.plot(abilities, curve[:, 1], "s-", label="reported score")
left.axhline(ceiling, linestyle="--", color="gray", label=f"ceiling {ceiling:.1%}")
left.set_xlabel("model ability")
left.set_ylabel("share of items")
left.set_title("A benchmark saturates below 100%")
left.legend()
steps = np.arange(1, 101)
for p in (0.90, 0.95, 0.99, 0.999):
    right.plot(steps, p ** steps, label=f"p = {p}")
right.axhline(0.5, linestyle=":", color="gray")
right.set_xlabel("steps in the task")
right.set_ylabel("chance the whole task succeeds")
right.set_title("Per-step reliability compounds")
right.legend()
plt.tight_layout()
plt.show()
