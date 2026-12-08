"""
Lesson 95, Exercise 3: Reproduce "more data can hurt"

The lesson reproduced double descent by growing the MODEL while the training
set stayed at 40 points. A companion claim (Nakkiran and colleagues, 2019)
turns it round: keep the model fixed and grow the TRAINING SET. Near the
point where the number of training points equals the number of features,
adding data is said to make the model WORSE before it makes it better.

Your job is to reproduce that at toy scale, the way the lesson did:
decide what counts as "reproduced", build the experiment, run several seeds.

The script runs as it is, but the fit is a placeholder (all weights zero),
it uses one seed, and nothing is checked.
"""
import numpy as np

# --- The lesson's problem, in compact form ------------------------------------------
N_INPUTS, NOISE, N_TEST, P = 5, 0.2, 300, 40        # P = 40 features, fixed throughout


def make_problem(seed, n_train):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=N_INPUTS) / np.sqrt(N_INPUTS)
    v = rng.normal(size=N_INPUTS) / np.sqrt(N_INPUTS)
    target = lambda X: np.tanh(2 * X @ w) + 0.5 * np.abs(X @ v)
    X_train = rng.normal(size=(n_train, N_INPUTS))
    X_test = rng.normal(size=(N_TEST, N_INPUTS))
    y_train = target(X_train) + NOISE * rng.normal(size=n_train)
    directions = rng.normal(size=(P, N_INPUTS)) * 0.5
    shifts = rng.uniform(0, 2 * np.pi, size=P)
    features = lambda X: np.cos(X @ directions.T + shifts)
    return features(X_train), y_train, features(X_test), target(X_test)


def test_error(seed, n_train):
    F_train, y_train, F_test, y_test = make_problem(seed, n_train)
    # TODO 1: fit the 40 weights by minimum-norm least squares, as the lesson did:
    #         np.linalg.lstsq(F_train, y_train, rcond=None)[0]
    weights = np.zeros(P)                            # placeholder: predicts 0 everywhere
    return np.mean((F_test @ weights - y_test) ** 2)


# TODO 2: BEFORE you run anything real, write here (as comments) what will count
#         as "reproduced". Name the measurement and the sizes, for example:
#         where the peak must be, how high compared with n = 20, and what the
#         error at n = 160 must be compared with n = 20.

# TODO 3: this grid has no points near n = 40. Add 36, 40 and 44.
train_sizes = [10, 20, 30, 50, 60, 80, 160]

# TODO 4: one seed proves little. Compute the error for 20 seeds (a table with
#         one row per seed) and report the MEDIAN across seeds for each size,
#         with seed 0 beside it.
errors = np.array([test_error(0, n) for n in train_sizes])

print(f"Model fixed at {P} features. Test error as the TRAINING SET grows:")
print("   training points   seed 0 only (placeholder fit)")
for n, e in zip(train_sizes, errors):
    print(f"   {n:>15}   {e:.3f}")

# TODO 5: print a yes/NO line for each of your criteria, and count in how many
#         of the 20 seeds going from 20 to 40 training points made things worse.
print("\nNo criteria checked yet.")
