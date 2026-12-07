"""
Lesson 95, Exercise 4: Does a penalty remove the peak?

A widely reproduced follow-up to double descent: the peak at p = n is not a
law of nature. It belongs to the UNREGULARISED fit. Add a penalty on the size
of the weights (ridge regression, the "weight decay" of earlier lessons) and
the peak is said to shrink or vanish.

This file repeats the lesson's experiment (n = 40 training points, p random
features, 20 seeds) and prints the unpenalised curve. Add the penalty, decide
in advance what "the peak is removed" means, and check it.
"""
import numpy as np

# --- The lesson's problem, in compact form ------------------------------------------
N_INPUTS, NOISE, N_TEST, N, N_SEEDS = 5, 0.2, 500, 40, 20
SIZES = [5, 10, 20, 30, 36, 40, 44, 50, 80, 160, 640]


def make_problem(seed):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=N_INPUTS) / np.sqrt(N_INPUTS)
    v = rng.normal(size=N_INPUTS) / np.sqrt(N_INPUTS)
    target = lambda X: np.tanh(2 * X @ w) + 0.5 * np.abs(X @ v)
    X_train = rng.normal(size=(N, N_INPUTS))
    X_test = rng.normal(size=(N_TEST, N_INPUTS))
    y_train = target(X_train) + NOISE * rng.normal(size=N)
    directions = rng.normal(size=(max(SIZES), N_INPUTS)) * 0.5
    shifts = rng.uniform(0, 2 * np.pi, size=max(SIZES))
    features = lambda X: np.cos(X @ directions.T + shifts)
    return features(X_train), y_train, features(X_test), target(X_test)


def fit(F, y, penalty):
    """Least squares with a penalty on the size of the weights (ridge).
    penalty = 0 gives the lesson's minimum-norm fit."""
    if penalty == 0:
        return np.linalg.lstsq(F, y, rcond=None)[0]
    # TODO 1: return the weights that minimise
    #             sum((F @ w - y)**2) + penalty * sum(w**2)
    #         One formula that works for any number of features:
    #             w = F.T @ solve(F @ F.T + penalty * I, y)
    #         where I is the identity matrix with one row per training point
    #         (np.eye(len(y))) and solve is np.linalg.solve.
    return np.linalg.lstsq(F, y, rcond=None)[0]      # placeholder: ignores the penalty


# TODO 2: BEFORE running with a penalty, write here (as comments) what will count
#         as "the peak is removed", and what would count as the penalty doing harm.

# TODO 3: add 0.001, 0.1 and 1.0 to this list.
PENALTIES = [0.0]

problems = [make_problem(seed) for seed in range(N_SEEDS)]
median = {}
for penalty in PENALTIES:
    errors = np.zeros((N_SEEDS, len(SIZES)))
    for s, (F_train, y_train, F_test, y_test) in enumerate(problems):
        for i, p in enumerate(SIZES):
            weights = fit(F_train[:, :p], y_train, penalty)
            errors[s, i] = np.mean((F_test[:, :p] @ weights - y_test) ** 2)
    median[penalty] = np.median(errors, axis=0)

print(f"Median test error over {N_SEEDS} seeds, n = {N} training points")
print("   features p " + "".join(f"   penalty {q:<6}" for q in PENALTIES))
for i, p in enumerate(SIZES):
    mark = "   <-- p = n" if p == N else ""
    print(f"   {p:>10} " + "".join(f"   {median[q][i]:>14.3f}" for q in PENALTIES) + mark)

# TODO 4: for each penalty above 0, print whether it meets your criteria.
print("\nNo criteria checked yet.")
