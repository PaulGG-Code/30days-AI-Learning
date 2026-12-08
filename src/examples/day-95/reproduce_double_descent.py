"""
Lesson 95 Example: Reproducing a published result at toy scale: double descent

THE CLAIM (Belkin, Hsu, Ma and Mandal, 2019, who named it "double descent"):
as a model gets more adjustable numbers, its test error first follows the
familiar U shape, then PEAKS where the model is just big enough to fit the
training data exactly, and then FALLS AGAIN as the model grows further.

THE SMALLEST EXPERIMENT THAT COULD SHOW IT: random features plus least squares.
  - 40 noisy training points from a hidden function of 5 inputs
  - p random cosine features of the inputs (fixed, never trained)
  - fit the p output weights by least squares; when many weight vectors fit
    equally well, take the one with the smallest length ("minimum norm")
  - measure the error on 300 fresh points, for p from 2 to 640

WHAT WILL COUNT AS "REPRODUCED" was written down before the first run:
  A. training error reaches zero at p = n and stays there
  B. test error is highest at p = n, at least 10 times its best earlier value
  C. past the peak, test error falls every time p grows
  D. the peak follows n: at n = 20 it sits at p = 20, at n = 80 at p = 80
  E. the largest model ends clearly below the best small model (the paper
     says "typically"; clearly = by at least a fifth)
"""
import numpy as np
import matplotlib.pyplot as plt

N_INPUTS, NOISE, N_TEST, N_SEEDS = 5, 0.2, 300, 20


def make_problem(seed, n_train, n_features, bandwidth):
    """One random problem: data, hidden target, and a bank of random features."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=N_INPUTS) / np.sqrt(N_INPUTS)
    v = rng.normal(size=N_INPUTS) / np.sqrt(N_INPUTS)

    def target(X):                                   # the function to be learned
        return np.tanh(2 * X @ w) + 0.5 * np.abs(X @ v)

    X_train = rng.normal(size=(n_train, N_INPUTS))
    X_test = rng.normal(size=(N_TEST, N_INPUTS))
    y_train = target(X_train) + NOISE * rng.normal(size=n_train)   # noisy labels
    y_test = target(X_test)                                        # clean truth
    # Random Fourier features: cos(direction . x + shift). Fixed, not trained.
    directions = rng.normal(size=(n_features, N_INPUTS)) * bandwidth
    shifts = rng.uniform(0, 2 * np.pi, size=n_features)
    F_train = np.cos(X_train @ directions.T + shifts)
    F_test = np.cos(X_test @ directions.T + shifts)
    return X_train, y_train, X_test, y_test, F_train, F_test


def fit_min_norm(F, y):
    """Least squares. With more features than rows, lstsq returns the
    solution of smallest length among all that fit the rows exactly."""
    return np.linalg.lstsq(F, y, rcond=None)[0]


def error_curve(seed, n_train, sizes, bandwidth=0.5):
    """Train and test error for the first p features, for each p in sizes."""
    _, y_train, _, y_test, F_train, F_test = make_problem(seed, n_train, max(sizes), bandwidth)
    train, test = [], []
    for p in sizes:
        weights = fit_min_norm(F_train[:, :p], y_train)
        train.append(np.mean((F_train[:, :p] @ weights - y_train) ** 2))
        test.append(np.mean((F_test[:, :p] @ weights - y_test) ** 2))
    return np.array(train), np.array(test)


def sizes_for(n):
    """Model sizes to try: a few small ones, a dense cluster around p = n, then far beyond."""
    multiples = (0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2, 3, 4, 8, 16)
    return sorted(set([2, 5] + [int(round(n * m)) for m in multiples]))


# --- 1. Baselines first: what does "no cleverness" score? --------------------------
N = 40
base_mean, base_linear = [], []
for seed in range(N_SEEDS):
    X_train, y_train, X_test, y_test, _, _ = make_problem(seed, N, 2, 0.5)
    base_mean.append(np.mean((y_train.mean() - y_test) ** 2))
    A = np.column_stack([X_train, np.ones(N)])                 # raw inputs + constant
    coef = fit_min_norm(A, y_train)
    base_linear.append(np.mean((np.column_stack([X_test, np.ones(N_TEST)]) @ coef - y_test) ** 2))
print("1. Baselines (test error = mean squared error, median of 20 seeds)")
print(f"   always predict the training mean      {np.median(base_mean):.3f}")
print(f"   straight-line fit on the 5 raw inputs {np.median(base_linear):.3f}")

# --- 2. The experiment: 20 seeds, 15 model sizes -----------------------------------
sizes = sizes_for(N)
curves = [error_curve(seed, N, sizes) for seed in range(N_SEEDS)]
train = np.array([c[0] for c in curves])            # shape (seeds, sizes)
test = np.array([c[1] for c in curves])
median, mean = np.median(test, axis=0), test.mean(axis=0)
print(f"\n2. Test error against number of features p, with n = {N} training points")
print("   features p   train error   test: median of 20   mean of 20    seed 0    seed 1")
for i, p in enumerate(sizes):
    mark = "   <-- p = n" if p == N else ""
    print(f"   {p:>10}   {np.median(train[:, i]):>11.3f}   {median[i]:>18.3f}   {mean[i]:>10.3g}"
          f"   {test[0, i]:>7.3g}   {test[1, i]:>7.3g}{mark}")

# --- 3. What one seed would have shown ---------------------------------------------
at_n = sizes.index(N)
peak_sizes = [sizes[i] for i in test.argmax(axis=1)]
print("\n3. One seed at a time")
print(f"   seeds whose highest test error is at p = n: {peak_sizes.count(N)} of {N_SEEDS}")
print(f"   height of that peak across seeds: lowest {test[:, at_n].min():.3g}, "
      f"median {median[at_n]:.3g}, highest {test[:, at_n].max():.3g}")
small = [i for i, p in enumerate(sizes) if p < N]
large_wins = int(np.sum(test[:, -1] < test[:, small].min(axis=1)))
print(f"   seeds where the largest model beats that seed's best small model: {large_wins} of {N_SEEDS}")

# --- 4. Does the peak follow n? (10 seeds each, to save time) ----------------------
print("\n4. Change the number of training points: where is the peak now?")
peaks = {N: sizes[int(median.argmax())]}
for n in (20, 80):
    s = [p for p in sizes_for(n) if p <= 4 * n]
    t = np.median([error_curve(seed, n, s)[1] for seed in range(10)], axis=0)
    peaks[n] = s[int(t.argmax())]
    print(f"   n = {n}: median test error is highest at p = {peaks[n]} ({t.max():.3g})")

# --- 5. The verdict, criterion by criterion ----------------------------------------
best_small = median[small].min()
after = median[at_n:]
print("\n5. Checked against what we wrote down in advance")
print(f"   A. train error zero from p = n on:        {'yes' if train[:, at_n:].max() < 1e-9 else 'NO'}")
print(f"   B. peak at p = n, 10x best small model:   "
      f"{'yes' if peaks[N] == N and median[at_n] > 10 * best_small else 'NO'}"
      f" (peak {median[at_n]:.3g} against {best_small:.3f})")
print(f"   C. falls every step past the peak:        {'yes' if np.all(np.diff(after) < 0) else 'NO'}")
print(f"   D. peak follows n:                        "
      f"{'yes' if all(peaks[n] == n for n in peaks) else 'NO'}")
print(f"   E. largest model clearly below best small: "
      f"{'yes' if median[-1] < 0.8 * best_small else 'NO'}"
      f" ({median[-1]:.3f} against {best_small:.3f})")

# --- 6. A detail the claim is sensitive to: the width of the random features -------
print("\n6. Criterion E again, for three feature bandwidths (median of 20 seeds)")
print("   bandwidth   best small model   largest model (p = 640)")
for bandwidth in (0.3, 0.5, 0.7):
    if bandwidth == 0.5:                             # already computed above
        best, largest = best_small, median[-1]
    else:
        t = np.median([error_curve(seed, N, [10, 20, 30, 640], bandwidth)[1]
                       for seed in range(N_SEEDS)], axis=0)
        best, largest = t[:3].min(), t[3]
    print(f"   {bandwidth:>9}   {best:>16.3f}   {largest:>13.3f}")

# --- 7. The figure the paper is known for ------------------------------------------
plt.figure(figsize=(8, 4.5))
for row in test:
    plt.plot(sizes, row, color="lightgray", linewidth=0.8)
plt.plot(sizes, median, color="tab:red", marker="o", label="median of 20 seeds")
plt.plot(sizes, np.median(train, axis=0) + 1e-4, color="tab:blue", linestyle="--", label="training error")
plt.axvline(N, color="black", linestyle=":", label="p = n (fits the training data exactly)")
plt.xscale("log"); plt.yscale("log")
plt.xlabel("number of random features p"); plt.ylabel("mean squared error")
plt.title("Double descent, reproduced at toy scale (gray = single seeds)")
plt.legend(); plt.tight_layout(); plt.show()
