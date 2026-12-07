"""
Lesson 46 Example: A miniature diffusion model on 2-D points

Image generators work on millions of pixel values. The idea is the same for
points with two coordinates, where we can plot every stage:

  1. FORWARD   destroy the data by adding a little noise, 100 times over
  2. TRAIN     teach a small neural network to predict the noise that was added
  3. REVERSE   start from pure noise and remove the predicted noise step by step
  4. CHECK     measure how close the generated points are to real ones

The data: 2,000 points shaped like two crescent moons.
Runs in the browser with numpy, scikit-learn and matplotlib.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.metrics import pairwise_distances
from sklearn.neural_network import MLPRegressor

rng = np.random.default_rng(0)

# --- The data ------------------------------------------------------------------
data, _ = make_moons(n_samples=2000, noise=0.05, random_state=0)
centre, spread = data.mean(axis=0), data.std(axis=0)
data = (data - centre) / spread          # mean 0 and standard deviation 1 per axis

# --- 1. The forward process: a schedule of noise --------------------------------
T = 100                                   # number of noising steps
# betas[t] = how much noise step t adds. Tiny at first, larger later.
betas = np.geomspace(0.0005, 0.3, T)
# kept[t] = share of the original signal (as variance) left after steps 0..t.
kept = np.cumprod(1 - betas)


def add_noise(points, t):
    """Jump straight to step t: shrink the points and add Gaussian noise.

    Returns the noisy points and the noise that was used (the training target).
    """
    noise = rng.standard_normal(points.shape)
    k = kept[t].reshape(-1, 1)            # works for one t or one t per point
    return np.sqrt(k) * points + np.sqrt(1 - k) * noise, noise


print("1. FORWARD: how much of the original picture survives")
print("   step   signal kept   noise level")
for t in [0, 24, 49, 74, 99]:
    print(f"   {t + 1:>4}   {np.sqrt(kept[t]):>11.2f}   {np.sqrt(1 - kept[t]):>11.2f}")
final, _ = add_noise(data, np.full(len(data), T - 1))
print(f"   After step {T} the points have mean {final.mean():+.2f} and standard "
      f"deviation {final.std():.2f}:")
print("   indistinguishable from plain Gaussian noise. The moons are gone.")

fig, axes = plt.subplots(1, 5, figsize=(13, 2.9))
for ax, t in zip(axes, [None, 24, 49, 74, 99]):
    shown = data if t is None else add_noise(data, np.full(len(data), t))[0]
    ax.scatter(shown[:, 0], shown[:, 1], s=2, color="tab:blue")
    ax.set_title("real data" if t is None else f"after step {t + 1}")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("Forward process: data dissolves into noise")
plt.tight_layout()
plt.show()


# --- 2. Training: learn to predict the noise -------------------------------------
def features(points, t):
    """What the network sees: the noisy point (x, y) and the step, scaled to 0..1."""
    return np.column_stack([points, np.asarray(t) / T])


net = MLPRegressor(hidden_layer_sizes=(48, 48), batch_size=100,
                   learning_rate_init=0.01, random_state=0)
test_t = rng.integers(0, T, size=len(data))            # a fixed quiz for the network
test_points, test_noise = add_noise(data, test_t)

print("\n2. TRAINING: mean squared error of the predicted noise on a fixed quiz")
print("   (always answering 'no noise' would score about 1.00)")
EPOCHS = 160
for epoch in range(1, EPOCHS + 1):
    t = rng.integers(0, T, size=len(data))             # a random step for every point
    noisy, noise = add_noise(data, t)                  # fresh noise every epoch
    net.partial_fit(features(noisy, t), noise)         # one pass of gradient descent
    if epoch in (1, 10, 50, EPOCHS):
        error = np.mean((net.predict(features(test_points, test_t)) - test_noise) ** 2)
        print(f"   after epoch {epoch:>3}: {error:.2f}")

# --- 3. The reverse process: generate from pure noise ---------------------------
N = 500
x = rng.standard_normal((N, 2))                        # start: nothing but noise
snapshots = {T: x.copy()}
for t in range(T - 1, -1, -1):                         # t = 99, 98, ..., 0
    predicted_noise = net.predict(features(x, np.full(N, t)))
    # Remove this step's share of the predicted noise and undo the shrinking.
    x = (x - betas[t] / np.sqrt(1 - kept[t]) * predicted_noise) / np.sqrt(1 - betas[t])
    if t > 0:
        # Put a little fresh noise back in (less than was removed), as the
        # method prescribes; the last step adds none.
        variance = betas[t] * (1 - kept[t - 1]) / (1 - kept[t])
        x = x + np.sqrt(variance) * rng.standard_normal((N, 2))
    if t in (60, 30, 10, 0):
        snapshots[t] = x.copy()
generated = x


# --- 4. Check: are the generated points where real points are? -------------------
def mean_gap(points, targets):
    """Average distance from each point to its nearest neighbour in targets."""
    return pairwise_distances(points, targets).min(axis=1).mean()


fresh, _ = make_moons(n_samples=N, noise=0.05, random_state=1)   # new real points
fresh = (fresh - centre) / spread
noise_only = rng.standard_normal((N, 2))

print("\n3. CHECK: average distance to the nearest real training point")
print(f"   fresh real points   {mean_gap(fresh, data):.3f}   (the best we could hope for)")
print(f"   generated points    {mean_gap(generated, data):.3f}")
print(f"   pure noise          {mean_gap(noise_only, data):.3f}   (what we started from)")
far = np.mean(pairwise_distances(generated, data).min(axis=1) > 0.15)
print(f"   generated points more than 0.15 from any real point: {far:.1%}")
print("   Coverage, the other way round: distance from each real point to the")
print(f"   nearest generated point {mean_gap(data, generated):.3f}, "
      f"to the nearest fresh real point {mean_gap(data, fresh):.3f}")

fig, axes = plt.subplots(1, 5, figsize=(13, 2.9))
for ax, t in zip(axes, [T, 60, 30, 10, 0]):
    if t == 0:
        ax.scatter(data[:, 0], data[:, 1], s=2, color="lightgray", label="real")
    ax.scatter(snapshots[t][:, 0], snapshots[t][:, 1], s=2, color="tab:orange",
               label="generated")
    ax.set_title("pure noise" if t == T else f"{t} steps to go" if t else "finished")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_xticks([])
    ax.set_yticks([])
axes[-1].legend(loc="upper right", markerscale=4, fontsize=7)
fig.suptitle("Reverse process: noise is turned into data, one step at a time")
plt.tight_layout()
plt.show()
