"""
Lesson 46, Exercise 3: Write the sampler

Everything up to and including training is done for you: the two-moons data,
the noise schedule, and a small network trained to predict the added noise.
Your job is the reverse process that turns pure noise into new points.

The script runs as it is, but the "generated" points are just the starting
noise, so the distance it prints is large (above 0.25) and the plot is a blob.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.metrics import pairwise_distances
from sklearn.neural_network import MLPRegressor

rng = np.random.default_rng(0)

# --- Data and noise schedule (as in the lesson) ---------------------------------
data, _ = make_moons(n_samples=2000, noise=0.05, random_state=0)
data = (data - data.mean(axis=0)) / data.std(axis=0)

T = 100
betas = np.geomspace(0.0005, 0.3, T)      # noise added at each step
kept = np.cumprod(1 - betas)              # share of the signal left after step t


def add_noise(points, t):
    """Jump to step t. Returns the noisy points and the noise that was added."""
    noise = rng.standard_normal(points.shape)
    k = kept[t].reshape(-1, 1)
    return np.sqrt(k) * points + np.sqrt(1 - k) * noise, noise


def features(points, t):
    """The network's input: the noisy point and the step scaled to 0..1."""
    return np.column_stack([points, np.asarray(t) / T])


# --- Training (as in the lesson) -------------------------------------------------
net = MLPRegressor(hidden_layer_sizes=(48, 48), batch_size=100,
                   learning_rate_init=0.01, random_state=0)
for epoch in range(160):
    t = rng.integers(0, T, size=len(data))
    noisy, noise = add_noise(data, t)
    net.partial_fit(features(noisy, t), noise)
print("Network trained.")

# --- The reverse process ---------------------------------------------------------
N = 500
x = rng.standard_normal((N, 2))           # start from pure noise
# TODO: write the loop that walks back from step T - 1 down to step 0.
#   for t in range(T - 1, -1, -1):
#     1. ask the network for the noise in x at step t:
#          net.predict(features(x, np.full(N, t)))
#     2. remove this step's share of it and undo the shrinking:
#          x = (x - betas[t] / np.sqrt(1 - kept[t]) * predicted_noise) / np.sqrt(1 - betas[t])
#     3. on every step except the last (t > 0), add fresh noise with
#          variance = betas[t] * (1 - kept[t - 1]) / (1 - kept[t])
#        that is: x = x + np.sqrt(variance) * rng.standard_normal((N, 2))
generated = x

# --- Check ------------------------------------------------------------------------
gap = pairwise_distances(generated, data).min(axis=1).mean()
print(f"Average distance from a generated point to the nearest real point: {gap:.3f}")
print("(pure noise scores between 0.25 and 0.30; fresh real points score about 0.02)")

plt.figure(figsize=(5, 4))
plt.scatter(data[:, 0], data[:, 1], s=3, color="lightgray", label="real")
plt.scatter(generated[:, 0], generated[:, 1], s=3, color="tab:orange", label="generated")
plt.legend(markerscale=4)
plt.title("Generated points against real data")
plt.show()
