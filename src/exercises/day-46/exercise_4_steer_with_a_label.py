"""
Lesson 46, Exercise 4: Steering the generator with a label

Each real point belongs to moon 0 (the upper crescent) or moon 1 (the lower
one). If the network is told the label while it learns to remove noise, we can
tell it which moon we want when we generate. This is conditioning in miniature:
a text prompt steers an image generator in the same way.

The script runs as it is, but the network never sees the label, so each
request produces points on BOTH moons (about half land on the wrong one).
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.metrics import pairwise_distances
from sklearn.neural_network import MLPRegressor

rng = np.random.default_rng(0)

data, moon = make_moons(n_samples=2000, noise=0.05, random_state=0)   # moon: 0 or 1
data = (data - data.mean(axis=0)) / data.std(axis=0)

T = 100
betas = np.geomspace(0.0005, 0.3, T)
kept = np.cumprod(1 - betas)


def add_noise(points, t):
    noise = rng.standard_normal(points.shape)
    k = kept[t].reshape(-1, 1)
    return np.sqrt(k) * points + np.sqrt(1 - k) * noise, noise


def features(points, t, label):
    """The network's input: noisy point, step (0..1) and, once you add it, the label."""
    # TODO 1: add a third input column holding the label as -1 or +1:
    #           2 * np.asarray(label) - 1
    return np.column_stack([points, np.asarray(t) / T])   # placeholder: label ignored


net = MLPRegressor(hidden_layer_sizes=(48, 48), batch_size=100,
                   learning_rate_init=0.01, random_state=0)
for epoch in range(160):
    t = rng.integers(0, T, size=len(data))
    noisy, noise = add_noise(data, t)
    net.partial_fit(features(noisy, t, moon), noise)      # the label goes in with the point


def generate(wanted, n=300):
    """Run the reverse process, telling the network which moon we want."""
    x = rng.standard_normal((n, 2))
    for t in range(T - 1, -1, -1):
        # TODO 2: tell the network which moon is wanted. Replace the zeros with
        #         np.full(n, wanted), a label for every point.
        predicted = net.predict(features(x, np.full(n, t), np.zeros(n)))
        x = (x - betas[t] / np.sqrt(1 - kept[t]) * predicted) / np.sqrt(1 - betas[t])
        if t > 0:
            variance = betas[t] * (1 - kept[t - 1]) / (1 - kept[t])
            x = x + np.sqrt(variance) * rng.standard_normal((n, 2))
    return x


plt.figure(figsize=(5, 4))
plt.scatter(data[:, 0], data[:, 1], s=3, color="lightgray")
for wanted, colour in [(0, "tab:orange"), (1, "tab:blue")]:
    points = generate(wanted)
    # Which moon does each generated point land on? Ask its nearest real point.
    landed_on = moon[pairwise_distances(points, data).argmin(axis=1)]
    print(f"Asked for moon {wanted}: {np.mean(landed_on == wanted):.0%} of the "
          f"generated points landed on moon {wanted}")
    plt.scatter(points[:, 0], points[:, 1], s=3, color=colour, label=f"asked for moon {wanted}")
plt.legend(markerscale=4, fontsize=8)
plt.title("One network, two requests")
plt.show()
