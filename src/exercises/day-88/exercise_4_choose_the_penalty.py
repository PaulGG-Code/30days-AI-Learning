"""
Lesson 88, Exercise 4: Choosing the sparsity penalty without knowing the answer

The lesson tried two penalties. Here you sweep six, from far too small to far
too large, and fill in a table with two halves: on the left, what you could
measure on ANY model (reconstruction error, units active per input, dead
units); on the right, what only this toy's ground truth can tell you (how many
of the 12 true features the dictionary recovered).

The script runs as it is, but it trains one autoencoder and prints one number.
"""
import numpy as np

# --- The lesson's toy model and sparse autoencoder, in compact form -----------------
N_FEATURES, N_HIDDEN, BATCH = 12, 4, 128
importance = 0.9 ** np.arange(N_FEATURES)


def toy_loss_and_grads(p, x):
    hidden = x @ p["W"].T
    z = hidden @ p["W"] + p["b"]
    out = np.maximum(z, 0)
    dz = 2 * importance * (out - x) / len(x) * (z > 0)
    return (importance * (out - x) ** 2).sum(axis=1).mean(), {"W": hidden.T @ dz + (dz @ p["W"].T).T @ x, "b": dz.sum(axis=0)}


def sae_loss_and_grads(p, h, penalty):
    pre = h @ p["We"] + p["be"]
    units = np.maximum(pre, 0)
    error = units @ p["Wd"] + p["bd"] - h
    derror = 2 * error / len(h)
    dpre = (derror @ p["Wd"].T + penalty / len(h)) * (pre > 0)
    loss = (error ** 2).sum(axis=1).mean() + penalty * units.sum(axis=1).mean()
    return loss, {"We": h.T @ dpre, "be": dpre.sum(axis=0), "Wd": units.T @ derror, "bd": derror.sum(axis=0)}


def adam(p, loss_and_grads, data, steps, lr, after_step=None):
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    for t in range(1, steps + 1):
        start = (t * BATCH) % (len(data) - BATCH)
        _, grads = loss_and_grads(p, data[start:start + BATCH])
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * grads[k]
            v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
            p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        if after_step:
            after_step(p)


def keep_unit_length(p):
    p["Wd"] /= np.linalg.norm(p["Wd"], axis=1, keepdims=True)


def train_sae(hidden, n_units, penalty, steps=1500):
    """Train a sparse autoencoder on `hidden`. Returns its parameters and its unit activations."""
    rng = np.random.default_rng(5)
    Wd = rng.normal(0, 1, (n_units, N_HIDDEN))
    Wd /= np.linalg.norm(Wd, axis=1, keepdims=True)
    sae = {"We": 0.5 * Wd.T.copy(), "be": np.zeros(n_units), "Wd": Wd, "bd": np.zeros(N_HIDDEN)}
    adam(sae, lambda p, h: sae_loss_and_grads(p, h, penalty), hidden, steps, 0.01, keep_unit_length)
    return sae, np.maximum(hidden @ sae["We"] + sae["be"], 0)


# The crowded toy model: 12 features, each on 3% of the time, squeezed into 4 neurons.
rng = np.random.default_rng(1)
data = rng.uniform(0, 1, (8192, N_FEATURES)) * (rng.random((8192, N_FEATURES)) < 0.03)
model = {"W": rng.normal(0, 0.3, (N_HIDDEN, N_FEATURES)), "b": np.zeros(N_FEATURES)}
adam(model, toy_loss_and_grads, data, steps=1500, lr=0.02)
W = model["W"]
hidden = data @ W.T                                   # 8192 inputs x 4 neurons

true_directions = (W / np.linalg.norm(W, axis=0)).T    # one unit vector per true feature

sae, units = train_sae(hidden, n_units=24, penalty=0.3, steps=1000)
rebuilt = units @ sae["Wd"] + sae["bd"]
error_share = ((rebuilt - hidden) ** 2).sum() / ((hidden - hidden.mean(axis=0)) ** 2).sum()
print(f"penalty 0.3: share of the activations' variance left unexplained {error_share:.1%}")

# TODO 1: wrap the lines above in a loop over penalties (0.003, 0.03, 0.1, 0.3, 1.0, 3.0),
#         keeping n_units=24 and steps=1000.
# TODO 2: for each penalty also measure
#           active = average number of units above 1e-6 per input
#           dead   = number of units whose largest activation over all inputs is below 1e-6
# TODO 3: the ground truth. cos = true_directions @ sae["Wd"].T is 12 features x 24 units.
#         For each feature take the closest unit (argmax along axis 1) and compute the
#         correlation between that unit's activations and the feature's true values
#         data[:, i], with np.corrcoef(a, b)[0, 1] (use 0.0 if the unit never varies).
#         A feature is recovered if its best cosine is above 0.9 and that correlation above 0.8.
# TODO 4: print one row per penalty: penalty, error left, active, dead | recovered, mean correlation.
