"""
Lesson 88, Exercise 3: Top-activating examples, for neurons and for dictionary units

On a real model nobody can compare a unit with "the true feature". The usual
substitute is to collect the inputs that drive a unit hardest and ask what they
have in common. Here you do exactly that, in a setting where the truth is known:
for each input we can say which of the 12 true features is strongest in it.

PURITY of a unit = among its top 30 inputs, the share whose strongest feature
is the unit's commonest one. A unit devoted to one feature scores near 100%.

The script runs as it is, but top_examples() is a placeholder, so every purity is 0%.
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

sae, units = train_sae(hidden, n_units=24, penalty=0.3)


def top_examples(activity, top=30):
    """Look at the `top` inputs that drive this unit hardest. Which true feature is strongest in each?
    Returns the commonest such feature and the share of the top inputs it accounts for (the purity)."""
    # TODO 1: find the indices of the `top` inputs with the largest `activity`.
    #         Hint: np.argsort(-activity, kind="stable")[:top]
    # TODO 2: for each of those inputs, find its strongest true feature:
    #         the argmax along axis 1 of the matching rows of `data` (8192 x 12).
    # TODO 3: count how often each feature appears, with
    #         np.bincount(main_feature.astype(int), minlength=N_FEATURES),
    #         and return (the commonest feature as an int, its count / top).
    return 0, 0.0                                     # placeholder


print("The 4 neurons (each read in both directions, up and down):")
neuron_purity = []
for neuron in range(N_HIDDEN):
    for sign, name in ((1, "up"), (-1, "down")):
        feature, purity = top_examples(sign * hidden[:, neuron])
        neuron_purity.append(purity)
        print(f"  neuron {neuron} {name:<4}: commonest feature in its top 30 inputs is {feature:>2}, in {purity:.0%} of them")

print("\nThe sparse autoencoder's units (dead units skipped):")
unit_purity, features_found = [], set()
for unit in range(units.shape[1]):
    if units[:, unit].max() < 1e-6:
        continue
    feature, purity = top_examples(units[:, unit])
    unit_purity.append(purity)
    features_found.add(feature)
    if unit < 8:
        print(f"  unit {unit:>2}: commonest feature in its top 30 inputs is {feature:>2}, in {purity:.0%} of them")
print("  ...")
print(f"\nmean purity over the top 30 inputs:  neurons {np.mean(neuron_purity):.0%}, autoencoder units {np.mean(unit_purity):.0%}")
wide_neurons = [top_examples(sign * hidden[:, n], top=150)[1] for n in range(N_HIDDEN) for sign in (1, -1)]
wide_units = [top_examples(units[:, u], top=150)[1] for u in range(units.shape[1]) if units[:, u].max() > 1e-6]
print(f"mean purity over the top 150 inputs: neurons {np.mean(wide_neurons):.0%}, autoencoder units {np.mean(wide_units):.0%}")
print(f"different features that some unit is devoted to: {len(features_found)} of {N_FEATURES}")
