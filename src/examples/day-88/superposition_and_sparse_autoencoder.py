"""
Lesson 88: Superposition, and a sparse autoencoder that undoes it (numpy only)

Part 1. A toy model with 12 input features and only 4 hidden neurons has to
        rebuild its input from those 4 numbers. We train it four times, with
        features that are active often, sometimes, rarely and very rarely, and
        measure how many features it manages to keep and how much their
        directions overlap. Packing more features than neurons into a layer
        is called SUPERPOSITION.

Part 2. We take the 4 hidden numbers of the most crowded model and train a
        SPARSE AUTOENCODER on them: a wider layer (24 units) with a penalty on
        activity. Because we generated the features ourselves, we can measure
        exactly how many of them its units recover.

All gradients are written by hand and checked numerically first.
"""
import numpy as np

N_FEATURES, N_HIDDEN, BATCH = 12, 4, 128
importance = 0.9 ** np.arange(N_FEATURES)    # feature 0 matters most to the loss, feature 11 least


def sample_features(rng, n, p_active):
    """Each feature is on with probability p_active; when on, its value is uniform in 0..1."""
    return rng.uniform(0, 1, (n, N_FEATURES)) * (rng.random((n, N_FEATURES)) < p_active)


# --- Part 1: the toy model -----------------------------------------------------------
def toy_loss_and_grads(p, x):
    """hidden = x @ W.T (12 -> 4);  output = ReLU(hidden @ W + b) (4 -> 12);  weighted squared error."""
    hidden = x @ p["W"].T
    z = hidden @ p["W"] + p["b"]
    out = np.maximum(z, 0)
    loss = (importance * (out - x) ** 2).sum(axis=1).mean()
    dz = 2 * importance * (out - x) / len(x) * (z > 0)
    # W is used twice (down to 4 numbers, back up to 12), so its gradient has two terms.
    return loss, {"W": hidden.T @ dz + (dz @ p["W"].T).T @ x, "b": dz.sum(axis=0)}


# --- Part 2: the sparse autoencoder ----------------------------------------------------
def sae_loss_and_grads(p, h, penalty):
    """units = ReLU(h @ We + be) (4 -> K);  rebuilt = units @ Wd + bd (K -> 4).
    loss = squared reconstruction error + penalty * (sum of unit activations)."""
    pre = h @ p["We"] + p["be"]
    units = np.maximum(pre, 0)
    error = units @ p["Wd"] + p["bd"] - h
    loss = (error ** 2).sum(axis=1).mean() + penalty * units.sum(axis=1).mean()
    derror = 2 * error / len(h)
    dpre = (derror @ p["Wd"].T + penalty / len(h)) * (pre > 0)
    return loss, {"We": h.T @ dpre, "be": dpre.sum(axis=0), "Wd": units.T @ derror, "bd": derror.sum(axis=0)}


def adam(p, loss_and_grads, data, steps, lr, after_step=None):
    """Adam (Lesson 36) over a dict of parameters, reading mini-batches from `data` in order."""
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    for t in range(1, steps + 1):
        start = (t * BATCH) % (len(data) - BATCH)
        loss, grads = loss_and_grads(p, data[start:start + BATCH])
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * grads[k]
            v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
            p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        if after_step:
            after_step(p)
    return loss


def gradient_check(loss_and_grads, p, x, eps=1e-5):
    """Largest relative gap between hand-written and numerical gradients (Lesson 57)."""
    rng = np.random.default_rng(0)
    _, grads = loss_and_grads(p, x)
    worst = 0.0
    for name, array in p.items():
        for _ in range(8):
            i = tuple(rng.integers(0, s) for s in array.shape)
            old = array[i]
            array[i] = old + eps
            up, _ = loss_and_grads(p, x)
            array[i] = old - eps
            down, _ = loss_and_grads(p, x)
            array[i] = old
            numeric = (up - down) / (2 * eps)
            worst = max(worst, abs(numeric - grads[name][i]) / (abs(numeric) + abs(grads[name][i]) + 1e-12))
    return worst


def new_sae(n_units, seed=5):
    rng = np.random.default_rng(seed)
    Wd = rng.normal(0, 1, (n_units, N_HIDDEN))
    Wd /= np.linalg.norm(Wd, axis=1, keepdims=True)          # each dictionary direction has length 1
    return {"We": 0.5 * Wd.T.copy(), "be": np.zeros(n_units), "Wd": Wd, "bd": np.zeros(N_HIDDEN)}


def keep_unit_length(p):
    """Without this, the model could dodge the penalty: tiny activations, long directions."""
    p["Wd"] /= np.linalg.norm(p["Wd"], axis=1, keepdims=True)


rng = np.random.default_rng(1)
check_x = sample_features(rng, 16, 0.3)
toy = {"W": rng.normal(0, 0.3, (N_HIDDEN, N_FEATURES)), "b": rng.normal(0, 0.1, N_FEATURES)}
print(f"Gradient check, toy model:          {gradient_check(toy_loss_and_grads, toy, check_x):.1e}")
print(f"Gradient check, sparse autoencoder: "
      f"{gradient_check(lambda p, h: sae_loss_and_grads(p, h, 0.3), new_sae(6), check_x @ toy['W'].T):.1e}")

# --- Part 1: train the toy model at four levels of sparsity -----------------------------
print("\nPART 1. 12 features, 4 hidden neurons. How many features does the model keep?")
print("  chance a feature    features   largest overlap (cosine) between two kept features")
print("  is on (per input)     kept        same side (+)     opposite sides (-)")
models = {}
for p_active in (1.0, 0.3, 0.1, 0.03):
    rng = np.random.default_rng(1)
    data = sample_features(rng, 8192, p_active)
    model = {"W": rng.normal(0, 0.3, (N_HIDDEN, N_FEATURES)), "b": np.zeros(N_FEATURES)}
    adam(model, toy_loss_and_grads, data, steps=1500, lr=0.02)
    W = model["W"]                                   # column i is feature i's direction in the 4 neurons
    lengths = np.linalg.norm(W, axis=0)
    kept = lengths > 0.5                             # a dropped feature has a direction of length near 0
    cosines = (W / lengths).T @ (W / lengths)
    np.fill_diagonal(cosines, 0)
    cosines = cosines[kept][:, kept]
    print(f"       {p_active:<4}              {kept.sum():>2}            {cosines.max():>5.2f}              {cosines.min():>5.2f}")
    models[p_active] = (model, data, kept)

# --- Superposition only works while features are sparse ------------------------------------
model, data, kept = models[0.03]
W = model["W"]
print("\nThe most crowded model (features on 3% of the time), tested with exactly k features on:")
for k in (1, 2, 3, 4):
    test_rng = np.random.default_rng(2)
    x = np.zeros((1000, N_FEATURES))
    for row in x:
        row[test_rng.permutation(N_FEATURES)[:k]] = test_rng.uniform(0, 1, k)
    out = np.maximum(x @ W.T @ W + model["b"], 0)
    print(f"  k = {k}: share of the input lost in reconstruction {((out - x) ** 2).sum() / (x ** 2).sum():>6.1%}")

# --- Neurons are not features --------------------------------------------------------------
print("\nThe same model. Which features move each neuron?")
for neuron in range(N_HIDDEN):
    strong = np.flatnonzero(np.abs(W[neuron]) > 0.3)
    print(f"  neuron {neuron}: weight above 0.3 in size for {len(strong):>2} features: {' '.join(str(i) for i in strong)}")

# --- Part 2: a sparse autoencoder on that model's 4 hidden numbers -------------------------
hidden = data @ W.T                                  # the activations we want to take apart
true_directions = (W / np.linalg.norm(W, axis=0)).T[kept]     # one unit vector per kept feature
feature_values = data[:, kept]


def score_dictionary(directions, activations=None):
    """For each true feature, find the closest dictionary direction (cosine).
    If activations are given, also correlate that unit's activity with the feature's true value."""
    cos = true_directions @ directions.T
    best = cos.argmax(axis=1)
    if activations is None:
        return cos.max(axis=1), None
    corr = [np.corrcoef(activations[:, best[i]], feature_values[:, i])[0, 1] if activations[:, best[i]].std() > 0 else 0.0
            for i in range(len(best))]
    return cos.max(axis=1), np.array(corr)


print("\nPART 2. Sparse autoencoders trained on the 4 hidden numbers.")
print(f"  True features active per input: {(feature_values > 0).sum(axis=1).mean():.2f} on average, out of {kept.sum()}.")
print("  units  penalty   error left   units active   dead    features recovered   closest unit:   its activity vs")
print("                   (share)      per input      units   (cos>0.9, corr>0.8)  mean cosine     true value (corr)")
for n_units, penalty in ((24, 0.003), (24, 0.3), (6, 0.3), (48, 0.3)):
    sae = new_sae(n_units)
    adam(sae, lambda p, h: sae_loss_and_grads(p, h, penalty), hidden, steps=1500, lr=0.01, after_step=keep_unit_length)
    units = np.maximum(hidden @ sae["We"] + sae["be"], 0)
    rebuilt = units @ sae["Wd"] + sae["bd"]
    error_share = ((rebuilt - hidden) ** 2).sum() / ((hidden - hidden.mean(axis=0)) ** 2).sum()
    cos, corr = score_dictionary(sae["Wd"], units)
    print(f"  {n_units:>4}   {penalty:<6}   {error_share:>8.1%}     {(units > 1e-6).sum(axis=1).mean():>8.2f}      "
          f"{(units.max(axis=0) < 1e-6).sum():>4}        {((cos > 0.9) & (corr > 0.8)).sum():>2} of {kept.sum()}"
          f"          {cos.mean():>6.3f}          {corr.mean():>6.2f}")

# --- Controls: what do you get without learning a dictionary? ------------------------------
both_signs = np.vstack([np.eye(N_HIDDEN), -np.eye(N_HIDDEN)])       # a neuron may respond by going up or down
neuron_cos, neuron_corr = score_dictionary(both_signs, np.hstack([hidden, -hidden]))
random_dirs = np.random.default_rng(9).normal(0, 1, (24, N_HIDDEN))
random_dirs /= np.linalg.norm(random_dirs, axis=1, keepdims=True)
random_cos, _ = score_dictionary(random_dirs)
print(f"\n  Control, the 4 neurons themselves:  mean cosine {neuron_cos.mean():.3f}, mean correlation {neuron_corr.mean():.2f}")
print(f"  Control, 24 random directions:      mean cosine {random_cos.mean():.3f}  (4 dimensions are easy to cover)")
