"""
Lesson 69, Exercise 4: Sharding the optimiser state

The lesson's data-parallel loop, now with Adam. In plain data parallelism every
worker keeps a full copy of everything, including Adam's two running averages
(lesson 67: twice the size of the model). With 4 workers that is 4 identical
copies of the same optimiser state.

A published way to remove the redundancy: worker i keeps the optimiser state
for only ITS slice of the weights, updates that slice, and the updated slices
are gathered so that every worker again holds the full, identical weights.

The script runs as it is, but `train_sharded` is a placeholder that calls the
replicated version, so it saves nothing.
"""
import numpy as np

# --- A two-layer network whose weights live in ONE flat vector -----------------------
data_rng = np.random.default_rng(0)
X_all = data_rng.normal(size=(4096, 10))
y_all = np.sin(X_all[:, 0]) + 0.5 * X_all[:, 1] * X_all[:, 2]
SHAPES = {"W1": (10, 32), "b1": (32,), "W2": (32, 1)}
P = sum(int(np.prod(shape)) for shape in SHAPES.values())      # number of weights


def unpack(theta):
    """Cut the flat vector into the model's arrays."""
    out, start = {}, 0
    for name, shape in SHAPES.items():
        size = int(np.prod(shape))
        out[name] = theta[start:start + size].reshape(shape)
        start += size
    return out


def gradient(theta, X, y):
    """Gradient of the mean squared error, as one flat vector of length P."""
    w = unpack(theta)
    h = np.tanh(X @ w["W1"] + w["b1"])
    d_pred = 2 * ((h @ w["W2"])[:, 0] - y)[:, None] / len(y)
    d_h = (d_pred @ w["W2"].T) * (1 - h ** 2)
    return np.concatenate([(X.T @ d_h).ravel(), d_h.sum(axis=0), (h.T @ d_pred).ravel()])


def adam_update(theta, g, m, v, t, lr=0.01, b1=0.9, b2=0.99, eps=1e-8):
    """One Adam step on the arrays given (they may be a slice). Changes m and v in place."""
    m[:] = b1 * m + (1 - b1) * g
    v[:] = b2 * v + (1 - b2) * g ** 2
    return theta - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)


N_WORKERS, BATCH, STEPS = 4, 64, 150
order = np.random.default_rng(2).permutation(len(y_all))
theta_start = np.random.default_rng(1).normal(0, 0.3, P)


def averaged_gradient(replicas, step):
    """Each worker computes a gradient on its shard of the batch; return the average."""
    rows = order[BATCH * (step % 64):BATCH * (step % 64) + BATCH]
    shards = np.array_split(rows, N_WORKERS)
    return sum(gradient(replicas[i], X_all[shards[i]], y_all[shards[i]])
               for i in range(N_WORKERS)) / N_WORKERS


def train_replicated():
    """Every worker keeps the FULL optimiser state. Returns (weights of worker 0, numbers of state)."""
    replicas = [theta_start.copy() for _ in range(N_WORKERS)]
    m = [np.zeros(P) for _ in range(N_WORKERS)]
    v = [np.zeros(P) for _ in range(N_WORKERS)]
    for step in range(STEPS):
        g = averaged_gradient(replicas, step)
        for i in range(N_WORKERS):               # every worker updates all P weights itself
            replicas[i] = adam_update(replicas[i], g, m[i], v[i], step + 1)
    return replicas[0], sum(a.size for a in m + v)


def train_sharded():
    """Worker i keeps optimiser state only for its slice. Returns (weights of worker 0, numbers of state)."""
    # TODO 1: slices = np.array_split(np.arange(P), N_WORKERS); give worker i
    #         m[i] and v[i] of length len(slices[i]) only.
    # TODO 2: each step, compute the averaged gradient g as above. Worker i then
    #         calls adam_update on ITS slice only: replicas[i][slices[i]],
    #         g[slices[i]], m[i], v[i].
    # TODO 3: gather: join the updated slices into one full vector with
    #         np.concatenate and give every worker a copy of it.
    # TODO 4: return worker 0's weights and the total size of all m and v.
    return train_replicated()


full, full_state = train_replicated()
sharded, sharded_state = train_sharded()
print(f"The model has {P} weights; {N_WORKERS} workers.")
print(f"replicated state: {full_state:>5} numbers of optimiser state across all workers")
print(f"sharded state   : {sharded_state:>5} numbers of optimiser state across all workers")
print(f"largest weight difference between the two runs: {np.abs(full - sharded).max():.1e}")
