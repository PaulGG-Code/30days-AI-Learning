"""
Lesson 64 Example 2: Train on short sequences, test on long ones (numpy only)

The first example checked what rotary position embeddings (RoPE) compute. This one
asks what that buys a TRAINED model. The task needs relative position and nothing
else: at every position, write the token that appeared 3 places earlier.

  input   c a f b e d h a ...
  target  - - - c a f b e ...

One attention head is trained on sequences of 16 tokens, three times, with position
information supplied in three ways (a learned table, sinusoidal vectors, RoPE).
Then each model is tested on sequences of 16, 24, 32, 64 and 128 tokens.

As in lesson 40, the gradients are written by hand and checked before training.
"""
import numpy as np

V = 8            # vocabulary: 8 letters
D = 16           # size of every vector (one head, so head_size = D: 8 pairs for RoPE)
LAG = 3          # the answer is the token 3 places back
T_TRAIN = 16     # training sequences are 16 tokens long


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def speeds_of(size):
    return 10000.0 ** (-np.arange(0, size, 2) / size)            # one speed per pair of dimensions


def sinusoidal(positions, size):
    angles = np.outer(positions, speeds_of(size))
    out = np.empty((len(positions), size))
    out[:, 0::2], out[:, 1::2] = np.sin(angles), np.cos(angles)
    return out


def rotate(x, positions):
    """RoPE: rotate pair i of every vector by angle = position * speed of pair i (see example 1)."""
    angles = np.outer(positions, speeds_of(x.shape[-1]))
    cos, sin = np.cos(angles), np.sin(angles)
    first, second = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = first * cos - second * sin
    out[..., 1::2] = first * sin + second * cos
    return out


def new_model(method, seed=0):
    rng = np.random.default_rng(seed)
    names = {"token_embedding": (V, D), "W_query": (D, D), "W_key": (D, D), "W_value": (D, D),
             "W_logits": (D, V)}
    if method == "table":
        names["position_embedding"] = (T_TRAIN, D)                # one row per TRAINED position
    return {name: rng.normal(0, 0.3, shape) for name, shape in names.items()}


def forward(p, ids, method):
    """ids: (batch, T). One causal attention head, then a projection to logits."""
    T = ids.shape[1]
    positions = np.arange(T)
    x = p["token_embedding"][ids]
    if method == "table":
        x = x + p["position_embedding"][:T]
    if method == "sinusoidal":
        x = x + sinusoidal(positions, D)
    Q, K, values = x @ p["W_query"], x @ p["W_key"], x @ p["W_value"]
    if method == "rotary":
        Q, K = rotate(Q, positions), rotate(K, positions)
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(D)
    scores = np.where(np.triu(np.ones((T, T)), k=1).astype(bool), -1e9, scores)
    attn = softmax(scores)
    mixed = attn @ values
    return mixed @ p["W_logits"], (x, Q, K, values, attn, mixed)


def loss_and_gradients(p, ids, method):
    logits, (x, Q, K, values, attn, mixed) = forward(p, ids, method)
    positions = np.arange(ids.shape[1])
    targets = ids[:, :-LAG, None]                                  # the token 3 places back
    probs = softmax(logits[:, LAG:])                               # positions 0..2 have no answer
    correct = np.take_along_axis(probs, targets, axis=-1)
    loss = -np.log(correct).mean()
    # Backward pass, one line per forward line, in reverse order.
    d_logits = np.zeros_like(logits)
    np.put_along_axis(probs, targets, correct - 1, axis=-1)
    d_logits[:, LAG:] = probs / targets.size
    g = {"W_logits": np.einsum("bti,btj->ij", mixed, d_logits)}
    d_mixed = d_logits @ p["W_logits"].T
    d_attn = d_mixed @ values.transpose(0, 2, 1)
    d_values = attn.transpose(0, 2, 1) @ d_mixed
    d_scores = attn * (d_attn - (attn * d_attn).sum(axis=-1, keepdims=True)) / np.sqrt(D)
    d_Q, d_K = d_scores @ K, d_scores.transpose(0, 2, 1) @ Q
    if method == "rotary":                                         # undo the rotation: turn back
        d_Q, d_K = rotate(d_Q, -positions), rotate(d_K, -positions)
    for name, d in (("W_query", d_Q), ("W_key", d_K), ("W_value", d_values)):
        g[name] = np.einsum("bti,btj->ij", x, d)
    d_x = d_Q @ p["W_query"].T + d_K @ p["W_key"].T + d_values @ p["W_value"].T
    g["token_embedding"] = np.zeros_like(p["token_embedding"])
    np.add.at(g["token_embedding"], ids, d_x)
    if method == "table":
        g["position_embedding"] = d_x.sum(axis=0)
    return loss, g


def train(method, steps=400, lr=0.02):
    """Adam (lesson 36) on fresh random batches of 32 sequences of length 16."""
    p = new_model(method)
    rng = np.random.default_rng(100)
    m = {name: np.zeros_like(w) for name, w in p.items()}
    v = {name: np.zeros_like(w) for name, w in p.items()}
    for step in range(1, steps + 1):
        loss, g = loss_and_gradients(p, rng.integers(0, V, (32, T_TRAIN)), method)
        for name in p:
            m[name] = 0.9 * m[name] + 0.1 * g[name]
            v[name] = 0.999 * v[name] + 0.001 * g[name] ** 2
            p[name] -= lr * (m[name] / (1 - 0.9 ** step)) / (np.sqrt(v[name] / (1 - 0.999 ** step)) + 1e-8)
    return p, loss


# --- 1. Gradient check on the rotary model ------------------------------------------------
p = new_model("rotary")
ids = np.random.default_rng(1).integers(0, V, (2, 8))
_, g = loss_and_gradients(p, ids, "rotary")
worst, eps = 0.0, 1e-5
for name in p:
    for i in [(0, 0), (1, 2), (3, 1)]:
        old = p[name][i]
        p[name][i] = old + eps
        up, _ = loss_and_gradients(p, ids, "rotary")
        p[name][i] = old - eps
        down, _ = loss_and_gradients(p, ids, "rotary")
        p[name][i] = old
        numeric = (up - down) / (2 * eps)
        worst = max(worst, abs(numeric - g[name][i]) / (abs(numeric) + abs(g[name][i]) + 1e-12))
print(f"1. Gradient check (rotary model): largest relative error = {worst:.1e}")

# --- 2. Train three models on length 16, test on longer sequences ---------------------------
lengths = (16, 24, 32, 64, 128)
print(f"\n2. Trained on length {T_TRAIN}. Share of answers correct (chance = {1 / V:.3f}).")
print("   For longer tests only positions 16 and later are scored: the ones training never saw.")
print("   positions    final loss " + "".join(f"{'T = ' + str(T):>9}" for T in lengths))
models = {}
for method in ("table", "sinusoidal", "rotary"):
    models[method], loss = train(method)
    rng = np.random.default_rng(5)
    cells = []
    for T in lengths:
        if method == "table" and T > T_TRAIN:
            cells.append(f"{'no rows':>9}")                        # the table has 16 rows
            continue
        ids = rng.integers(0, V, (300, T))
        logits, _ = forward(models[method], ids, method)
        first = LAG if T == T_TRAIN else T_TRAIN                   # first position that is scored
        right = logits[:, first:].argmax(axis=-1) == ids[:, first - LAG:T - LAG]
        cells.append(f"{right.mean():>9.3f}")
    print(f"   {method:<12} {loss:>10.4f} " + "".join(cells))

# --- 3. Why the rotary model fades: look at the last position's attention ----------------------
print("\n3. Rotary model: where does the LAST position look?")
print("   length  weight on the right token (3 back)  weight on offsets 16 and beyond")
rng = np.random.default_rng(6)
for T in lengths:
    _, cache = forward(models["rotary"], rng.integers(0, V, (300, T)), "rotary")
    last = cache[4][:, -1, :].mean(axis=0)                        # average over 300 sequences
    by_offset = last[::-1]                                        # index = how far back
    print(f"   {T:>6}  {by_offset[LAG]:>34.3f}  {by_offset[16:].sum():>30.3f}")
