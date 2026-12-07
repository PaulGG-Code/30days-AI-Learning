"""
Lesson 89, Exercise 4: Measure each head's share with activation patching

Exercise 3 found which heads the four-head model cannot do without. Ablation
could not say how much each head contributes. Activation patching can: run a
corrupted input, copy ONE head's activation in from the clean run, and measure
how much of the clean behaviour comes back.

The script runs as it is, but restored() is a placeholder that returns 0.
"""
import numpy as np

# --- The lesson's pointer task and attention model, in compact form -----------------
letters = "abcdefgh"
N = 6                          # letters per sequence
T = N + 1                      # 6 letters, then one pointer token
n_letters = len(letters)
vocab_size = n_letters + N     # 8 letters + 6 pointer tokens ("1" .. "6")
d_model, n_heads, d_key = 16, 4, 8            # FOUR heads this time


def make_batch(rng, batch_size):
    """Six random letters, then a pointer. The answer is the letter the pointer points to."""
    seq = rng.integers(0, n_letters, (batch_size, N))
    pointer = rng.integers(0, N, batch_size)
    return np.concatenate([seq, n_letters + pointer[:, None]], axis=1), seq[np.arange(batch_size), pointer]


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def init_params(rng):
    scale = d_model ** -0.5
    return {
        "tok": rng.normal(0, 0.5, (vocab_size, d_model)),
        "pos": rng.normal(0, 0.5, (T, d_model)),
        "Wq": rng.normal(0, scale, (n_heads, d_model, d_key)),
        "Wk": rng.normal(0, scale, (n_heads, d_model, d_key)),
        "Wv": rng.normal(0, scale, (n_heads, d_model, d_model)),
        "Wout": rng.normal(0, scale, (d_model, n_letters)),
    }


def forward(p, x, edit=None):
    """Logits and a cache. `edit` maps a site name ("embed", "pattern", "head_out") to a function
    that replaces that activation in the middle of the forward pass."""
    cache = {}

    def site(name, value):
        if edit and name in edit:
            value = edit[name](value)
        cache[name] = value
        return value

    X = site("embed", p["tok"][x] + p["pos"])                    # (batch, 7, d_model)
    last = X[:, -1]                                              # the pointer position asks the question
    q = last @ p["Wq"]                                           # (heads, batch, d_key)
    K = X @ p["Wk"][:, None]                                     # (heads, batch, 7, d_key)
    A = site("pattern", softmax((K @ q[..., None])[..., 0] / np.sqrt(d_key)))   # (heads, batch, 7)
    mix = (A[:, :, None, :] @ X)[:, :, 0]                        # attention-weighted average of X
    out = site("head_out", mix @ p["Wv"])                        # (heads, batch, d_model)
    resid = last + out.sum(axis=0)
    cache.update(X=X, last=last, q=q, K=K, A=A, mix=mix, resid=resid)
    return resid @ p["Wout"], cache


def loss_and_grads(p, x, y):
    logits, c = forward(p, x)
    rows = np.arange(len(x))
    probs = softmax(logits)
    loss = -np.log(probs[rows, y]).mean()
    probs[rows, y] -= 1
    dlogits = probs / len(x)
    g = {"Wout": c["resid"].T @ dlogits}
    dresid = dlogits @ p["Wout"].T
    g["Wv"] = c["mix"].transpose(0, 2, 1) @ dresid
    dmix = dresid @ p["Wv"].transpose(0, 2, 1)
    dA = (c["X"] @ dmix[..., None])[..., 0]
    dX = (c["A"][..., None] * dmix[:, :, None, :]).sum(axis=0)
    dscores = c["A"] * (dA - (dA * c["A"]).sum(axis=-1, keepdims=True)) / np.sqrt(d_key)
    dq = (dscores[:, :, None, :] @ c["K"])[:, :, 0]
    dK = dscores[..., None] * c["q"][:, :, None, :]
    g["Wq"] = c["last"].T @ dq
    g["Wk"] = (c["X"].transpose(0, 2, 1) @ dK).sum(axis=1)
    dX += (dK @ p["Wk"][:, None].transpose(0, 1, 3, 2)).sum(axis=0)
    dX[:, -1] += dresid + (dq @ p["Wq"].transpose(0, 2, 1)).sum(axis=0)
    g["pos"] = dX.sum(axis=0)
    g["tok"] = np.zeros_like(p["tok"])
    np.add.at(g["tok"], x, dX)
    return loss, g


# --- Train a NEW model: four heads and a different random seed from the lesson ------
rng = np.random.default_rng(7)
params = init_params(rng)
for step in range(800):
    xb, yb = make_batch(rng, 32)
    _, grads = loss_and_grads(params, xb, yb)
    for name in params:
        params[name] -= 1.0 * grads[name]

# 1,000 test sequences with six different letters each
test_rng = np.random.default_rng(99)
n_test = 1000
rows = np.arange(n_test)
seq = np.argsort(test_rng.random((n_test, n_letters)), axis=1)[:, :N]
pointer = test_rng.integers(0, N, n_test)
x = np.concatenate([seq, n_letters + pointer[:, None]], axis=1)
y = seq[rows, pointer]
logits, clean = forward(params, x)
print(f"accuracy with nothing removed: {(logits.argmax(axis=1) == y).mean():.1%}")
on_target = clean["pattern"][:, rows, pointer].mean(axis=1)
print("average attention on the pointed-to letter: " + ", ".join(f"head {h}: {on_target[h]:.2f}" for h in range(n_heads)))

# Corruption A: same pointer, a different letter at the pointed-to position.
x_a = x.copy()
x_a[rows, pointer] = (y + test_rng.integers(1, n_letters, n_test)) % n_letters
# Corruption B: same letters, the pointer moved somewhere else.
x_b = x.copy()
x_b[:, -1] = n_letters + (pointer + test_rng.integers(1, N, n_test)) % N


def restored(x_corrupt, site, heads):
    """Run the corrupted input with the clean activation of `heads` at `site` patched in.
    Return the share of the clean behaviour that comes back (0 = corrupted run, 1 = clean run)."""
    y_corrupt = x_corrupt[rows, x_corrupt[:, -1] - n_letters]      # the answer to the corrupted input
    gap = lambda lg: (lg[rows, y] - lg[rows, y_corrupt]).mean()   # clean answer's logit minus corrupted answer's
    low, high = gap(forward(params, x_corrupt)[0]), gap(logits)
    # TODO 1: write an edit function that copies its argument and overwrites value[heads]
    #         with clean[site][heads]. Run forward(params, x_corrupt, {site: edit}), take the
    #         gap of its logits, and return (that gap - low) / (high - low).
    return 0.0                                          # placeholder


print("\n         corruption A (letter changed)")
print("         output patched")
for h in range(n_heads):
    print(f"head {h}  {restored(x_a, 'head_out', [h]):>12.1%}")

# TODO 2: extend the table to four columns: for corruption A and for corruption B (x_b),
#         patch the head's output ("head_out") and the head's attention pattern ("pattern").
# TODO 3: print the sum of the four output shares under corruption A, then rank the heads
#         by that share and, separately, by on_target (their attention on the pointed-to letter).
