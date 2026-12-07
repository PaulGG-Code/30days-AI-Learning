"""
Lesson 89, Exercise 3: Find the circuit in a model you have not seen

Same pointer task as the lesson (six letters, then a pointer; the answer is the
letter pointed to), but a NEW model: four attention heads and a different seed.
Which heads does it rely on? You will remove heads one at a time, then two at
a time, by mean-ablation, and compare what the two experiments tell you.

The script runs as it is, but mean_ablate() is a placeholder that removes nothing.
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


def mean_ablate(heads):
    """Replace the output of each head in `heads` by its average over the test inputs. Return the accuracy."""
    # TODO 1: write an edit function for the "head_out" site. It receives an array of shape
    #         (heads, batch, d_model). Copy it, and for every h in `heads` overwrite out[h]
    #         with out[h].mean(axis=0) (the average over the batch). Return the copy.
    #         Then run  forward(params, x, {"head_out": edit})  and return the accuracy
    #         of the resulting logits against y.
    return (logits.argmax(axis=1) == y).mean()         # placeholder: nothing is removed


print("\none head removed:")
for h in range(n_heads):
    print(f"  head {h}: accuracy {mean_ablate([h]):.1%}")
print(f"all four removed: accuracy {mean_ablate(range(n_heads)):.1%}  (guessing: 12.5%)")

# TODO 2: remove every PAIR of heads (0 and 1, 0 and 2, ... 2 and 3) and print the accuracy of each.
#         Keep track of the most damaging pair.
# TODO 3: print the most damaging pair, and the accuracy with ONLY that pair left in place
#         (ablate the other two).
print("\ntwo heads removed: not computed yet")
