"""
Lesson 89: Tracing a circuit with ablation and activation patching (numpy only)

The task: read six letters and then a pointer. The answer is the letter the
pointer points to.

    input:   c a f b e d 4        answer:   b      (the 4th letter)

We know the structure of this task exactly: the answer depends on ONE input
position, and the pointer says which. So we can check whether interpretability
methods find that structure inside a trained model.

The model is one attention layer with three heads (Lesson 40, with a head
axis added). Only the last position, the pointer, has to produce an answer.
Gradients are written by hand and checked numerically.

forward() takes an `edit` argument: a dict of functions that change a named
activation in the middle of the forward pass. That one hook is all that
ablation and patching need.
"""
import numpy as np

letters = "abcdefgh"
N = 6                          # letters per sequence
T = N + 1                      # 6 letters, then one pointer token
n_letters = len(letters)
vocab_size = n_letters + N     # 8 letters + 6 pointer tokens ("1" .. "6")
d_model, n_heads, d_key = 16, 3, 8


def show(ids):
    return " ".join(letters[i] if i < n_letters else str(i - n_letters + 1) for i in ids)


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
        "tok": rng.normal(0, 0.5, (vocab_size, d_model)),            # token embeddings
        "pos": rng.normal(0, 0.5, (T, d_model)),                     # position embeddings
        "Wq": rng.normal(0, scale, (n_heads, d_model, d_key)),       # one query, key and value
        "Wk": rng.normal(0, scale, (n_heads, d_model, d_key)),       # matrix per head
        "Wv": rng.normal(0, scale, (n_heads, d_model, d_model)),
        "Wout": rng.normal(0, scale, (d_model, n_letters)),          # final projection to 8 letter logits
    }


def forward(p, x, edit=None):
    """Logits for the answer, plus a cache of activations. `edit` maps a site name
    ("embed", "pattern" or "head_out") to a function that replaces that activation."""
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
    mix = (A[:, :, None, :] @ X)[:, :, 0]                        # each head's attention-weighted average of X
    out = site("head_out", mix @ p["Wv"])                        # (heads, batch, d_model)
    resid = last + out.sum(axis=0)                               # residual: every head adds its output
    cache.update(X=X, last=last, q=q, K=K, A=A, mix=mix, resid=resid)
    return resid @ p["Wout"], cache


def loss_and_grads(p, x, y):
    """Cross-entropy on the answer, and its gradient for every parameter (forward() undone line by line)."""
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


def gradient_check(eps=1e-5):
    rng = np.random.default_rng(1)
    p = init_params(rng)
    x, y = make_batch(rng, 4)
    _, g = loss_and_grads(p, x, y)
    worst = 0.0
    for name, array in p.items():
        for _ in range(6):
            i = tuple(rng.integers(0, s) for s in array.shape)
            old = array[i]
            array[i] = old + eps
            up, _ = loss_and_grads(p, x, y)
            array[i] = old - eps
            down, _ = loss_and_grads(p, x, y)
            array[i] = old
            numeric = (up - down) / (2 * eps)
            worst = max(worst, abs(numeric - g[name][i]) / (abs(numeric) + abs(g[name][i]) + 1e-12))
    return worst


print(f"Gradient check: largest relative error = {gradient_check():.1e}")
rng = np.random.default_rng(3)
params = init_params(rng)
for step in range(800):                                  # plain gradient descent, as in Lesson 40
    x, y = make_batch(rng, 32)
    loss, grads = loss_and_grads(params, x, y)
    for name in params:
        params[name] -= 1.0 * grads[name]

# --- 1,000 test sequences (six different letters each, so every corruption changes the answer) ---
test_rng = np.random.default_rng(99)
n_test = 1000
rows = np.arange(n_test)
seq = np.argsort(test_rng.random((n_test, n_letters)), axis=1)[:, :N]
pointer = test_rng.integers(0, N, n_test)
x = np.concatenate([seq, n_letters + pointer[:, None]], axis=1)
y = seq[rows, pointer]
logits, clean = forward(params, x)
print(f"Trained model: accuracy {(logits.argmax(axis=1) == y).mean():.1%} on {n_test} new sequences")

# --- 1. Observation: where does each head look? ----------------------------------------------
print(f"\n1. Attention from the pointer position, for the input  {show(x[0])}  (answer: {letters[y[0]]})")
print("           " + "".join(f"{s:>6}" for s in show(x[0]).split()))
for h in range(n_heads):
    print(f"   head {h}  " + "".join(f"{a:>6.2f}" for a in clean["pattern"][h, 0]))
on_target = clean["pattern"][:, rows, pointer].mean(axis=1)
print("   Average attention on the pointed-to letter:  "
      + ",  ".join(f"head {h}: {on_target[h]:.2f}" for h in range(n_heads)))

# --- 2. Ablation: remove a head's output and see what breaks ------------------------------------
def ablate(heads, kind):
    def edit(out):
        out = out.copy()
        for h in heads:
            out[h] = 0.0 if kind == "zero" else out[h].mean(axis=0)   # mean over the 1,000 inputs
        return out
    ablated, _ = forward(params, x, {"head_out": edit})
    return (ablated.argmax(axis=1) == y).mean(), softmax(ablated)[rows, y].mean()

print("\n2. Ablation (guessing among 8 letters would score 12.5%)")
print("   heads removed     zero-ablation accuracy    mean-ablation accuracy    probability of the right answer")
for heads in ([0], [1], [2], [0, 1], [0, 1, 2]):
    (zero_acc, _), (mean_acc, mean_p) = ablate(heads, "zero"), ablate(heads, "mean")
    print(f"   {str(heads):<14}        {zero_acc:>6.1%}                   {mean_acc:>6.1%}                    {mean_p:>6.3f}")

# --- 3. Activation patching ------------------------------------------------------------------------
# Corruption A: same pointer, but a different letter at the pointed-to position.
x_a = x.copy()
x_a[rows, pointer] = (y + test_rng.integers(1, n_letters, n_test)) % n_letters
# Corruption B: same letters, but the pointer points somewhere else.
new_pointer = (pointer + test_rng.integers(1, N, n_test)) % N
x_b = x.copy()
x_b[:, -1] = n_letters + new_pointer

at_target = np.zeros((n_test, T), dtype=bool)
at_target[rows, pointer] = True                          # the position the clean pointer points to
at_pointer = np.zeros((n_test, T), dtype=bool)
at_pointer[:, -1] = True                                 # the pointer token itself
patches = [("embedding at the pointed-to position", "embed", at_target),
           ("embedding at the other five letters", "embed", ~at_target & ~at_pointer),
           ("embedding at the pointer position", "embed", at_pointer),
           ("output of head 0", "head_out", [0]), ("output of head 1", "head_out", [1]),
           ("output of head 2", "head_out", [2]), ("output of heads 0 and 1", "head_out", [0, 1]),
           ("attention pattern of heads 0 and 1", "pattern", [0, 1])]


def patching_scores(x_corrupt):
    """Run the corrupted input, copy ONE activation in from the clean run, and measure how far the
    output moves back: 0% = no better than the corrupted run, 100% = as good as the clean run."""
    y_corrupt = x_corrupt[rows, x_corrupt[:, -1] - n_letters]      # the answer to the corrupted input
    gap = lambda lg: (lg[rows, y] - lg[rows, y_corrupt]).mean()   # logit of clean answer minus corrupted answer
    low, high = gap(forward(params, x_corrupt)[0]), gap(logits)
    scores = []
    for _, name, where in patches:
        def edit(value):
            value = value.copy()
            value[where] = clean[name][where]            # the patch: clean activation into the corrupted run
            return value
        scores.append((gap(forward(params, x_corrupt, {name: edit})[0]) - low) / (high - low))
    return scores


print("\n3. Activation patching: share of the clean behaviour restored by copying one activation from the clean run")
print("   patched from the clean run              corruption A: letter changed    corruption B: pointer changed")
for (label, _, _), a, b in zip(patches, patching_scores(x_a), patching_scores(x_b)):
    print(f"   {label:<38}        {a:>6.1%}                        {b:>6.1%}")
