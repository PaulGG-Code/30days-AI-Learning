"""
Lesson 40 Example 2: Training one attention layer to reverse a sequence (numpy only)

The task: read six letters, then a separator, then write the letters backwards.

    input so far:   c a f b e d |          the model must continue:   d e b f a c

To write the 2nd letter of the answer, the model has to look back at the 5th letter
of the input. Nothing but attention can do that here, so the attention weights have
to learn a clear pattern, and we can look at it.

The model is the smallest one that works: token + position embeddings, ONE attention
head with a causal mask and a residual connection, and a projection to logits.
The gradients are written by hand and verified with a numerical gradient check.
"""
import numpy as np
import matplotlib.pyplot as plt

letters = "abcdefgh"
SEP = len(letters)             # id of the separator token "|"
vocab_size = len(letters) + 1  # 8 letters + separator
N = 6                          # letters per sequence
T = 2 * N                      # the model reads 12 tokens and predicts the token after each
d_model = 16


def show(ids):
    return " ".join("|" if i == SEP else letters[i] for i in ids)


def make_batch(rng, batch_size):
    """Random sequences 'letters | letters reversed'. x = all but the last token, y = x shifted by one."""
    seq = rng.integers(0, len(letters), (batch_size, N))
    full = np.concatenate([seq, np.full((batch_size, 1), SEP), seq[:, ::-1]], axis=1)
    return full[:, :-1], full[:, 1:]


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def init_params(rng):
    scale = d_model ** -0.5
    return {
        "tok": rng.normal(0, 0.5, (vocab_size, d_model)),    # token embeddings
        "pos": rng.normal(0, 0.5, (T, d_model)),             # learned position embeddings
        "Wq": rng.normal(0, scale, (d_model, d_model)),      # query, key and value projections
        "Wk": rng.normal(0, scale, (d_model, d_model)),
        "Wv": rng.normal(0, scale, (d_model, d_model)),
        "Wout": rng.normal(0, scale, (d_model, vocab_size)),  # final projection to logits
    }


def forward(p, x):
    """x: (batch, time) token ids -> logits (batch, time, vocab_size) and the intermediate values."""
    t = x.shape[1]
    X = p["tok"][x] + p["pos"][:t]                       # (batch, time, d_model)
    Q, K, V = X @ p["Wq"], X @ p["Wk"], X @ p["Wv"]
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d_model)  # (batch, time, time)
    scores = scores + np.triu(np.full((t, t), -1e9), k=1)  # causal mask: hide the future
    A = softmax(scores)                                  # attention weights
    H = X + A @ V                                        # residual connection
    return H @ p["Wout"], (X, Q, K, V, A, H)


def loss_and_grads(p, x, y):
    """Cross-entropy on the answer half only, and its gradient for every parameter."""
    logits, (X, Q, K, V, A, H) = forward(p, x)
    rows, cols = np.arange(len(x))[:, None], np.arange(N)[None, :]
    probs = softmax(logits[:, N:])                       # the 6 positions whose next token is an answer letter
    targets = y[:, N:]
    loss = -np.log(probs[rows, cols, targets]).mean()

    # Backward pass. Each line undoes one line of forward(), last line first.
    dlogits = np.zeros_like(logits)
    probs[rows, cols, targets] -= 1                      # softmax + cross-entropy: probs - one_hot
    dlogits[:, N:] = probs / targets.size
    flat = lambda a: a.reshape(-1, a.shape[-1])          # merge batch and time into one axis
    g = {"Wout": flat(H).T @ flat(dlogits)}
    dH = dlogits @ p["Wout"].T
    dX = dH.copy()                                       # residual: the gradient flows straight through
    dA = dH @ V.transpose(0, 2, 1)                       # H = X + A @ V
    dV = A.transpose(0, 2, 1) @ dH
    dscores = A * (dA - (dA * A).sum(axis=-1, keepdims=True))   # back through the softmax rows
    dQ = dscores @ K / np.sqrt(d_model)                  # scores = Q @ K^T / sqrt(d)
    dK = dscores.transpose(0, 2, 1) @ Q / np.sqrt(d_model)
    g["Wq"], g["Wk"], g["Wv"] = flat(X).T @ flat(dQ), flat(X).T @ flat(dK), flat(X).T @ flat(dV)
    dX += dQ @ p["Wq"].T + dK @ p["Wk"].T + dV @ p["Wv"].T
    g["pos"] = dX.sum(axis=0)                            # every sequence in the batch shares pos
    g["tok"] = np.zeros_like(p["tok"])
    np.add.at(g["tok"], x, dX)                           # each token row collects its gradients
    return loss, g


def gradient_check(seed=1, eps=1e-5):
    """Compare hand-written gradients with (loss(w + eps) - loss(w - eps)) / (2 * eps)."""
    rng = np.random.default_rng(seed)
    p = init_params(rng)
    x, y = make_batch(rng, 4)
    _, g = loss_and_grads(p, x, y)
    worst = 0.0
    for name, array in p.items():
        for _ in range(6):                               # six random entries of each parameter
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


def generate(p, prompts):
    """Feed the letters and the separator, then let the model write N tokens, one at a time."""
    seq = np.concatenate([prompts, np.full((len(prompts), 1), SEP)], axis=1)
    for _ in range(N):
        logits, _ = forward(p, seq)
        next_token = logits[:, -1].argmax(axis=-1)       # greedy: take the most likely token
        seq = np.concatenate([seq, next_token[:, None]], axis=1)
    return seq


rng = np.random.default_rng(0)
x, y = make_batch(rng, 1)
print("The task. Input :", show(x[0]))
print("          Target:", show(y[0]), " (the same sequence, shifted one step left)")

print(f"\n1. Gradient check: largest relative error = {gradient_check():.1e}"
      "  (below 1e-6 means the hand-written backward pass is right)")

params = init_params(rng)
example = np.array([[2, 0, 5, 1, 4, 3]])                 # c a f b e d
attn_before = forward(params, generate(params, example)[:, :-1])[1][4][0]

print("\n2. Training with plain gradient descent on fresh random batches of 32 sequences")
for step in range(601):
    x, y = make_batch(rng, 32)
    loss, grads = loss_and_grads(params, x, y)
    for name in params:
        params[name] -= 1.0 * grads[name]                # w = w - learning_rate * gradient
    if step in (0, 25, 50, 100, 300, 600):
        print(f"  step {step:>3}: loss {loss:.4f}")
print(f"  (A model that guesses among the 8 letters would score log(8) = {np.log(8):.3f}.)")

print("\n3. Generation: 500 fresh random sequences, written one token at a time")
prompts = rng.integers(0, len(letters), (500, N))
written = generate(params, prompts)
correct = (written[:, N + 1:] == prompts[:, ::-1]).all(axis=1)
print(f"  sequences reversed perfectly: {correct.mean():.1%}")
for row in written[:3]:
    print("  ", show(row))

out = generate(params, example)
attn_after = forward(params, out[:, :-1])[1][4][0]
print("\n4. Where does each answer position look? (sequence:", show(out[0]) + ")")
for t in range(N, T):
    looked_at = attn_after[t].argmax()
    print(f"  to write answer letter {t - N + 1}, position {t:>2} puts {attn_after[t, looked_at]:.2f} "
          f"of its attention on position {looked_at} ('{show(out[0, looked_at:looked_at + 1])}')")

# --- Figure: the attention pattern before and after training --------------------------
labels = show(out[0, :-1]).split()
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, attn, title in zip(axes, (attn_before, attn_after), ("Before training", "After training")):
    image = ax.imshow(attn, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(T))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(T))
    ax.set_yticklabels(labels)
    ax.set_title(title)
    ax.set_xlabel("position looked at")
axes[0].set_ylabel("position doing the looking")
fig.colorbar(image, ax=axes, label="attention weight")
plt.show()
