"""
Lesson 40, Exercise 4: Spot the leak

This is the lesson's reversal model (one attention head), with two changes:
  - like a real language model, EVERY position is scored on its next token,
    including the first six letters, which are random and cannot be predicted;
  - the causal mask is missing.

The script runs as it is. Read what it prints: the model "predicts" random letters
perfectly. That is impossible, so something is leaking. Find out what the leak costs
when the model has to generate (TODO 1), then close it (TODO 2).
"""
import numpy as np

letters = "abcdefgh"
SEP = len(letters)             # id of the separator token "|"
vocab_size = len(letters) + 1
N = 6                          # letters per sequence
T = 2 * N                      # tokens the model reads
d_model = 16


def causal_mask(t):
    # TODO 2: return the causal mask: a (t, t) matrix that is 0 where looking is allowed and
    #         a huge negative number (-1e9) above the diagonal, where the future is.
    #         np.triu(np.full((t, t), -1e9), k=1) builds exactly that.
    return np.zeros((t, t))   # placeholder: no mask at all, every position sees everything


def make_batch(rng, batch_size):
    seq = rng.integers(0, len(letters), (batch_size, N))
    full = np.concatenate([seq, np.full((batch_size, 1), SEP), seq[:, ::-1]], axis=1)
    return full[:, :-1], full[:, 1:]


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def forward(p, x):
    t = x.shape[1]
    X = p["tok"][x] + p["pos"][:t]
    Q, K, V = X @ p["Wq"], X @ p["Wk"], X @ p["Wv"]
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d_model) + causal_mask(t)
    A = softmax(scores)
    H = X + A @ V
    return H @ p["Wout"], (X, Q, K, V, A, H)


def loss_and_grads(p, x, y):
    """Like a real language model: EVERY position is scored on its next token."""
    logits, (X, Q, K, V, A, H) = forward(p, x)
    rows, cols = np.arange(len(x))[:, None], np.arange(T)[None, :]
    probs = softmax(logits)
    loss = -np.log(probs[rows, cols, y]).mean()
    probs[rows, cols, y] -= 1
    dlogits = probs / y.size
    flat = lambda a: a.reshape(-1, a.shape[-1])
    g = {"Wout": flat(H).T @ flat(dlogits)}
    dH = dlogits @ p["Wout"].T
    dX = dH.copy()
    dA = dH @ V.transpose(0, 2, 1)
    dV = A.transpose(0, 2, 1) @ dH
    dscores = A * (dA - (dA * A).sum(axis=-1, keepdims=True))
    dQ = dscores @ K / np.sqrt(d_model)
    dK = dscores.transpose(0, 2, 1) @ Q / np.sqrt(d_model)
    g["Wq"], g["Wk"], g["Wv"] = flat(X).T @ flat(dQ), flat(X).T @ flat(dK), flat(X).T @ flat(dV)
    dX += dQ @ p["Wq"].T + dK @ p["Wk"].T + dV @ p["Wv"].T
    g["pos"] = dX.sum(axis=0)
    g["tok"] = np.zeros_like(p["tok"])
    np.add.at(g["tok"], x, dX)
    return loss, g


def generate(p, prompts):
    """Letters + separator in, then N tokens written one at a time (greedy)."""
    seq = np.concatenate([prompts, np.full((len(prompts), 1), SEP)], axis=1)
    # TODO 1: write the generation loop. Repeat N times:
    #           logits, _ = forward(p, seq)                    # run the model on everything so far
    #           next_token = logits[:, -1].argmax(axis=-1)     # most likely token after the LAST position
    #           seq = np.concatenate([seq, next_token[:, None]], axis=1)   # append it
    #         then return seq. Delete the placeholder line below.
    return np.concatenate([seq, np.zeros((len(prompts), N), dtype=int)], axis=1)   # placeholder: writes "a a a a a a"


rng = np.random.default_rng(0)
scale = d_model ** -0.5
params = {
    "tok": rng.normal(0, 0.5, (vocab_size, d_model)), "pos": rng.normal(0, 0.5, (T, d_model)),
    "Wq": rng.normal(0, scale, (d_model, d_model)), "Wk": rng.normal(0, scale, (d_model, d_model)),
    "Wv": rng.normal(0, scale, (d_model, d_model)), "Wout": rng.normal(0, scale, (d_model, vocab_size)),
}

for step in range(1501):
    x, y = make_batch(rng, 32)
    loss, grads = loss_and_grads(params, x, y)
    learning_rate = 1.0 if step < 1000 else 0.3
    for name in params:
        params[name] -= learning_rate * grads[name]
    if step % 500 == 0:
        print(f"step {step:>4}: training loss {loss:.3f}")

# Score a fresh batch position by position.
x, y = make_batch(rng, 500)
probs = softmax(forward(params, x)[0])
rows, cols = np.arange(len(x))[:, None], np.arange(T)[None, :]
loss_at = -np.log(probs[rows, cols, y]).mean(axis=0)
right_at = (probs.argmax(axis=-1) == y).mean(axis=0)
print("\nPredicting the next RANDOM letter (positions 0-4). Nobody can do this honestly:")
print(f"  loss {loss_at[:N - 1].mean():.3f} (log(8) = {np.log(8):.3f})   accuracy {right_at[:N - 1].mean():.1%} (chance 12.5%)")
print("Predicting the answer letters (positions 6-11):")
print(f"  loss {loss_at[N:].mean():.3f}   accuracy {right_at[N:].mean():.1%}")

prompts = rng.integers(0, len(letters), (500, N))
written = generate(params, prompts)
perfect = (written[:, N + 1:] == prompts[:, ::-1]).all(axis=1).mean()
print(f"\nGeneration, one token at a time: {perfect:.1%} of 500 sequences reversed perfectly")
