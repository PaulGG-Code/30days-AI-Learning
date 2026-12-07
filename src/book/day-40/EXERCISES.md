These exercises practise the two things that make attention work in a language model: what each position is allowed to see, and how to tell when it has seen too much.

## Exercise 1: Counting the scores

A model has a context length of 1,000 tokens, 12 blocks and 8 attention heads per block. For one full-length sequence, how many attention scores (query-key dot products) does one head compute, and how many does the whole model compute? You then double the context length to 2,000 tokens. What happens to those numbers, and what happens to the number of *parameters* in the attention layers?

<details>
<summary>Show answer</summary>

One head compares every position with every position: `1,000 * 1,000 = 1,000,000` scores. (The causal mask discards the half above the diagonal, but the simple implementation still computes the full table.) The whole model has `12 * 8 = 96` heads, so 96,000,000 scores for one sequence.

Doubling the context length to 2,000 gives `2,000 * 2,000 = 4,000,000` scores per head and 384,000,000 in total: four times as many, not twice. Cost and memory grow with the square of the sequence length. This is the main practical limit on context length.

The number of parameters in the attention layers does not change at all. The query, key, value and output matrices have sizes that depend only on `d_model`, not on the sequence length, because the same matrices are applied at every position. The only parameters that depend on the context length are the position embeddings, if the model uses a learned table: it needs 1,000 more rows.

</details>

## Exercise 2: Which part is missing?

Three small transformers each have one part removed: the causal mask, the positional information, or the residual connections. Match each symptom to the missing part and explain your reasoning.

(a) A one-block model gives exactly the same prediction for the token after "dog bites man ." as for the token after "man bites dog ."

(b) The training loss drops to almost zero within a few hundred steps, far below anything a sensible model could reach on this text, yet the text the model generates is poor.

(c) With 2 blocks the model learns. With 24 blocks, built the same way, the loss barely moves from its starting value.

<details>
<summary>Show answer</summary>

**(a) Positional information is missing.** Both sentences end in the same token, the full stop, and the tokens it can look back at are the same set: dog, bites, man. Attention is a weighted average, and an average does not depend on the order of the things being averaged. With no position vectors added, the last position asks the same question, sees the same keys and values, and so produces the same output. The model cannot tell who bit whom. (With several blocks and a causal mask, a model can recover a little order information indirectly, because each earlier position has seen a different set of tokens. It is a weak signal compared with being told the positions.)

**(b) The causal mask is missing.** Each position is trained to predict the next token, and without the mask the next token is visible: it is sitting one place to the right. The model learns to copy it, and the loss falls to almost zero. When the model generates, the next token has not been written yet, so the trick it learned is useless. A loss that is too good to be true is the classic sign of a leak. Exercise 4 shows this happening.

**(c) The residual connections are missing.** Without them, the signal on the way forward and the gradient on the way back must pass through every attention and feed-forward layer in turn, and after 24 of them little useful gradient reaches the early blocks. With residual connections, each block adds to a running total, and the gradient has a direct path through the additions to every block. Two blocks are shallow enough to train either way.

</details>

## Exercise 3: Add the causal mask

Open the "Run it" tab and pick `exercise_3_causal_mask.py` from the file list. It runs single-head self-attention on a six-word sentence with no causal mask, and three checks at the bottom report the damage: weight on future words, row sums, and a leak test. Add the mask (TODO 1).

You are done when the weights above the diagonal all print as 0.00, check 1 reports 0.0, every row still sums to 1, and the leak test prints `Passed!`. Then try TODO 2, the tempting wrong way, and work out which checks fail.

<details>
<summary>Show answer</summary>

```python
import numpy as np

rng = np.random.default_rng(7)
words = ["the", "apprentice", "followed", "the", "old", "map"]
T, d = len(words), 8

x = rng.normal(size=(T, d))            # one vector per word (random: nothing is trained)
W_query = rng.normal(size=(d, d))
W_key = rng.normal(size=(d, d))
W_value = rng.normal(size=(d, d))


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def attention(x):
    Q, K, V = x @ W_query, x @ W_key, x @ W_value
    scores = Q @ K.T / np.sqrt(d)
    # The causal mask goes on the SCORES, before the softmax: True above the diagonal = the future.
    future = np.triu(np.ones((len(x), len(x))), k=1).astype(bool)
    scores = np.where(future, -1e9, scores)
    weights = softmax(scores)
    return weights @ V, weights


output, weights = attention(x)

print("Attention weights (row = word looking, column = word looked at):")
print(" " * 11 + "".join(f"{w[:7]:>8}" for w in words))
for word, row in zip(words, weights):
    print(f"{word:>10} " + "".join(f"{value:8.2f}" for value in row))

print("\nCheck 1: total weight on future words:", round(float(np.triu(weights, k=1).sum()), 6))
print("Check 2: every row sums to:", weights.sum(axis=1).round(6))

# Check 3, the leak test: change only the LAST word and see which outputs move.
x_changed = x.copy()
x_changed[-1] = rng.normal(size=d)
output_changed, _ = attention(x_changed)
moved = np.abs(output_changed - output).max(axis=1)
print("Check 3: change in each position's output after replacing the last word:")
print("        ", " ".join(f"{m:.2f}" for m in moved))
print("Passed!" if moved[:-1].max() < 1e-9 else "Leak: earlier positions can see the last word.")
```

Output:

```text
Attention weights (row = word looking, column = word looked at):
                the apprent followe     the     old     map
       the     1.00    0.00    0.00    0.00    0.00    0.00
apprentice     0.07    0.93    0.00    0.00    0.00    0.00
  followed     0.00    0.00    1.00    0.00    0.00    0.00
       the     0.00    0.00    0.78    0.22    0.00    0.00
       old     0.00    0.00    0.99    0.01    0.00    0.00
       map     0.01    0.06    0.00    0.00    0.00    0.92

Check 1: total weight on future words: 0.0
Check 2: every row sums to: [1. 1. 1. 1. 1. 1.]
Check 3: change in each position's output after replacing the last word:
         0.00 0.00 0.00 0.00 0.00 5.33
Passed!
```

The mask is applied to the scores, before the softmax. A score of -1e9 becomes a weight of zero, and the softmax shares out the whole weight of 1 among the positions that are allowed. The first word has nobody else to look at, so it puts 1.00 on itself.

TODO 2, zeroing the weights after the softmax, fails two of the three checks. Check 1 passes (the future weights are zero), but check 2 fails: the rows no longer sum to 1, because the weight that was removed is not given back to the remaining positions (the first row sums to about 0.03). More surprisingly, check 3 fails too: earlier outputs still change a little when the last word changes. The softmax divided by a total that included the future scores, so the future still influences the weights that survive. Zeroing the result afterwards hides the leak without closing it.

</details>

## Exercise 4: Spot the leak

Open the "Run it" tab and pick `exercise_4_spot_the_leak.py`. It extends the lesson's reversal example: the same one-head model, but every position is now scored on its next token, as in a real language model, and the causal mask from exercise 3 has gone missing. Run it first and read the output: the model predicts *random* letters with 100% accuracy, which no honest model can do.

Complete TODO 1 (the generation loop) and run it to see what the leaky model does when it has to write. Then complete TODO 2 (the mask) and run it again. You are done when the accuracy on random letters is close to chance (12.5%) and more than 98% of the generated sequences are reversed perfectly.

<details>
<summary>Show answer</summary>

```python
import numpy as np

letters = "abcdefgh"
SEP = len(letters)             # id of the separator token "|"
vocab_size = len(letters) + 1
N = 6                          # letters per sequence
T = 2 * N                      # tokens the model reads
d_model = 16


def causal_mask(t):
    # 0 where looking is allowed, a huge negative number above the diagonal (the future)
    return np.triu(np.full((t, t), -1e9), k=1)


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
    for _ in range(N):
        logits, _ = forward(p, seq)
        next_token = logits[:, -1].argmax(axis=-1)
        seq = np.concatenate([seq, next_token[:, None]], axis=1)
    return seq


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
```

Output:

```text
step    0: training loss 2.514
step  500: training loss 0.977
step 1000: training loss 0.960
step 1500: training loss 0.940

Predicting the next RANDOM letter (positions 0-4). Nobody can do this honestly:
  loss 2.144 (log(8) = 2.079)   accuracy 11.9% (chance 12.5%)
Predicting the answer letters (positions 6-11):
  loss 0.123   accuracy 99.9%

Generation, one token at a time: 99.2% of 500 sequences reversed perfectly
```

For comparison, this is the output after TODO 1 alone, with the mask still missing:

```text
step    0: training loss 2.481
step  500: training loss 0.000
step 1000: training loss 0.000
step 1500: training loss 0.000

Predicting the next RANDOM letter (positions 0-4). Nobody can do this honestly:
  loss 0.000 (log(8) = 2.079)   accuracy 100.0% (chance 12.5%)
Predicting the answer letters (positions 6-11):
  loss 0.000   accuracy 100.0%

Generation, one token at a time: 77.6% of 500 sequences reversed perfectly
```

Read the two runs side by side.

Without the mask the training loss is 0.000 and the model "predicts" the random letters perfectly. It is not predicting anything: position 2 can see position 3, which holds the answer. In generation that position does not exist yet, and only 77.6% of the sequences come out right. The model partly learned the real rule and partly learned to peek, and nothing in the training loss could tell the two apart.

With the mask the training loss settles near 0.94, which looks worse and is correct. Five of the twelve scored positions ask for a random letter, and the best any model can do there is `log(8) = 2.079` each: `5 * 2.079 / 12` is about 0.87 before the model has made a single mistake of its own. Accuracy on the random letters is at chance, as it must be, and generation is at 99.2%.

Two lessons. A loss far better than the task allows means information is leaking from the answer into the input. And the number that matters is measured the way the model will be used: here, by generating.

</details>
