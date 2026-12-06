"""
Day 16 Example: Bidirectional vs Causal Attention (numpy only)

Encoder-only models (the BERT family) and decoder-only models (the GPT family) use
the same self-attention from Day 13. The one difference that matters most is which
words each word is allowed to look at:

  - encoder (bidirectional): every word sees every word, left and right
  - decoder (causal):        every word sees only itself and the words before it

The decoder gets this from a mask applied to the attention scores. This script
shows the mask and proves what it does with a small experiment.
"""
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=2, suppress=True)
rng = np.random.default_rng(0)

words = ["the", "cat", "sat", "on", "the", "mat"]
seq_len = len(words)
d_model = 8

x = rng.normal(size=(seq_len, d_model))          # stand-in word vectors
W_query = rng.normal(size=(d_model, d_model)) * 0.4   # random, untrained weights
W_key = rng.normal(size=(d_model, d_model)) * 0.4
W_value = rng.normal(size=(d_model, d_model)) * 0.4


def softmax(scores):
    scores = scores - scores.max(axis=-1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=-1, keepdims=True)


def attention(x, causal):
    Q, K, V = x @ W_query, x @ W_key, x @ W_value
    scores = Q @ K.T / np.sqrt(d_model)
    if causal:
        # True above the diagonal = "this is a future word, do not look"
        future = np.triu(np.ones((len(x), len(x)), dtype=bool), k=1)
        scores = np.where(future, -np.inf, scores)   # softmax turns -inf into weight 0
    weights = softmax(scores)
    return weights @ V, weights


def show(title, weights):
    print(title)
    print("       " + "".join(f"{w:>6}" for w in words))
    for word, row in zip(words, weights):
        print(f"{word:>6} " + "".join(f"{value:6.2f}" for value in row))
    print()


out_bi, weights_bi = attention(x, causal=False)
out_causal, weights_causal = attention(x, causal=True)

show("Bidirectional attention (encoder, BERT-style): every row uses every column", weights_bi)
show("Causal attention (decoder, GPT-style): zeros above the diagonal", weights_causal)

# Experiment: replace the LAST word and see which outputs change.
x_changed = x.copy()
x_changed[-1] = rng.normal(size=d_model)   # "mat" becomes some other word

changed_bi, _ = attention(x_changed, causal=False)
changed_causal, _ = attention(x_changed, causal=True)


def positions_that_changed(before, after):
    return [words[i] + f"[{i}]" for i in range(seq_len) if not np.allclose(before[i], after[i])]


print("Replace the last word, then check which positions get a different output:")
print("  bidirectional:", ", ".join(positions_that_changed(out_bi, changed_bi)))
print("  causal:       ", ", ".join(positions_that_changed(out_causal, changed_causal)))
print()
print("With the causal mask, earlier positions cannot be influenced by later words.")
print("That is what lets a decoder be trained to predict the next word without")
print("peeking at it, and then generate text one word at a time. An encoder uses")
print("both sides, which helps it understand a text it has been given in full.")

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, weights, title in [
    (axes[0], weights_bi, "Bidirectional (encoder)"),
    (axes[1], weights_causal, "Causal (decoder)"),
]:
    ax.imshow(weights, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(seq_len))
    ax.set_xticklabels(words)
    ax.set_yticks(range(seq_len))
    ax.set_yticklabels(words)
    ax.set_xlabel("word looked at")
    ax.set_title(title)
axes[0].set_ylabel("word doing the looking")
plt.tight_layout()
plt.show()
