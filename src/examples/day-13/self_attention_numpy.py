"""
Day 13 Example: Self-Attention and Positional Encoding, Step by Step (numpy only)

The lesson describes self-attention in words: every word makes a Query, a Key and
a Value, scores are dot products of queries with keys, a softmax turns scores into
weights, and the output is a weighted sum of values.

This script does exactly that with small matrices so you can see every number.
The weights here are random (nothing is trained), so the attention pattern is not
meaningful yet. The point is the mechanics.
"""
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=2, suppress=True)
rng = np.random.default_rng(42)

words = ["the", "animal", "was", "too", "tired"]
seq_len = len(words)
d_model = 8  # size of every word vector

# 1. Word embeddings: one vector per word (random here, learned in a real model)
embeddings = rng.normal(size=(seq_len, d_model))


# 2. Positional encoding: a fixed pattern of sines and cosines, one row per position
def positional_encoding(length, dim):
    positions = np.arange(length)[:, None]          # 0, 1, 2, ... as a column
    pair_index = np.arange(0, dim, 2)[None, :]      # 0, 2, 4, ... as a row
    angles = positions / (10000 ** (pair_index / dim))
    encoding = np.zeros((length, dim))
    encoding[:, 0::2] = np.sin(angles)              # even columns
    encoding[:, 1::2] = np.cos(angles)              # odd columns
    return encoding


def softmax(scores):
    scores = scores - scores.max(axis=-1, keepdims=True)  # for numerical stability
    exp = np.exp(scores)
    return exp / exp.sum(axis=-1, keepdims=True)


# 3. The three learned matrices that turn a word vector into its query, key and value
W_query = rng.normal(size=(d_model, d_model))
W_key = rng.normal(size=(d_model, d_model))
W_value = rng.normal(size=(d_model, d_model))


def self_attention(x):
    """Scaled dot-product self-attention for one sequence x of shape (seq_len, d_model)."""
    Q = x @ W_query
    K = x @ W_key
    V = x @ W_value
    scores = Q @ K.T / np.sqrt(K.shape[-1])  # how well each query matches each key
    weights = softmax(scores)                # each row sums to 1
    output = weights @ V                     # weighted sum of the values
    return output, weights


x = embeddings + positional_encoding(seq_len, d_model)
output, weights = self_attention(x)

print("Attention weights (row = word doing the looking, column = word looked at):")
print("         " + "".join(f"{w:>8}" for w in words))
for word, row in zip(words, weights):
    print(f"{word:>8} " + "".join(f"{value:8.2f}" for value in row))
print("\nEach row sums to:", weights.sum(axis=1))
print("Input shape:", x.shape, "-> output shape:", output.shape)

# 4. Why positional encoding matters: without it, attention cannot see word order.
order = [4, 1, 2, 3, 0]  # swap the first and last word
shuffled_words = [words[i] for i in order]

out_plain, _ = self_attention(embeddings)
out_plain_shuffled, _ = self_attention(embeddings[order])
same_without_positions = np.allclose(out_plain[order], out_plain_shuffled)

x_shuffled = embeddings[order] + positional_encoding(seq_len, d_model)
out_shuffled, _ = self_attention(x_shuffled)
same_with_positions = np.allclose(output[order], out_shuffled)

print(f"\nOriginal order: {' '.join(words)}")
print(f"Shuffled order: {' '.join(shuffled_words)}")
print("Without positions, does each word get the same output in both orders?", same_without_positions)
print("With positions,    does each word get the same output in both orders?", same_with_positions)
print("So only the positional encoding tells the model that the order changed.")

# 5. Draw the attention weights as a heatmap
plt.figure(figsize=(5, 4))
plt.imshow(weights, cmap="viridis", vmin=0, vmax=1)
plt.colorbar(label="attention weight")
plt.xticks(range(seq_len), words)
plt.yticks(range(seq_len), words)
plt.xlabel("word looked at (key)")
plt.ylabel("word doing the looking (query)")
plt.title("Self-attention weights (untrained)")
plt.tight_layout()
plt.show()
