"""
Lesson 40, Exercise 3: Add the causal mask

Below is single-head self-attention for a six-word sentence, WITHOUT a causal mask:
every word can look at every other word, including the ones that come after it.
Three checks at the bottom show the problem. The script runs as it is and reports a leak.
Your job is to add the mask so that all three checks come out right.
"""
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
    # TODO 1: add the causal mask here, BEFORE the softmax. Position i may look at positions
    #         0..i only. Build a True/False matrix that is True above the diagonal:
    #             future = np.triu(np.ones((len(x), len(x))), k=1).astype(bool)
    #         and replace the scores there by a huge negative number:
    #             scores = np.where(future, -1e9, scores)
    # TODO 2 (after it works): try the tempting wrong way instead. Leave the scores alone and
    #         set the weights to 0 AFTER the softmax (weights = np.where(future, 0, weights)).
    #         Which of the three checks below fails now, and why?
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
