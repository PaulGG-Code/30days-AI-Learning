"""
Day 16, Exercise 3: Build the causal mask of a decoder

A decoder-only model may only look at the current word and the words before it.
Build the mask that enforces this and apply it to a table of attention scores.
"""
import numpy as np

np.set_printoptions(precision=2, suppress=True)

words = ["once", "upon", "a", "time"]
n = len(words)

# Raw attention scores before softmax (all equal here, to make the effect easy to see)
scores = np.ones((n, n))


def causal_mask(n):
    """Return an n x n table of True/False: True where looking is ALLOWED."""
    # TODO 1: row i may look at columns 0..i. Hint: np.tril(np.ones((n, n))) == 1
    return np.ones((n, n), dtype=bool)  # placeholder: everything allowed


def masked_attention_weights(scores, mask):
    # TODO 2: set the scores of forbidden positions to -np.inf
    #         (hint: np.where(mask, scores, -np.inf)) before the softmax below.
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


mask = causal_mask(n)
print("Mask (1 = may look):")
print(mask.astype(int))
print("Attention weights:")
print(masked_attention_weights(scores, mask))
