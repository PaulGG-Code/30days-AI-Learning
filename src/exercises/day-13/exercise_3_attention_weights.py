"""
Day 13, Exercise 3: Compute self-attention yourself

Fill in the two TODOs so that attention() does scaled dot-product attention:
scores = Q . K^T / sqrt(d), weights = softmax(scores), output = weights . V
"""
import numpy as np

np.set_printoptions(precision=2, suppress=True)

words = ["cats", "chase", "mice"]

# Tiny hand-made vectors (2 numbers per word) so you can check the maths by hand.
Q = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])   # queries, one row per word
K = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])   # keys
V = np.array([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]]) # values


def softmax(scores):
    # TODO 1: turn each ROW of scores into positive numbers that sum to 1.
    # Hint: np.exp(scores), then divide by the row sums (axis=1, keepdims=True).
    return np.ones_like(scores) / scores.shape[1]  # placeholder: equal weights


def attention(Q, K, V):
    d = K.shape[1]
    # TODO 2: compute the scores: every query with every key, divided by sqrt(d).
    scores = np.zeros((len(Q), len(K)))  # placeholder
    weights = softmax(scores)
    output = weights @ V
    return weights, output


weights, output = attention(Q, K, V)
print("Attention weights (rows = cats, chase, mice):")
print(weights)
print("Row sums:", weights.sum(axis=1))
print("Output vectors:")
print(output)
