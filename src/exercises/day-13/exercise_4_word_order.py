"""
Day 13, Exercise 4: Show that attention is blind to word order without positions

attention() and positional_encoding() are given. Your job is the experiment at
the bottom: feed the same words in two different orders and compare the output
that the word "dog" receives, first without and then with positional encoding.
"""
import numpy as np

np.set_printoptions(precision=2, suppress=True)
rng = np.random.default_rng(1)
d_model = 4

vocabulary = ["dog", "bites", "man"]
embedding = {word: rng.normal(size=d_model) for word in vocabulary}
W_query = rng.normal(size=(d_model, d_model))
W_key = rng.normal(size=(d_model, d_model))
W_value = rng.normal(size=(d_model, d_model))


def attention(x):
    Q, K, V = x @ W_query, x @ W_key, x @ W_value
    scores = Q @ K.T / np.sqrt(d_model)
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return (exp / exp.sum(axis=1, keepdims=True)) @ V


def positional_encoding(length, dim):
    positions = np.arange(length)[:, None]
    pair_index = np.arange(0, dim, 2)[None, :]
    angles = positions / (10000 ** (pair_index / dim))
    encoding = np.zeros((length, dim))
    encoding[:, 0::2] = np.sin(angles)
    encoding[:, 1::2] = np.cos(angles)
    return encoding


def embed(sentence):
    """Stack the word vectors of a sentence into a matrix, one row per word."""
    return np.array([embedding[word] for word in sentence])


sentence_a = ["dog", "bites", "man"]
sentence_b = ["man", "bites", "dog"]

# TODO 1: run attention(embed(...)) on both sentences WITHOUT positional encoding.
#         Store the output row that belongs to "dog" in each sentence
#         (row 0 in sentence_a, row 2 in sentence_b).
dog_a_plain = np.zeros(d_model)  # placeholder
dog_b_plain = np.ones(d_model)   # placeholder

# TODO 2: do the same again, but add positional_encoding(3, d_model) to embed(...)
#         before calling attention().
dog_a_pos = np.zeros(d_model)    # placeholder
dog_b_pos = np.zeros(d_model)    # placeholder

print("Without positions, 'dog' gets the same output in both sentences:",
      np.allclose(dog_a_plain, dog_b_plain))
print("With positions,    'dog' gets the same output in both sentences:",
      np.allclose(dog_a_pos, dog_b_pos))
