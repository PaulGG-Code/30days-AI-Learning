"""
Day 12, Exercise 4: A full attention matrix

Your job: compute the attention weights for every output word of a short
translation, see how a "sharpness" factor changes them, and read off which
input word each output word is aligned with.
"""
import numpy as np

np.set_printoptions(precision=2, suppress=True)

# English "green tea" becomes French "thé vert": the word order is swapped.
source_words = ["I", "love", "green", "tea"]
target_words = ["j'", "adore", "le", "thé", "vert"]

# Hand-made vectors; the 4 dimensions loosely mean [person, feeling, colour, drink]
encoder_states = np.array([
    [1.0, 0.0, 0.0, 0.0],   # I
    [0.0, 1.0, 0.0, 0.0],   # love
    [0.0, 0.0, 1.0, 0.2],   # green
    [0.0, 0.0, 0.2, 1.0],   # tea
])
# One query per output word: what the decoder is looking for at that step
queries = np.array([
    [1.0, 0.0, 0.0, 0.0],   # j'
    [0.0, 1.0, 0.0, 0.0],   # adore
    [0.0, 0.0, 0.2, 0.6],   # le   (the article that goes with "thé")
    [0.0, 0.0, 0.0, 1.0],   # thé
    [0.0, 0.0, 1.0, 0.0],   # vert
])


def softmax(scores):
    exp = np.exp(scores - np.max(scores))
    return exp / exp.sum()


def attention_matrix(queries, states, sharpness):
    """One row of attention weights per output word."""
    # TODO: for each query, compute the scores (states @ query), multiply them
    #       by `sharpness`, apply softmax, and collect the rows in an array.
    return np.zeros((len(queries), len(states)))


for sharpness in [1, 5, 20]:
    matrix = attention_matrix(queries, encoder_states, sharpness)
    print(f"\nSharpness {sharpness}")
    print(f"{'':<8}" + "".join(f"{word:>7}" for word in source_words))
    for word, row in zip(target_words, matrix):
        print(f"{word:<8}" + "".join(f"{weight:>7.2f}" for weight in row))

print("\nAlignment (sharpness 5):")
matrix = attention_matrix(queries, encoder_states, 5)
# TODO: for each output word, print the input word with the largest weight
#       (np.argmax(row) gives the position of the largest value in a row)
