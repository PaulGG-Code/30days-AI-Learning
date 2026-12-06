"""
Day 11, Exercise 4: Solve analogies with vector arithmetic

"man is to king as woman is to ?" can be answered with arithmetic on word
vectors: king - man + woman lands near queen. Your job: implement analogy().
"""
import numpy as np

# Toy embeddings. The dimensions loosely mean: [royalty, male, female, young]
word_to_vec = {
    "king":     np.array([0.9, 0.9, 0.1, 0.1]),
    "queen":    np.array([0.9, 0.1, 0.9, 0.1]),
    "man":      np.array([0.1, 0.9, 0.1, 0.1]),
    "woman":    np.array([0.1, 0.1, 0.9, 0.1]),
    "prince":   np.array([0.9, 0.9, 0.1, 0.9]),
    "princess": np.array([0.9, 0.1, 0.9, 0.9]),
    "boy":      np.array([0.1, 0.9, 0.1, 0.9]),
    "girl":     np.array([0.1, 0.1, 0.9, 0.9]),
}


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def analogy(a, b, c):
    """Solve 'a is to b as c is to ?' and return the best matching word."""
    # TODO 1: build the target vector: vector(b) - vector(a) + vector(c)
    # TODO 2: go through every word in word_to_vec EXCEPT a, b and c, and
    #         compute its cosine similarity to the target
    # TODO 3: return the word with the highest similarity
    return "?"


print("man is to king as woman is to", analogy("man", "king", "woman"))
print("king is to prince as queen is to", analogy("king", "prince", "queen"))
print("girl is to boy as princess is to", analogy("girl", "boy", "princess"))
