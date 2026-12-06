"""
Day 11, Exercise 3: Measure how similar two words are

Your job: implement cosine similarity, then use it to find the nearest
neighbours of a word in a tiny hand-made embedding table.
"""
import numpy as np

# Toy 3-number embeddings. The dimensions loosely mean:
# [royalty, animal, food]
word_to_vec = {
    "king":   np.array([0.9, 0.1, 0.0]),
    "queen":  np.array([0.8, 0.2, 0.1]),
    "throne": np.array([0.7, 0.0, 0.0]),
    "cat":    np.array([0.1, 0.9, 0.2]),
    "dog":    np.array([0.0, 0.8, 0.3]),
    "apple":  np.array([0.0, 0.1, 0.9]),
    "bread":  np.array([0.1, 0.0, 0.8]),
}


def cosine_similarity(a, b):
    """Cosine of the angle between two vectors."""
    # TODO: divide the dot product of a and b by the product of their lengths.
    #       np.dot(a, b) gives the dot product, np.linalg.norm(a) the length.
    return 0.0


def most_similar(word, top_n=2):
    """Return the top_n other words closest to `word`, with their similarity."""
    # TODO: compute the cosine similarity between `word` and every OTHER word,
    #       sort from most to least similar, and return the first top_n as a
    #       list of (other_word, similarity rounded to 2 decimals) pairs.
    return []


print("king vs queen:", round(float(cosine_similarity(word_to_vec["king"], word_to_vec["queen"])), 2))
print("king vs apple:", round(float(cosine_similarity(word_to_vec["king"], word_to_vec["apple"])), 2))
for word in ["king", "cat", "apple"]:
    print(f"Most similar to {word}: {most_similar(word)}")
