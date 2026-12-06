"""
Day 17, Exercise 4: Temperature and top-p on a next-word distribution

A model has just read "The weather today is" and gives these probabilities for
the next word. Implement the two controls from the lesson and see which words
remain possible.
"""
import numpy as np

words = np.array(["sunny", "cloudy", "rainy", "windy", "purple", "delicious"])
probabilities = np.array([0.40, 0.25, 0.20, 0.10, 0.03, 0.02])


def apply_temperature(probabilities, temperature):
    """Low temperature sharpens the distribution, high temperature flattens it."""
    # TODO 1: raise the probabilities to the power 1 / temperature and
    #         rescale them so they sum to 1.
    return probabilities  # placeholder


def top_p_filter(probabilities, p):
    """Keep the smallest set of most likely words whose probabilities add up to
    at least p, set all others to 0, and rescale so the result sums to 1."""
    # TODO 2: go through the words from most to least likely, keep adding words
    #         until the running total reaches p, zero out the rest, rescale.
    #         Hint: np.argsort(-probabilities) gives the order.
    return probabilities  # placeholder


def describe(probabilities):
    return ", ".join(f"{w} {q:.2f}" for w, q in zip(words, probabilities) if q > 0)


print("original:        ", describe(probabilities))
print("temperature 0.5: ", describe(apply_temperature(probabilities, 0.5)))
print("temperature 2.0: ", describe(apply_temperature(probabilities, 2.0)))
print("top-p 0.8:       ", describe(top_p_filter(probabilities, 0.8)))

rng = np.random.default_rng(0)
filtered = top_p_filter(apply_temperature(probabilities, 2.0), 0.8)
print("10 samples at temperature 2.0 with top-p 0.8:", " ".join(rng.choice(words, size=10, p=filtered)))
