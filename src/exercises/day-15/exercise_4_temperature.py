"""
Day 15, Exercise 4: Temperature and text generation

The next-word probabilities after "the" are given (from Exercise 3).
Part 1: write apply_temperature() so that a low temperature sharpens the
        distribution and a high temperature flattens it.
Part 2: use it to sample 12 next words at each temperature and compare.
"""
import numpy as np

words = ["cat", "dog", "mat", "rug"]
probabilities = np.array([0.375, 0.375, 0.125, 0.125])


def apply_temperature(probabilities, temperature):
    """Return new probabilities: p ** (1 / temperature), rescaled to sum to 1."""
    # TODO 1: raise each probability to the power 1 / temperature,
    #         then divide by the sum so the result adds up to 1.
    return probabilities  # placeholder: temperature has no effect


def sample_words(temperature, how_many, seed):
    rng = np.random.default_rng(seed)
    # TODO 2: get the adjusted probabilities with apply_temperature() and draw
    #         `how_many` words with rng.choice(words, size=how_many, p=...).
    return ["?"] * how_many  # placeholder


for temperature in (0.2, 1.0, 5.0):
    adjusted = apply_temperature(probabilities, temperature)
    shown = ", ".join(f"{w} {p:.2f}" for w, p in zip(words, adjusted))
    print(f"temperature {temperature}: {shown}")
    print("   samples:", " ".join(sample_words(temperature, 12, seed=0)))
