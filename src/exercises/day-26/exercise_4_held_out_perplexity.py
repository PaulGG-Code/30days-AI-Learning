"""
Day 26, Exercise 4: Evaluate a language model on held-out text

Perplexity answers: "on average, how many characters is the model torn between
at each step?" Lower is better. You compute it for the counting model from
exercise 3 on three texts: the text it trained on, new text of the same kind,
and the same new text with its characters shuffled.

The script runs as it is, but perplexity() returns a placeholder 0.0.
"""
import math
import random

TEXT = (
    "the explorer walked to the river and watched the water run to the sea. "
    "the apprentice asked the explorer where the river began. "
    "the river began in the mountains where the snow melted in the sun. "
    "the explorer and the apprentice walked to the mountains to see the snow. "
    "the sun was warm and the water was cold and the path was long. "
    "the apprentice learned that the sea and the snow and the river were the same water. "
    "the explorer smiled and said that the path to the sea began in the mountains. "
)

TRAIN_TEXT = TEXT
HELD_OUT_TEXT = (
    "the apprentice climbed the long path and saw the cold snow melt. "
    "the old explorer said the warm sun made the river run. "
)
SCRAMBLED_TEXT = "".join(random.Random(0).sample(HELD_OUT_TEXT, len(HELD_OUT_TEXT)))
VOCAB = sorted(set(TRAIN_TEXT + HELD_OUT_TEXT))

# --- Training (the solution to exercise 3) -------------------------------------
counts = {}
for first, second in zip(TRAIN_TEXT, TRAIN_TEXT[1:]):
    counts.setdefault(first, {})
    counts[first][second] = counts[first].get(second, 0) + 1

def probability(first, second):
    """P(second | first) with add-one smoothing, so unseen pairs never get probability 0."""
    following = counts.get(first, {})
    return (following.get(second, 0) + 1) / (sum(following.values()) + len(VOCAB))

def perplexity(text):
    # TODO 1: for every pair of neighbouring characters in text, add up
    #         math.log(probability(first, second)).
    # TODO 2: divide the total by the number of pairs to get the average log-probability.
    # TODO 3: return math.exp(-average).
    return 0.0

print(f"Vocabulary size: {len(VOCAB)} characters")
print(f"A model that guesses blindly would score: {len(VOCAB):.1f}")
print(f"Perplexity on the training text:  {perplexity(TRAIN_TEXT):.2f}")
print(f"Perplexity on held-out text:      {perplexity(HELD_OUT_TEXT):.2f}")
print(f"Perplexity on scrambled text:     {perplexity(SCRAMBLED_TEXT):.2f}")
