"""
Day 15, Exercise 3: Build a next-word predictor by counting

"Training" the simplest language model means counting which word follows which.
Fill in the TODOs, then ask the model what comes after "the" and after "sat".
"""
from collections import Counter, defaultdict

text = (
    "the cat sat on the mat . the dog sat on the rug . "
    "the cat saw the dog . the dog saw the cat ."
)
tokens = text.split()

next_counts = defaultdict(Counter)
# TODO 1: go through the tokens in pairs (each token and the one after it) and
#         add 1 to next_counts[current][following] for every pair.
#         Hint: zip(tokens, tokens[1:]) gives you the pairs.


def next_word_probabilities(word):
    """Return a dict {next_word: probability} for the words seen after `word`."""
    counts = next_counts[word]
    # TODO 2: divide each count by the total of all counts for this word.
    return {}  # placeholder


for word in ["the", "sat"]:
    probabilities = next_word_probabilities(word)
    ranked = sorted(probabilities.items(), key=lambda pair: (-pair[1], pair[0]))
    print(f'After "{word}":', ", ".join(f"{w} {p:.2f}" for w, p in ranked) or "(nothing yet)")
