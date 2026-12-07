"""
Lesson 39, Exercise 4: A trigram model by counting (two characters of context)

This extends exercise 3. The bigram model looks at ONE previous character.
Here you build a trigram model that looks at TWO, still by counting, and compare
the two on training and validation text.

The script runs as it is, but the "trigram" columns show the uniform-guess loss
until you fill in the TODOs.
"""
import numpy as np

text = """
the ship left the harbour at dawn. the sea was calm and the sky was grey. the captain stood at
the wheel and watched the waves. a gull followed the ship for an hour. the crew pulled the ropes
and raised the sail. the wind was strong and the ship was fast. at noon the sky was clear and the
sea was blue. the cook made soup and the crew ate on the deck. the captain looked at the chart
and marked the course. a storm came from the west in the evening. the waves were tall and the
wind was loud. the crew lowered the sail and tied the ropes. the ship rolled and the deck was
wet. at dawn the storm was gone and the sea was calm. the captain steered the ship to a small
island. the crew dropped the anchor near the shore. the sand was white and the water was warm.
a gull stood on the deck and watched the cook. the crew rowed a boat to the shore and found
fresh water. at noon the captain raised the anchor and the ship left the island. the wind was
fair and the course was clear. the crew sang on the deck in the evening. the sky was dark and
the stars were bright. the captain watched the stars and marked the chart. at dawn the crew saw
the harbour. the ship was home and the voyage was done.
"""
text = " ".join(text.split())

chars = sorted(set(text))
vocab_size = len(chars)
char_to_id = {c: i for i, c in enumerate(chars)}
data = np.array([char_to_id[c] for c in text])
n_train = int(0.85 * len(data))
train, val = data[:n_train], data[n_train:]
print(f"{len(train)} training tokens, {len(val)} validation tokens, vocabulary of {vocab_size}")

# Bigram: counts2[a, b] = how often b followed a.
counts2 = np.zeros((vocab_size, vocab_size))
np.add.at(counts2, (train[:-1], train[1:]), 1)

# Trigram: counts3[a, b, c] = how often c followed the two characters a, b.
counts3 = np.zeros((vocab_size, vocab_size, vocab_size))
# TODO 1: fill counts3. The three index arrays are train[:-2], train[1:-1] and train[2:]
#         (first character, second character, the character that follows them).
#         Use np.add.at exactly as in the bigram line above.

print(f"Bigram table:  {counts2.size:>6} cells, {int((counts2 > 0).sum()):>4} ever used "
      f"({(counts2 > 0).mean():.0%})")
print(f"Trigram table: {counts3.size:>6} cells, {int((counts3 > 0).sum()):>4} ever used "
      f"({(counts3 > 0).mean():.0%})")


def normalise(counts, pseudo_count):
    """Counts -> probabilities. The LAST axis (the next character) sums to 1."""
    smoothed = counts + pseudo_count
    return smoothed / smoothed.sum(axis=-1, keepdims=True)


def bigram_loss(probs, ids):
    return -np.log(probs[ids[:-1], ids[1:]]).mean()


def trigram_loss(probs, ids):
    # TODO 2: the same idea as bigram_loss, with two characters of context:
    #         look up probs[ids[:-2], ids[1:-1], ids[2:]] and return the mean of -log.
    return np.log(vocab_size)   # placeholder: the loss of a uniform guess


print("\npseudo-count   bigram train / val     trigram train / val")
for pseudo_count in (1.0, 0.1, 0.01):
    p2 = normalise(counts2, pseudo_count)
    p3 = normalise(counts3, pseudo_count)
    print(f"{pseudo_count:<12}   {bigram_loss(p2, train):.3f} / {bigram_loss(p2, val):.3f}"
          f"          {trigram_loss(p3, train):.3f} / {trigram_loss(p3, val):.3f}")

# TODO 3: sample 80 characters from the trigram model with pseudo-count 0.1.
#         Start from ids = [char_to_id["t"], char_to_id["h"]] and, in a loop, draw the next
#         id with rng.choice(vocab_size, p=p3[ids[-2], ids[-1]]), using
#         rng = np.random.default_rng(1). Print the text with "".join(chars[i] for i in ids).
