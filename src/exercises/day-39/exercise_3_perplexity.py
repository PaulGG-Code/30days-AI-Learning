"""
Lesson 39, Exercise 3: Measure the surprise of a bigram model

A new small text (a sea voyage) and a bigram count table are ready for you.
Your job is to turn the counts into probabilities and to measure the model:
average surprise (cross-entropy loss) and perplexity, on training and validation text.

The script runs as it is, but it prints placeholder losses of 0.000 until you
fill in the TODOs.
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

# counts[a, b] = how many times character b followed character a in the training text
counts = np.zeros((vocab_size, vocab_size))
np.add.at(counts, (train[:-1], train[1:]), 1)

unseen = int((counts[val[:-1], val[1:]] == 0).sum())
print(f"Validation pairs that never occur in the training text: {unseen}")


def bigram_probabilities(pseudo_count):
    # TODO 1: add pseudo_count to every cell of `counts`, then divide each row by its
    #         row total so that every row sums to 1. Return the new table.
    #         (Hint: .sum(axis=1, keepdims=True) gives the row totals.)
    return np.full((vocab_size, vocab_size), 1.0 / vocab_size)   # placeholder: uniform guess


def average_surprise(probs, ids):
    # TODO 2: for every position, look up the probability the table gives to the TRUE
    #         next character: probs[ids[:-1], ids[1:]]. Return the mean of -log of those.
    return 0.0   # placeholder


print(f"\nUniform guess: loss {np.log(vocab_size):.3f}, perplexity {vocab_size:.2f}")
for pseudo_count in (1.0, 0.1, 0.01):
    probs = bigram_probabilities(pseudo_count)
    train_loss = average_surprise(probs, train)
    val_loss = average_surprise(probs, val)
    # TODO 3: perplexity is exp(loss). Replace the 1.0 below with the validation perplexity.
    val_perplexity = 1.0
    print(f"pseudo-count {pseudo_count:<5} train loss {train_loss:.3f}   val loss {val_loss:.3f}   "
          f"val perplexity {val_perplexity:.2f}")

# TODO 4 (optional): what happens with a pseudo-count of 0? Try it, wrapped in
#   with np.errstate(divide="ignore", invalid="ignore"):
# so that numpy does not print warnings about log(0).
