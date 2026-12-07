"""
Lesson 54, Exercise 3: How much context is a bit worth?

The lesson scored two character models on held-out text: one that looks at
no previous characters (unigram) and one that looks at one (bigram). Here you
write ONE function that handles any number of previous characters, and
measure the result in bits per character on the training text and on the
held-out text.

The script runs as it is, but only prints the "knows nothing" baseline.
"""
import numpy as np

text = ("the explorer left the hut at dawn and followed the river north. the path was steep and the stones were wet. "
        "at the first bend the river ran fast and the explorer rested on a flat stone. the map showed a bridge near "
        "the old mill. the bridge was there but the mill was not. the explorer crossed the bridge and the path "
        "turned east into the trees. the trees were tall and the light was thin. near the top of the hill the trees "
        "ended and the wind was strong. the explorer sat on the hill and studied the map. the next hut was in the "
        "far valley. the path to the valley ran down the other side of the hill and then along a stream. the stream "
        "was small and the water was clear. the explorer filled the bottle at the stream and went on. the sun was "
        "low when the path reached the valley floor. there was a hut at the end of the path and there was smoke "
        "from the hut. the keeper of the hut had seen the explorer on the hill. there was hot soup and a seat near "
        "the fire. the explorer showed the keeper the map and the keeper marked the path to the north pass. the "
        "pass was high and the snow was near. the explorer thanked the keeper and went to rest. at dawn the wind "
        "had ended and the sun was on the snow. the explorer left the hut and followed the marked path to the pass.")
chars = sorted(set(text))
V = len(chars)
ids = [chars.index(c) for c in text]
split = int(0.8 * len(ids))
train, val = ids[:split], ids[split:]              # build the model from `train`, score it on `val`
print(f"{len(train)} training characters, {len(val)} held-out characters, {V} distinct characters")
print(f"knowing nothing: log2({V}) = {np.log2(V):.3f} bits per character")

# TODO 1: write bits_per_character(order, sequence, pseudo_count=0.01).
#   a) Count, in the TRAINING text only: for every position i >= order, the
#      context is tuple(train[i - order:i]) and the next character is train[i].
#      Keep a dict that maps each context to an array of V counts.
#   b) For every position i >= order of `sequence`, look up the counts for its
#      context (an array of zeros if the context was never seen), add the
#      pseudo-count to every entry, normalise to probabilities, and record the
#      surprise in bits: -np.log2(probability of the character that came).
#   c) Return the average surprise.

# TODO 2: print a table for order = 0, 1, 2, 3, 4, 5 with three columns:
#         bits per character on `train`, on `val`, and the number of distinct
#         contexts seen in training.
#         Done: the training column falls all the way down; the held-out
#         column falls and then rises again.

# TODO 3: print the order with the lowest held-out bits per character, and
#         how many bits the 253 held-out characters would take with it,
#         against 8 bits each.
