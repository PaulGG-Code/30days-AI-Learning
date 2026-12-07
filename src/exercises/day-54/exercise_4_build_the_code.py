"""
Lesson 54, Exercise 4: Build the code

The lesson's four-token code could be written down by hand, because every
surprise was a whole number of bits. Real distributions are not so tidy.
Huffman's algorithm builds the best possible code that gives each character
its own whole-bit word, for any distribution.

The script runs as it is, with a fixed 5-bit code. Your job is to build the
Huffman code from the unigram model and see how close it gets to the ideal.
"""
import heapq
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
split = int(0.8 * len(text))
train, val = text[:split], text[split:]            # the code is built from `train` and used on `val`

counts = {c: train.count(c) + 0.1 for c in chars}  # unigram model with a pseudo-count, as in the lesson
total = sum(counts.values())
prob = {c: counts[c] / total for c in chars}

def encode(message, codebook):
    return "".join(codebook[c] for c in message)

def decode(bits, codebook):
    words, out, current = {v: k for k, v in codebook.items()}, [], ""
    for bit in bits:
        current += bit
        if current in words:
            out.append(words[current])
            current = ""
    return "".join(out)

# --- The code to beat: every character gets the same number of bits ------------------
width = int(np.ceil(np.log2(V)))                   # 25 characters need 5 bits
fixed = {c: format(i, f"0{width}b") for i, c in enumerate(chars)}
print(f"fixed code: {width} bits per character, {len(encode(val, fixed)):,} bits for the {len(val)} held-out characters")
print(f"   round trip works: {decode(encode(val, fixed), fixed) == val}")
ideal = sum(-np.log2(prob[c]) for c in val)        # the sum of surprises under the unigram model
print(f"ideal under the unigram model: {ideal:,.0f} bits = {ideal / len(val):.3f} per character (not a whole number of bits each)")

# TODO 1: write huffman(prob), returning a dict from character to bit string.
#   Start a heap with one entry per character: (probability, tie_breaker, {char: ""}).
#   The tie_breaker is a running integer, so that equal probabilities never
#   make Python compare two dicts. Then, until one entry is left:
#     - heapq.heappop the TWO least probable entries
#     - put "0" in front of every word in the first and "1" in front of every
#       word in the second, and merge the two dicts
#     - heapq.heappush the merged entry with the sum of the two probabilities
#   The dict in the last entry is the code.

# TODO 2: print the code words for the three most common and the three
#         rarest characters, next to each one's surprise -log2(prob).

# TODO 3: encode `val` with the Huffman code, check that it decodes back, and
#         print bits per character next to the ideal and the fixed code.
#         Done: the round trip is True and the Huffman figure is far below
#         5 bits and close to the ideal.

# TODO 4: the EXPECTED word length under the model is the sum over characters
#         of prob * len(word). Print it next to the entropy of `prob`.
#         Done: it lies between the entropy and the entropy plus one bit.
