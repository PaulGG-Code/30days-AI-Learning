"""
Day 12 Example: Attention Weights, Computed by Hand
Attention is a weighted lookup: the decoder asks a question (a query vector),
every input word is scored against it, the scores become weights that sum
to 1, and the answer is the weighted average of the input vectors.
Part 1 does this for a single decoder step; Part 2 for a whole translation.
Runs in the browser: uses only numpy and matplotlib (no TensorFlow needed).
"""
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=2, suppress=True)


def softmax(scores):
    """Turn any list of scores into positive weights that sum to 1."""
    exp = np.exp(scores - np.max(scores))
    return exp / exp.sum()


# Encoder hidden states: one vector per input word. A trained encoder would
# produce these; we write them by hand so the numbers are easy to follow.
# The four dimensions loosely mean: [animal, action, place, relation-word]
source_words = ["the", "cat", "sat", "on", "the", "mat"]
encoder_states = np.array([
    [0.1, 0.0, 0.1, 0.2],   # the
    [1.0, 0.1, 0.0, 0.0],   # cat
    [0.0, 1.0, 0.1, 0.0],   # sat
    [0.0, 0.1, 0.2, 1.0],   # on
    [0.1, 0.0, 0.1, 0.2],   # the
    [0.1, 0.0, 1.0, 0.0],   # mat
])

# ---------------- Part 1: one decoder step ----------------
# The decoder is about to write the French word "chat" (cat). Its hidden
# state acts as a query: "I need information about an animal."
query = np.array([1.0, 0.0, 0.0, 0.0])

scores = encoder_states @ query          # 1. alignment score for every input word
weights = softmax(4 * scores)            # 2. scores -> weights (4 sharpens the focus)
context = weights @ encoder_states       # 3. weighted average of the encoder states

print("Part 1: the decoder is about to write 'chat'")
print(f"{'input word':<12}{'score':>7}{'weight':>9}")
for word, score, weight in zip(source_words, scores, weights):
    print(f"{word:<12}{score:>7.2f}{weight:>9.2f}  {'#' * int(round(weight * 30))}")
print(f"Weights sum to {weights.sum():.2f}")
print("Context vector handed to the decoder:", context)
print("It is close to the vector for 'cat', because that is where the attention went.")

# ---------------- Part 2: a whole translation ----------------
# One query per output word, in the order the French sentence is written.
target_words = ["le", "chat", "s'est assis", "sur", "le", "tapis"]
queries = np.array([
    [0.6, 0.0, 0.0, 0.0],   # le          (the article before the animal)
    [1.0, 0.0, 0.0, 0.0],   # chat        -> animal
    [0.0, 1.0, 0.0, 0.0],   # s'est assis -> action
    [0.0, 0.0, 0.2, 1.0],   # sur         -> relation word
    [0.0, 0.0, 0.6, 0.0],   # le          (the article before the place)
    [0.0, 0.0, 1.0, 0.0],   # tapis       -> place
])

# All steps at once: one row of attention weights per output word.
attention = np.array([softmax(4 * (encoder_states @ q)) for q in queries])

print("\nPart 2: attention weights for every output word (each row sums to 1)")
print(f"{'':<13}" + "".join(f"{w:>7}" for w in source_words))
for word, row in zip(target_words, attention):
    print(f"{word:<13}" + "".join(f"{w:>7.2f}" for w in row))

focus = [source_words[i] for i in attention.argmax(axis=1)]
print("\nInput word each output word attends to most:")
for target, source in zip(target_words, focus):
    print(f"  {target:<12} <- {source}")

# The same table as a heatmap: the picture you will see in attention papers.
plt.figure(figsize=(6, 5))
plt.imshow(attention, cmap="viridis")
plt.xticks(range(len(source_words)), source_words)
plt.yticks(range(len(target_words)), target_words)
plt.xlabel("Input (English)")
plt.ylabel("Output (French)")
plt.title("Attention weights")
plt.colorbar(label="weight")
plt.tight_layout()
plt.show()
