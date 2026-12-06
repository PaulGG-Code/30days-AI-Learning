"""
Day 26, Exercise 3: The smallest language model

A real LLM learns to predict the next token with billions of parameters.
This model does the same job by counting: for every character, how often is
it followed by each other character? That table of counts IS the model.

The script runs as it is, but the model is empty, so it "generates" only the
start letter.
"""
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

# --- Training: count which character follows which ----------------------------
# counts["t"]["h"] should end up as the number of times "h" comes right after "t".
counts = {}
# TODO 1: loop over every pair of neighbouring characters in TEXT
#         (hint: zip(TEXT, TEXT[1:])) and add 1 to counts[first][second].
#         Create the inner dictionary the first time you meet a character.

print(f"Characters the model knows: {len(counts)}")
if "t" in counts:
    top = sorted(counts["t"].items(), key=lambda item: -item[1])[:3]
    print(f"Most common characters after 't': {top}")

# --- Generation: predict the next character again and again -------------------
def generate(start, length, rng):
    result = start
    for _ in range(length):
        last = result[-1]
        if last not in counts:
            break
        # TODO 2: pick the next character at random, in proportion to the counts.
        #         Use rng.choices(list_of_characters, weights=list_of_counts)[0]
        #         and add it to result. Then delete the 'break' below.
        break
    return result

rng = random.Random(26)
print("Generated text:", generate("t", 80, rng))
