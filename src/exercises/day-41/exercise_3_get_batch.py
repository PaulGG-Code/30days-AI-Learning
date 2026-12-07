"""
Lesson 41, Exercise 3: Batches of context windows

Training a GPT starts with get_batch: cut random windows out of the token stream.
x is a window of block_size tokens. y is the same window moved one token along,
so y[t] is the token that comes right after x[t]: the target for position t.

The script runs as it is, but get_batch returns placeholders full of zeros and most
of the checks fail. Fill in the TODOs until all four checks print True.
"""
import numpy as np

text = ("the explorer followed the river to the old stone bridge. the apprentice carried "
        "the map and the lantern. they crossed the bridge and walked into the forest.")
chars = sorted(set(text))
char_to_id = {c: i for i, c in enumerate(chars)}
data = np.array([char_to_id[c] for c in text])


def decode(ids):
    return "".join(chars[i] for i in ids)


def get_batch(data, block_size, batch_size, rng):
    # TODO 1: pick batch_size random start positions with rng.integers(low, high, batch_size).
    #         A window needs block_size tokens for x plus ONE more token for the last target,
    #         so think about the largest start that still fits (high is exclusive).
    # TODO 2: x = the block_size tokens from each start: np.stack([data[s:s + block_size] for s in starts])
    # TODO 3: y = the same windows shifted one step to the right in the text (start at s + 1).
    x = np.zeros((batch_size, block_size), dtype=int)   # placeholder
    y = np.zeros((batch_size, block_size), dtype=int)   # placeholder
    return x, y


rng = np.random.default_rng(0)
block_size, batch_size = 12, 4
x, y = get_batch(data, block_size, batch_size, rng)

print(f"{len(data)} tokens in the text. One batch: x has shape {x.shape}, y has shape {y.shape}")
for row in range(batch_size):
    print(f"  x: {decode(x[row])!r}   y: {decode(y[row])!r}")

many_x, many_y = get_batch(data, block_size, 2000, rng)
print("\nCheck 1 (shapes):", x.shape == (batch_size, block_size) and y.shape == (batch_size, block_size))
print("Check 2 (every x window is a real piece of the text):", all(decode(row) in text for row in many_x))
print("Check 3 (y is x moved one token along):",
      bool((many_x[:, 1:] == many_y[:, :-1]).all()) and all(decode(row) in text for row in many_y))
print("Check 4 (the very last token of the text can be a target):", bool((many_y[:, -1] == data[-1]).any()))
print(f"\nOne batch holds {batch_size} windows of {block_size} tokens,")
print(f"so one training step makes {batch_size * block_size} next-token predictions.")
print("First window, position by position:")
for t in range(4):
    print(f"  after {decode(x[0, :t + 1])!r:<8} the target is {decode(y[0, t:t + 1])!r}")
