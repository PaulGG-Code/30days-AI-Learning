"""
Lesson 64, Exercise 4: Build a "look 3 back" head by hand

The lesson's second example TRAINED an attention head to look at the token 3
places back. Here you build such a head by hand, with no training, to see what
RoPE can express and where its limits come from.

Every token offers the same key. You choose the query. With RoPE, the score
between the last position and the token `offset` places back depends only on
`offset`, so the whole attention pattern of the last position can be printed.

The script runs as it is, but the query is a placeholder (a copy of the key), so
the head looks mostly at offset 0: the token itself.
"""
import numpy as np

head_size = 8
LAG = 3


def rotate(x, positions):
    """The lesson's RoPE: rotate pair i of every row by angle = position * speed of pair i."""
    size = x.shape[-1]
    speeds = 10000.0 ** (-np.arange(0, size, 2) / size)
    angles = np.outer(positions, speeds)
    cos, sin = np.cos(angles), np.sin(angles)
    first, second = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = first * cos - second * sin
    out[..., 1::2] = first * sin + second * cos
    return out


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def last_position_attention(key, query, T):
    """Attention weights of the last position of a T-token sequence, indexed by offset (0 = itself)."""
    positions = np.arange(T)
    K = rotate(np.tile(key, (T, 1)), positions)              # every token offers the same key
    q = rotate(query[None, :], [T - 1])[0]                   # the query of the last position
    return softmax(K @ q)[::-1]                              # reversed: index = how far back


key = np.ones(head_size) / np.sqrt(head_size)                # the same for every token, length 1

for sharpness in (8.0, 32.0):
    # TODO 1: choose the query so that the score is highest for the key 3 places back.
    #         Hint: the score is highest when the rotated query and the rotated key point the
    #         same way. The query sits LAG positions after the key it wants, so it will be
    #         turned LAG steps further. Compensate: start from the key turned BACK by LAG
    #         positions, rotate(key[None, :], [-LAG])[0], and multiply by `sharpness`.
    query = sharpness * key                                  # placeholder: looks at itself
    print(f"sharpness {sharpness:.0f}")
    print("  length  weight on 3 back  largest other weight (at offset)")
    for T in (16, 32, 64, 128, 512):
        w = last_position_attention(key, query, T)
        others = w.copy()
        others[LAG] = 0
        print(f"  {T:>6}  {w[LAG]:>16.3f}  {others.max():>20.3f} ({others.argmax()})")

# Which pairs do the work? Keep only the fastest pair and look again at length 512.
fast_key = np.zeros(head_size)
fast_key[:2] = 1 / np.sqrt(2)                                # pair 0 only (a full turn every 6.28 positions)
# TODO 2: build the query for this key in the same way (sharpness 32).
fast_query = 32.0 * fast_key                                 # placeholder
w = last_position_attention(fast_key, fast_query, 512)
rivals = np.sum(w >= w[LAG] / 2) - 1
print(f"\nfastest pair only, length 512: weight on 3 back {w[LAG]:.3f}; "
      f"other offsets with at least half that weight: {rivals}")
