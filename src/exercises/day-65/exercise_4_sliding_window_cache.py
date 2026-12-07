"""
Lesson 65, Exercise 4: A cache for a sliding window

This extends exercise 3. The attention head now uses a sliding window: each
position sees only itself and the 7 positions before it. The cache therefore
never needs more than 8 keys and values, however long the sequence gets.

Your job: write attention_step for a cache of bounded size. There is a trap.
In exercise 3 the new token's position was the length of the cache. Once old
entries are dropped that is no longer true, so the cache carries a counter,
cache["seen"], and you must keep it up to date.

The script runs as it is, but attention_step is a placeholder that returns
zeros and stores nothing.
"""
import numpy as np

rng = np.random.default_rng(0)
D = 16
WINDOW = 8                                        # each position sees itself and the 7 before it
W_query, W_key, W_value = (rng.normal(0, 1 / np.sqrt(D), (D, D)) for _ in range(3))


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def rotate(x, positions):
    """RoPE (lesson 64): rotate pair i of every row by angle = position * speed of pair i."""
    size = x.shape[-1]
    angles = np.outer(positions, 10000.0 ** (-np.arange(0, size, 2) / size))
    cos, sin = np.cos(angles), np.sin(angles)
    out = np.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * cos - x[..., 1::2] * sin
    out[..., 1::2] = x[..., 0::2] * sin + x[..., 1::2] * cos
    return out


def attention_full(x, window):
    """Causal single-head attention in which position i sees only positions i - window + 1 .. i."""
    T = len(x)
    positions = np.arange(T)
    Q, K, V = rotate(x @ W_query, positions), rotate(x @ W_key, positions), x @ W_value
    i, j = positions[:, None], positions[None, :]
    scores = np.where((j > i) | (i - j >= window), -1e9, Q @ K.T / np.sqrt(D))
    return softmax(scores) @ V


def attention_step(x_new, cache, window):
    """One new token against a cache that never holds more than `window` keys and values."""
    # TODO 1: the position of the new token is cache["seen"] (how many tokens came before).
    # TODO 2: query, key and value as in exercise 3, query and key rotated by that position.
    # TODO 3: append the key and the value to the cache, then keep only the newest `window`
    #         rows of each (array[-window:]).
    # TODO 4: scores over the kept keys, softmax, weighted sum of the kept values.
    # TODO 5: return the output and the new cache, with "seen" increased by 1.
    return np.zeros(D), cache                                  # placeholder


T = 200
x = rng.normal(0, 1, (T, D))
reference = attention_full(x, WINDOW)

cache = {"K": np.zeros((0, D)), "V": np.zeros((0, D)), "seen": 0}
outputs, sizes, pairs = [], [], 0
for t in range(T):
    out, cache = attention_step(x[t], cache, WINDOW)
    outputs.append(out)
    sizes.append(len(cache["K"]))
    pairs += len(cache["K"])

print(f"largest difference from windowed attention over the whole sequence: "
      f"{np.abs(np.array(outputs) - reference).max():.1e}")
print(f"cache length after tokens 1, 5, 8, 50, 200: {[sizes[t - 1] for t in (1, 5, 8, 50, 200)]}")
print(f"numbers held at the end: {cache['K'].size + cache['V'].size} "
      f"(an unbounded cache would hold {2 * T * D:,})")
print(f"query-key pairs compared for {T} tokens: {pairs:,} "
      f"(an unbounded cache: {T * (T + 1) // 2:,})")

full = attention_full(x, T)                       # a window as long as the sequence = ordinary attention
moved = np.abs(reference - full).max(axis=1)
print(f"first position where the window changes the output: {int(np.flatnonzero(moved > 1e-9)[0])}")
