"""
Lesson 65, Exercise 3: Write a key-value cache

One causal attention head with rotary positions. attention_full computes the
output for a whole sequence. During generation only the LAST row is needed, and
the naive loop below recomputes everything for every new token.

Your job: write attention_step, which handles ONE new token. It computes that
token's query, key and value, appends the key and value to the cache, and
returns the attention output for the new position.

The script runs as it is, but attention_step is a placeholder that returns
zeros and leaves the cache empty.
"""
import numpy as np

rng = np.random.default_rng(0)
D = 16                                            # size of every vector (one head)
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


def attention_full(x):
    """Causal single-head attention over the whole sequence x of shape (T, D)."""
    T = len(x)
    positions = np.arange(T)
    Q, K, V = rotate(x @ W_query, positions), rotate(x @ W_key, positions), x @ W_value
    scores = Q @ K.T / np.sqrt(D)
    scores = np.where(np.triu(np.ones((T, T)), k=1).astype(bool), -1e9, scores)
    return softmax(scores) @ V


def attention_step(x_new, cache):
    """Attention output for ONE new token (x_new has shape (D,)), using and extending the cache."""
    # TODO 1: the new token's position is the number of tokens already in the cache.
    # TODO 2: compute its query, key and value: x_new @ W_query, x_new @ W_key, x_new @ W_value.
    #         Rotate the query and the key by the position. rotate expects rows, so use
    #         rotate(vector[None, :], [position]) and take row 0 where you need a plain vector.
    # TODO 3: append the rotated key and the value to cache["K"] and cache["V"]
    #         (np.concatenate), giving arrays with one more row.
    # TODO 4: scores = all cached keys @ query / sqrt(D); softmax; weighted sum of the values.
    #         No mask is needed: the cache only holds positions up to the new one.
    return np.zeros(D), cache                                  # placeholder


T = 40
x = rng.normal(0, 1, (T, D))                      # stands in for 40 token vectors

# The naive way: recompute everything for every prefix, keep the last row.
naive = np.array([attention_full(x[:t + 1])[-1] for t in range(T)])
naive_pairs = sum((t + 1) ** 2 for t in range(T))

# The cached way: one token at a time.
cache = {"K": np.zeros((0, D)), "V": np.zeros((0, D))}
cached, cached_pairs = [], 0
for t in range(T):
    out, cache = attention_step(x[t], cache)
    cached.append(out)
    cached_pairs += len(cache["K"])
cached = np.array(cached)

print(f"largest difference between naive and cached outputs: {np.abs(naive - cached).max():.1e}")
saving = f"{naive_pairs / cached_pairs:.1f} times fewer" if cached_pairs else "nothing cached yet"
print(f"query-key pairs compared: naive {naive_pairs:,}, cached {cached_pairs:,} ({saving})")
print(f"cache holds keys {cache['K'].shape} and values {cache['V'].shape}:"
      f" {cache['K'].size + cache['V'].size:,} numbers")
