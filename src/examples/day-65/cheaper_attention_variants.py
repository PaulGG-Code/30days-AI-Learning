"""
Lesson 65 Example 2: Three ways to make attention cheaper (numpy only)

One attention function with three optional savings, each checked with numbers:

  A. grouped-query attention: several query heads share one key/value head, so
     the key-value cache (example 1) shrinks
  B. a sliding window: each position looks back at most `window` tokens, so the
     number of scores grows in proportion to the length, not its square. Stacked
     layers still pass information further than one window.
  C. computing in pieces: the same output as ordinary attention, without ever
     holding the full table of scores at once

Weights are random and positions are left out (lesson 64) to keep the file short.
"""
import numpy as np

rng = np.random.default_rng(0)
d_model = 48
n_heads = 4
head_size = d_model // n_heads      # 12


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def rms_norm(x):
    return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-5)


def new_layer(n_kv_heads=n_heads):
    """Query and output matrices are full size. Key and value matrices serve n_kv_heads heads."""
    def weights(rows, cols):
        return rng.normal(0, 1 / np.sqrt(rows), (rows, cols))
    return {"W_query": weights(d_model, d_model), "W_out": weights(d_model, d_model),
            "W_key": weights(d_model, n_kv_heads * head_size),
            "W_value": weights(d_model, n_kv_heads * head_size)}


def split_heads(x, heads):
    return x.reshape(len(x), heads, head_size).transpose(1, 0, 2)


def attention(x, layer, window=None, chunk=None):
    """Masked multi-head attention. Returns the output and the largest score table held at once."""
    T = len(x)
    n_kv_heads = layer["W_key"].shape[1] // head_size
    Q = split_heads(x @ layer["W_query"], n_heads)                # (n_heads, T, head_size)
    K = split_heads(x @ layer["W_key"], n_kv_heads)               # (n_kv_heads, T, head_size)
    V = split_heads(x @ layer["W_value"], n_kv_heads)             # this is what a cache would store
    group = n_heads // n_kv_heads                                 # query heads per key/value head
    K, V = np.repeat(K, group, axis=0), np.repeat(V, group, axis=0)   # share: copy for each group member
    i, j = np.arange(T)[:, None], np.arange(T)[None, :]           # i = looking, j = looked at
    hidden = j > i                                                # the causal mask
    if window is not None:
        hidden = hidden | (i - j >= window)                       # ... and nothing further back than window
    chunk = chunk or T                                            # default: all queries at once
    mixed = np.empty((n_heads, T, head_size))
    largest_table = 0
    for start in range(0, T, chunk):                              # a block of query positions at a time
        rows = slice(start, start + chunk)
        scores = Q[:, rows] @ K.transpose(0, 2, 1) / np.sqrt(head_size)   # (n_heads, chunk, T)
        attn = softmax(np.where(hidden[rows], -1e9, scores))
        mixed[:, rows] = attn @ V
        largest_table = max(largest_table, scores.size)
    out = mixed.transpose(1, 0, 2).reshape(T, d_model) @ layer["W_out"]
    return out, largest_table


# --- A. Grouped-query attention ----------------------------------------------------------------
print("A. Grouped-query attention: 4 query heads, fewer key/value heads")
print("   key/value heads  parameters in the layer  cached numbers per token  output shape")
x = rng.normal(0, 1, (10, d_model))
for n_kv_heads in (4, 2, 1):
    layer = new_layer(n_kv_heads)
    out, _ = attention(x, layer)
    n_params = sum(w.size for w in layer.values())
    print(f"   {n_kv_heads:>15}  {n_params:>23,}  {2 * n_kv_heads * head_size:>24}  {out.shape}")

# Check: sharing is the same as ordinary attention whose key/value heads are copies of each other.
grouped = new_layer(n_kv_heads=2)
ordinary = dict(grouped)
for name in ("W_key", "W_value"):
    per_head = grouped[name].reshape(d_model, 2, head_size)                  # columns of each kv head
    ordinary[name] = np.repeat(per_head, 2, axis=1).reshape(d_model, d_model)   # heads 0,0,1,1
gap = np.abs(attention(x, grouped)[0] - attention(x, ordinary)[0]).max()
print(f"   2 shared key/value heads against 4 heads that are copies in pairs: largest difference {gap:.1e}")
print("   Key-value cache of one 100,000-token sequence, 32 blocks, 32 query heads of size 128, 2 bytes per number:")
for n_kv_heads in (32, 8, 1):
    print(f"     {n_kv_heads:>2} key/value heads: {2 * 32 * 100_000 * n_kv_heads * 128 * 2 / 1e9:>5.1f} GB")

# --- B. A sliding window ---------------------------------------------------------------------------
print("\nB. Sliding window: scores that have to be computed (pairs of positions, one head)")
print("        T  full causal  window 64  window share")
for T in (64, 256, 1024, 4096):
    full = T * (T + 1) // 2
    windowed = sum(min(t + 1, 64) for t in range(T))
    print(f"   {T:>6}  {full:>11,}  {windowed:>9,}  {100 * windowed / full:>11.1f}%")

T, window = 16, 4
layers = [new_layer() for _ in range(3)]
x = rng.normal(0, 1, (T, d_model))
changed = x.copy()
changed[0] += 1.0                                   # disturb the first token only
print(f"   Reach test: change token 0 of {T}. Furthest position whose vector moves, layer by layer:")
for label, w in (("full attention", None), (f"window {window}", window)):
    a, b, reach = x, changed, []
    for layer in layers:
        a = a + attention(rms_norm(a), layer, window=w)[0]
        b = b + attention(rms_norm(b), layer, window=w)[0]
        reach.append(int(np.flatnonzero(np.abs(a - b).max(axis=1) > 1e-12).max()))
    print(f"     {label:<15} after layers 1, 2, 3: positions {reach}")

# --- C. The same result in pieces ---------------------------------------------------------------------
T = 256
x = rng.normal(0, 1, (T, d_model))
layer = new_layer()
whole, table_whole = attention(x, layer)
print(f"\nC. Attention over {T} positions, computed all at once and in blocks of query positions")
print("   block size  largest score table held  largest difference from the all-at-once output")
print(f"   {'all':>10}  {table_whole:>24,}  {'-':>10}")
for chunk in (64, 16, 1):
    pieces, table = attention(x, layer, chunk=chunk)
    print(f"   {chunk:>10}  {table:>24,}  {np.abs(pieces - whole).max():>10.1e}")
