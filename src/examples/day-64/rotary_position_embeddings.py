"""
Lesson 64 Example 1: Position information, from a table to a rotation (numpy only)

Attention compares vectors and knows nothing about order. This file shows the
problem and three answers to it, each checked with numbers:

  1. the permutation test: without position information, "the explorer followed
     the apprentice" and "the apprentice followed the explorer" look the same
  2. a learned position table (lesson 40) and why it stops at its last row
  3. sinusoidal positions: a formula instead of a table
  4. rotary position embeddings (RoPE): rotate queries and keys by an angle that
     grows with position, so that the attention score depends on the OFFSET
  5. the check that matters: shift every position by the same amount and the
     scores, and the whole attention layer's output, do not change
  6. what each pair of dimensions can and cannot tell apart at longer lengths

The weights are random (nothing is trained). Names follow lessons 40 and 63.
"""
import numpy as np

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(0)

vocab = ["the", "explorer", "apprentice", "crossed", "followed", "old", "stone",
         "bridge", "river", "map", "and", "."]
vocab_size = len(vocab)
d_model = 24
n_heads = 3
head_size = d_model // n_heads       # 8 numbers per head = 4 pairs to rotate
max_len = 8                          # rows in the learned position table

sentence_a = ["the", "explorer", "followed", "the", "apprentice", "."]
sentence_b = ["the", "apprentice", "followed", "the", "explorer", "."]
ids_a = np.array([vocab.index(w) for w in sentence_a])
ids_b = np.array([vocab.index(w) for w in sentence_b])
T = len(ids_a)


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def weights(rows, cols):
    return rng.normal(0, 1 / np.sqrt(rows), (rows, cols))


token_embedding = rng.normal(0, 1.0, (vocab_size, d_model))
position_embedding = rng.normal(0, 1.0, (max_len, d_model))     # lesson 40's learned table
block = {name: weights(d_model, d_model) for name in ("W_query", "W_key", "W_value", "W_out")}


# --- Sinusoidal positions: a formula, so any position has a vector ------------------
def sinusoidal(positions, size):
    """Row p = sines and cosines of p at `size / 2` different speeds, fast to slow."""
    speeds = 10000.0 ** (-np.arange(0, size, 2) / size)          # 1, ..., about 1/10000
    angles = np.outer(positions, speeds)                         # (T, size / 2)
    out = np.empty((len(positions), size))
    out[:, 0::2], out[:, 1::2] = np.sin(angles), np.cos(angles)
    return out


# --- Rotary position embeddings -------------------------------------------------------
def rotate(x, positions):
    """Rotate each pair of dimensions (0,1), (2,3), ... of x by angle = position * speed of the pair.

    x has shape (..., T, size). Pair i turns at speed 10000 ** (-2i / size) radians per position.
    """
    size = x.shape[-1]
    speeds = 10000.0 ** (-np.arange(0, size, 2) / size)          # one speed per pair
    angles = np.outer(positions, speeds)                         # (T, size / 2)
    cos, sin = np.cos(angles), np.sin(angles)
    first, second = x[..., 0::2], x[..., 1::2]                   # the two members of every pair
    out = np.empty_like(x)
    out[..., 0::2] = first * cos - second * sin                  # the standard 2-D rotation
    out[..., 1::2] = first * sin + second * cos
    return out


def split_heads(x):
    return x.reshape(len(x), n_heads, head_size).transpose(1, 0, 2)


def self_attention(x, positions=None):
    """Lesson 63's masked multi-head attention. With `positions`, queries and keys are rotated."""
    n = len(x)
    Q, K, V = (split_heads(x @ block[name]) for name in ("W_query", "W_key", "W_value"))
    if positions is not None:
        Q, K = rotate(Q, positions), rotate(K, positions)        # the values are NOT rotated
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(head_size)
    future = np.triu(np.ones((n, n)), k=1).astype(bool)
    attn = softmax(np.where(future, -1e9, scores))
    return (attn @ V).transpose(1, 0, 2).reshape(n, d_model) @ block["W_out"]


def layer_output(ids, method, start=0):
    """One attention layer with position information supplied in one of four ways."""
    positions = start + np.arange(len(ids))
    x = token_embedding[ids]
    if method == "none":
        return self_attention(x)
    if method == "table":
        return self_attention(x + position_embedding[positions])
    if method == "sinusoidal":
        return self_attention(x + sinusoidal(positions, d_model))
    return self_attention(x, positions)                           # "rotary"


# --- 1. The permutation test -----------------------------------------------------------
print("1. Permutation test: two sentences with the same words in a different order")
print("   A:", " ".join(sentence_a), "    B:", " ".join(sentence_b))
print("   largest difference between A and B in the output at the LAST position:")
for method in ("none", "table", "sinusoidal", "rotary"):
    gap = np.abs(layer_output(ids_a, method)[-1] - layer_output(ids_b, method)[-1]).max()
    print(f"     positions: {method:<11} {gap:.4f}")

# --- 2. The learned table stops at its last row ------------------------------------------
print(f"\n2. The learned table has {max_len} rows. Rows available for position {max_len}:",
      len(position_embedding[max_len:max_len + 1]))

# --- 3. Sinusoidal positions exist everywhere, and encode offsets -------------------------
pe = sinusoidal(np.arange(2000), d_model)
print("\n3. Sinusoidal vectors: dot product of the vectors for two positions 3 apart")
for p in (2, 40, 900):
    print(f"     positions {p:>3} and {p + 3:>3}: {pe[p] @ pe[p + 3]:.6f}")
print("   The same every time: the dot product depends on the offset, not on where you are.")

# --- 4. RoPE on one query and one key ------------------------------------------------------
q = rng.normal(0, 1, head_size)          # a query vector (before rotation)
k = rng.normal(0, 1, head_size)          # a key vector (before rotation)


def score(m, n):
    """Dot product of the query placed at position m and the key placed at position n."""
    return rotate(q[None, :], [m])[0] @ rotate(k[None, :], [n])[0]


print("\n4. RoPE: score between a query at position m and a key at position n")
print(f"   rotation keeps lengths: |q| = {np.linalg.norm(q):.6f},"
      f" |q rotated to position 7| = {np.linalg.norm(rotate(q[None, :], [7])):.6f}")
print("   same offset (key 2 places before the query), different places:")
for m, n in ((2, 0), (10, 8), (503, 501), (100002, 100000)):
    print(f"     m = {m:>6}, n = {n:>6}: score {score(m, n):.9f}")
print("   same query position, different offsets:")
for n in (10, 9, 8, 7):
    print(f"     m =     10, n = {n:>6}: score {score(10, n):.9f}   (offset {10 - n})")

# --- 5. Shift the whole sentence ------------------------------------------------------------
print("\n5. Shift test: move sentence A from positions 0-5 to positions 100-105.")
print("   largest change anywhere in the attention layer's output:")
for method in ("sinusoidal", "rotary"):
    gap = np.abs(layer_output(ids_a, method, start=100) - layer_output(ids_a, method)).max()
    print(f"     positions: {method:<11} {gap:.2e}")

# --- 6. What each pair can tell apart ---------------------------------------------------------
speeds = 10000.0 ** (-np.arange(0, head_size, 2) / head_size)
print("\n6. The four pairs of one head turn at different speeds")
print("   pair  radians per position  positions per full turn  turns covered by offsets up to")
print("                                                         63 (training)   511 (8 times longer)")
for i, speed in enumerate(speeds):
    print(f"   {i:>4}  {speed:>20.3f}  {2 * np.pi / speed:>23.1f}"
          f"  {63 * speed / (2 * np.pi):>13.3f}  {511 * speed / (2 * np.pi):>21.3f}")
pair = slice(0, 2)                                                # dimensions 0 and 1: the fastest pair
fast_near = rotate(q[None, pair], [50])[0] @ rotate(k[None, pair], [47])[0]
fast_far = rotate(q[None, pair], [50])[0] @ rotate(k[None, pair], [3])[0]
print("   The fastest pair repeats every 6.28 positions, so on its own it can hardly tell offset 3")
print(f"   from offset 47 (7 turns further back): its share of the score is {fast_near:.3f} and {fast_far:.3f}.")
print(f"   The slower pairs separate them: the full scores are {score(50, 47):.3f} and {score(50, 3):.3f}.")
