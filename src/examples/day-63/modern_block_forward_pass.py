"""
Lesson 63 Example: A modern-style transformer, piece by piece (numpy only)

Lesson 40 built a decoder-only transformer the way the early GPT-style models were
built. This file rebuilds the same model with the changes that are common in
published models today, and checks each change with numbers:

  1. RMS normalisation instead of layer normalisation
  2. smoother activations (GELU, SiLU) instead of ReLU
  3. a gated feed-forward layer (SwiGLU-style) instead of widen -> ReLU -> narrow
  4. normalisation BEFORE each sub-layer, weight tying, and no biases
  5. a count of where the parameters are, and how the count scales

The weights are random (nothing is trained). The point is the mechanics and the
bookkeeping. Same sentence, same names as lesson 40's forward pass.
"""
import numpy as np

np.set_printoptions(precision=2, suppress=True)
rng = np.random.default_rng(0)

# --- Sizes (tiny on purpose) ----------------------------------------------------
vocab = ["the", "explorer", "apprentice", "crossed", "followed", "old", "stone",
         "bridge", "river", "map", "and", "."]
vocab_size = len(vocab)      # 12 possible tokens
d_model = 24                 # every token is represented by 24 numbers
n_heads = 3                  # attention heads per block
head_size = d_model // n_heads
n_blocks = 2
max_len = 8                  # longest sequence the model has position vectors for
ff_hidden = 8 * d_model // 3   # 64: two thirds of the classic 4 * d_model (see part 3)

words = ["the", "explorer", "crossed", "the", "old", "stone", "bridge"]
ids = np.array([vocab.index(w) for w in words])
T = len(ids)                 # sequence length: 7


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


# --- 1. Two normalisation layers ---------------------------------------------------
def layer_norm(x, gain, bias):
    """Lesson 40: subtract the mean, divide by the spread, then a learned gain and bias."""
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gain * (x - mean) / np.sqrt(var + 1e-5) + bias


def rms_norm(x, gain):
    """Divide each position's vector by its root mean square, then a learned gain. No mean, no bias."""
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-5)
    return gain * x / rms


v = np.array([2.0, -1.0, 0.5, 3.5, -2.0, 1.5, 0.0, 2.5])      # one vector with mean 0.875
ones, zeros = np.ones(len(v)), np.zeros(len(v))
print("1. Layer norm and RMS norm on one vector")
print(f"  input      {v}   mean {v.mean():.3f}  rms {np.sqrt(np.mean(v ** 2)):.3f}")
for name, out in (("layer norm", layer_norm(v, ones, zeros)), ("RMS norm  ", rms_norm(v, ones))):
    print(f"  {name} {out}   mean {out.mean():.3f}  rms {np.sqrt(np.mean(out ** 2)):.3f}")
centred = v - v.mean()
gap = np.abs(layer_norm(centred, ones, zeros) - rms_norm(centred, ones)).max()
print(f"  on a vector whose mean is already 0 the two agree: largest difference {gap:.1e}")


# --- 2. Activation functions ---------------------------------------------------------
def relu(x):
    return np.maximum(0, x)


def gelu(x):
    """Smooth ReLU: x times the chance that a standard normal number is below x (tanh approximation)."""
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def silu(x):
    """x times sigmoid(x). Also called swish. Very close to GELU in shape."""
    return x / (1 + np.exp(-x))


points = np.array([-3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0])
print("\n2. Three activation functions at the same inputs")
print("  x     " + "".join(f"{p:8.2f}" for p in points))
for name, f in (("ReLU", relu), ("GELU", gelu), ("SiLU", silu)):
    print(f"  {name}  " + "".join(f"{value:8.3f}" for value in f(points)))


# --- Parameters: no biases anywhere, and no separate output matrix --------------------
def weights(rows, cols):
    return rng.normal(0, 1 / np.sqrt(rows), (rows, cols))     # spread set by the number of inputs


token_embedding = rng.normal(0, 0.1, (vocab_size, d_model))   # ALSO the output projection (tied)
position_embedding = rng.normal(0, 0.1, (max_len, d_model))   # still a table; lesson 64 removes it
blocks = []
for _ in range(n_blocks):
    blocks.append({
        "norm1_gain": np.ones(d_model),
        "W_query": weights(d_model, d_model), "W_key": weights(d_model, d_model),
        "W_value": weights(d_model, d_model), "W_out": weights(d_model, d_model),
        "norm2_gain": np.ones(d_model),
        "W_gate": weights(d_model, ff_hidden), "W_up": weights(d_model, ff_hidden),
        "W_down": weights(ff_hidden, d_model),
    })
final_gain = np.ones(d_model)


def split_heads(x):
    """(T, d_model) -> (n_heads, T, head_size): each head gets its own slice of the vector."""
    return x.reshape(len(x), n_heads, head_size).transpose(1, 0, 2)


def self_attention(x, block):
    """Masked multi-head self-attention, exactly as in lesson 40 (it had no biases already)."""
    n = len(x)
    Q, K, V = (split_heads(x @ block[name]) for name in ("W_query", "W_key", "W_value"))
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(head_size)       # (n_heads, T, T)
    future = np.triu(np.ones((n, n)), k=1).astype(bool)
    attn = softmax(np.where(future, -1e9, scores))               # causal mask, then softmax
    joined = (attn @ V).transpose(1, 0, 2).reshape(n, d_model)
    return joined @ block["W_out"]


# --- 3. Two feed-forward layers ---------------------------------------------------------
def feed_forward_classic(x, W_ff1, b_ff1, W_ff2, b_ff2):
    """Lesson 40: widen to 4 * d_model, ReLU, narrow back. Two matrices, two biases."""
    return relu(x @ W_ff1 + b_ff1) @ W_ff2 + b_ff2


def feed_forward_gated(x, block):
    """SwiGLU-style: one branch decides how much to let through, the other says what."""
    gate = silu(x @ block["W_gate"])          # (T, ff_hidden)
    content = x @ block["W_up"]               # (T, ff_hidden)
    return (gate * content) @ block["W_down"]  # multiply element by element, then narrow back


classic_count = d_model * 4 * d_model + 4 * d_model + 4 * d_model * d_model + d_model
gated_count = sum(blocks[0][name].size for name in ("W_gate", "W_up", "W_down"))
print("\n3. Feed-forward layer: parameters for d_model =", d_model)
print(f"  classic, hidden size {4 * d_model}: 2 matrices + 2 biases = {classic_count}")
print(f"  gated,   hidden size {ff_hidden}: 3 matrices, no biases  = {gated_count}")


# --- 4. The whole model ---------------------------------------------------------------
def transformer(ids, verbose=False):
    x = token_embedding[ids] + position_embedding[:len(ids)]
    stream = [np.sqrt(np.mean(x ** 2))]                  # size of the numbers in the residual stream
    for block in blocks:
        x = x + self_attention(rms_norm(x, block["norm1_gain"]), block)     # normalise, THEN attend
        x = x + feed_forward_gated(rms_norm(x, block["norm2_gain"]), block)  # normalise, THEN process
        stream.append(np.sqrt(np.mean(x ** 2)))
    x = rms_norm(x, final_gain)                          # the stream itself is normalised only here
    logits = x @ token_embedding.T                       # weight tying: reuse the embedding table
    if verbose:
        print(f"  token + position embeddings   shape {(len(ids), d_model)}")
        print("  rms of the residual stream    " + " -> ".join(f"{s:.2f}" for s in stream)
              + "   (input, after block 1, after block 2)")
        print(f"  after the final RMS norm      rms {np.sqrt(np.mean(x ** 2)):.2f}")
        print(f"  logits = x @ token_embedding.T shape {logits.shape}")
    return logits


print("\n4. Forward pass of the modern-style model on:", " ".join(words))
logits = transformer(ids, verbose=True)
changed = ids.copy()
changed[-1] = vocab.index("river")
moved = np.abs(transformer(changed) - logits).max(axis=1)
print("  leak test (change the last word): " + " ".join(f"{m:.2f}" for m in moved))


# --- 5. Where the parameters are -------------------------------------------------------
def count_parameters(vocab_size, d_model, n_blocks, max_len, modern=True):
    """Parameters per group, from the sizes alone (no arrays are created)."""
    d = d_model
    if modern:
        return {"token embedding": vocab_size * d, "position table": max_len * d,
                "attention": n_blocks * 4 * d * d,
                "feed-forward": n_blocks * 3 * d * (8 * d // 3),
                "normalisation": (2 * n_blocks + 1) * d,
                "output projection": 0}                                   # tied: nothing new
    return {"token embedding": vocab_size * d, "position table": max_len * d,
            "attention": n_blocks * 4 * d * d,
            "feed-forward": n_blocks * (8 * d * d + 5 * d),               # 2 matrices + 2 biases
            "normalisation": (2 * n_blocks + 1) * 2 * d,                  # gain and bias
            "output projection": d * vocab_size}


actual = (token_embedding.size + position_embedding.size + final_gain.size
          + sum(p.size for block in blocks for p in block.values()))
old = count_parameters(vocab_size, d_model, n_blocks, max_len, modern=False)
new = count_parameters(vocab_size, d_model, n_blocks, max_len)
print("\n5. Parameters of the tiny model, lesson-40 style and modern style")
for group in new:
    print(f"  {group:<18} {old[group]:>7} {new[group]:>7}")
print(f"  {'total':<18} {sum(old.values()):>7} {sum(new.values()):>7}"
      f"   (arrays above hold {actual}: the formula is right)")


def report(label, vocab_size, d_model, n_blocks, max_len=1024):
    count = count_parameters(vocab_size, d_model, n_blocks, max_len)
    total = sum(count.values())
    share = {group: 100 * n / total for group, n in count.items()}
    print(f"  {label:<26} {total / 1e6:>8.1f}M   embeddings {share['token embedding']:4.1f}%"
          f"  attention {share['attention']:4.1f}%  feed-forward {share['feed-forward']:4.1f}%")
    return total


print("\n6. A concrete configuration: 32,000 tokens, d_model 512, 8 blocks, context 1,024")
for group, n in count_parameters(32000, 512, 8, 1024).items():
    print(f"  {group:<18} {n:>11,}")
print("\n7. How the total moves when one size changes")
base = report("base (as in part 6)", 32000, 512, 8)
for label, sizes in (("width x2 (d_model 1024)", (32000, 1024, 8)),
                     ("depth x2 (16 blocks)", (32000, 512, 16)),
                     ("vocabulary x2 (64,000)", (64000, 512, 8)),
                     ("d_model 4096, 32 blocks", (32000, 4096, 32))):
    total = report(label, *sizes)
    print(f"  {'':<26} {total / base:>8.2f} times the base")
