"""
Lesson 65 Example 1: What attention costs, and the key-value cache (numpy only)

The model is the one from lessons 63 and 64: pre-norm blocks, RMS norm, a gated
feed-forward layer, tied embeddings, rotary positions. Weights are random, so the
generated "text" is nonsense. The point is the bookkeeping:

  1. how the table of attention scores grows with the sequence length
  2. generation the naive way: run the whole model again for every new token
  3. generation with a key-value cache: process only the new token, and reuse the
     keys and values of all earlier tokens. Same output, far less work.
  4. what the cache itself costs in memory

Costs are reported as counts (array sizes, numbers of scores), not as seconds:
counts are the same on every machine.
"""
import numpy as np

rng = np.random.default_rng(0)

vocab = ["the", "explorer", "apprentice", "crossed", "followed", "old", "stone",
         "bridge", "river", "map", "and", "."]
vocab_size = len(vocab)
d_model = 48
n_heads = 4
head_size = d_model // n_heads      # 12
n_blocks = 2
ff_hidden = 8 * d_model // 3        # 128

count = {"scores": 0, "positions": 0}    # work counters, reset before each experiment


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def rms_norm(x, gain):
    return gain * x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-5)


def silu(x):
    return x / (1 + np.exp(-x))


def rotate(x, positions):
    """RoPE (lesson 64): rotate pair i of every vector by angle = position * speed of pair i."""
    size = x.shape[-1]
    angles = np.outer(positions, 10000.0 ** (-np.arange(0, size, 2) / size))
    cos, sin = np.cos(angles), np.sin(angles)
    out = np.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * cos - x[..., 1::2] * sin
    out[..., 1::2] = x[..., 0::2] * sin + x[..., 1::2] * cos
    return out


def weights(rows, cols):
    return rng.normal(0, 1 / np.sqrt(rows), (rows, cols))


token_embedding = rng.normal(0, 0.1, (vocab_size, d_model))
blocks = []
for _ in range(n_blocks):
    blocks.append({
        "norm1_gain": np.ones(d_model), "norm2_gain": np.ones(d_model),
        "W_query": weights(d_model, d_model), "W_key": weights(d_model, d_model),
        "W_value": weights(d_model, d_model), "W_out": weights(d_model, d_model),
        "W_gate": weights(d_model, ff_hidden), "W_up": weights(d_model, ff_hidden),
        "W_down": weights(ff_hidden, d_model),
    })
final_gain = np.ones(d_model)


def split_heads(x):
    return x.reshape(len(x), n_heads, head_size).transpose(1, 0, 2)


def attend(x, block, start, cache):
    """Attention for the NEW positions in x, which sit at positions start, start + 1, ...

    `cache` holds the rotated keys and the values of positions 0 .. start - 1 (or is None).
    Returns the output for the new positions, the keys and values of ALL positions so far,
    and the attention weights.
    """
    n = len(x)
    positions = start + np.arange(n)                              # true positions, not 0, 1, ...
    Q = rotate(split_heads(x @ block["W_query"]), positions)
    K = rotate(split_heads(x @ block["W_key"]), positions)
    V = split_heads(x @ block["W_value"])
    if cache is not None:                                         # put the old keys/values in front
        K = np.concatenate([cache["K"], K], axis=1)
        V = np.concatenate([cache["V"], V], axis=1)
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(head_size)        # (n_heads, new, all so far)
    count["scores"] += n * K.shape[1]                             # query-key pairs compared
    future = np.triu(np.ones((n, K.shape[1])), k=start + 1).astype(bool)
    attn = softmax(np.where(future, -1e9, scores))
    out = (attn @ V).transpose(1, 0, 2).reshape(n, d_model) @ block["W_out"]
    return out, {"K": K, "V": V}, attn


def transformer(new_ids, caches=None):
    """Run the model on new_ids. With caches, new_ids continue the sequence the caches describe."""
    start = 0 if caches is None else caches[0]["K"].shape[1]
    x = token_embedding[new_ids]
    new_caches = []
    for i, block in enumerate(blocks):
        cache = None if caches is None else caches[i]
        attn_out, cache, _ = attend(rms_norm(x, block["norm1_gain"]), block, start, cache)
        x = x + attn_out
        h = rms_norm(x, block["norm2_gain"])
        x = x + (silu(h @ block["W_gate"]) * (h @ block["W_up"])) @ block["W_down"]
        new_caches.append(cache)
        count["positions"] += len(new_ids)                        # token vectors through one block
    return rms_norm(x, final_gain) @ token_embedding.T, new_caches


# --- 1. The table of scores grows with the square of the length -----------------------------
print("1. One attention layer on sequences of growing length (d_model 48, 4 heads)")
print("                                                               multiply-adds needed for")
print("        T  score table shape   scores held  bytes (64-bit)   rest of the block  attention table")
for T in (32, 64, 128, 256, 512, 1024):
    x = rng.normal(0, 1, (T, d_model))
    _, _, attn = attend(x, blocks[0], 0, None)
    linear = 12 * d_model * d_model * T        # the block's matrices: 12 * d * d per token (lesson 63)
    quadratic = 2 * d_model * T * T            # T * T scores of d numbers each, then T * T value mixes
    print(f"   {T:>6}  {str(attn.shape):<18} {attn.size:>11,}  {attn.nbytes:>14,}"
          f"   {linear:>17,}  {quadratic:>15,}")
print("   Doubling T doubles the 'rest of the block' column and multiplies the attention columns by 4.")
print(f"   The attention table overtakes the rest of the block near T = 6 * d_model = {6 * d_model}.")

# --- 2. Generation without a cache ----------------------------------------------------------
prompt = [vocab.index(w) for w in ("the", "explorer", "crossed", "the", "old")]
n_new = 20


def pick(logits, sampler):
    """Sample the next token from the model's probabilities (lesson 41)."""
    return int(sampler.choice(vocab_size, p=softmax(logits)))


def generate_without_cache(prompt, n_new):
    ids, all_logits, sampler = list(prompt), [], np.random.default_rng(1)
    for _ in range(n_new):
        logits, _ = transformer(np.array(ids))        # the WHOLE sequence, every time
        all_logits.append(logits[-1])
        ids.append(pick(logits[-1], sampler))
    return ids, np.array(all_logits)


def generate_with_cache(prompt, n_new):
    ids, all_logits, sampler = list(prompt), [], np.random.default_rng(1)
    logits, caches = transformer(np.array(prompt))    # the prompt, once, in one pass
    for step in range(n_new):
        if step > 0:
            logits, caches = transformer(np.array(ids[-1:]), caches)   # ONLY the newest token
        all_logits.append(logits[-1])
        ids.append(pick(logits[-1], sampler))
    return ids, np.array(all_logits), caches


count.update(scores=0, positions=0)
plain_ids, plain_logits = generate_without_cache(prompt, n_new)
plain_count = dict(count)
count.update(scores=0, positions=0)
cached_ids, cached_logits, caches = generate_with_cache(prompt, n_new)
cached_count = dict(count)

print(f"\n2. Generate {n_new} tokens after a prompt of {len(prompt)} (sampled with a fixed seed, untrained weights)")
print("   without cache:", " ".join(vocab[i] for i in plain_ids[len(prompt):len(prompt) + 8]), "...")
print("   with cache   :", " ".join(vocab[i] for i in cached_ids[len(prompt):len(prompt) + 8]), "...")
print(f"   same {n_new} tokens: {plain_ids == cached_ids}."
      f"  Largest difference between the two sets of logits: {np.abs(plain_logits - cached_logits).max():.1e}")

# --- 3. The work saved -----------------------------------------------------------------------
print("\n3. Work done (both blocks together)")
print("                      token vectors through a block   query-key pairs compared")
for label, c in (("without cache", plain_count), ("with cache", cached_count)):
    print(f"   {label:<14} {c['positions']:>30,} {c['scores']:>26,}")
print(f"   The cache did {plain_count['positions'] / cached_count['positions']:.1f} times less block work"
      f" and compared {plain_count['scores'] / cached_count['scores']:.1f} times fewer pairs.")
print("   The same count for longer generations (prompt 5), from the formulas:")
for n in (20, 200, 2000):
    lengths = np.arange(len(prompt), len(prompt) + n, dtype=np.int64)   # sequence length at each step
    without = int((lengths ** 2).sum()) * n_blocks
    with_cache = (len(prompt) ** 2 + int(lengths[1:].sum())) * n_blocks
    print(f"     {n:>5} new tokens: {without:>14,} pairs without, {with_cache:>10,} with"
          f"  ({without / with_cache:,.0f} times fewer)")

# --- 4. What the cache costs in memory ----------------------------------------------------------
held = sum(c["K"].size + c["V"].size for c in caches)
T_now = caches[0]["K"].shape[1]
print(f"\n4. The cache after {T_now} tokens: keys and values of shape {caches[0]['K'].shape} in each of"
      f" {n_blocks} blocks = {held:,} numbers")
print(f"   formula: 2 * n_blocks * T * d_model = {2 * n_blocks * T_now * d_model:,}")
print("   The same formula for 32 blocks of d_model 4096 at 2 bytes per number (one sequence):")
for T in (1_000, 10_000, 100_000):
    print(f"     {T:>7,} tokens: {2 * 32 * T * 4096 * 2 / 1e9:>6.1f} GB")
