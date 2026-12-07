"""
Lesson 40 Example 1: The forward pass of a tiny decoder-only transformer (numpy only)

We push one short sentence through a complete GPT-style model and print the shape
of every intermediate result:

  token ids -> token + position embeddings -> 2 blocks -> final layer norm -> logits

Each block is: layer norm -> masked multi-head self-attention -> add (residual)
               layer norm -> feed-forward network           -> add (residual)

The weights are random (nothing is trained here), so the predictions are nonsense.
The point is the mechanics: what goes in, what comes out, and what the causal mask does.
The second example file trains an attention layer for real.
"""
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=2, suppress=True)
rng = np.random.default_rng(0)

# --- Sizes (tiny on purpose) ----------------------------------------------------
vocab = ["the", "explorer", "apprentice", "crossed", "followed", "old", "stone",
         "bridge", "river", "map", "and", "."]
vocab_size = len(vocab)      # 12 possible tokens
d_model = 16                 # every token is represented by 16 numbers
n_heads = 2                  # attention heads per block
head_size = d_model // n_heads
n_blocks = 2
max_len = 8                  # longest sequence the model has position vectors for

words = ["the", "explorer", "crossed", "the", "old", "stone", "bridge"]
ids = np.array([vocab.index(w) for w in words])
T = len(ids)                 # sequence length: 7


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def layer_norm(x, gain, bias):
    """Rescale each position's vector to mean 0 and spread 1, then apply a learned gain and bias."""
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gain * (x - mean) / np.sqrt(var + 1e-5) + bias


# --- Parameters ------------------------------------------------------------------
def weights(*shape):
    return rng.normal(0, 0.5, shape)


token_embedding = weights(vocab_size, d_model)     # one row per token in the vocabulary
position_embedding = weights(max_len, d_model)     # one row per position 0, 1, 2, ...
blocks = []
for _ in range(n_blocks):
    blocks.append({
        "ln1_gain": np.ones(d_model), "ln1_bias": np.zeros(d_model),
        "W_query": weights(d_model, d_model), "W_key": weights(d_model, d_model),
        "W_value": weights(d_model, d_model), "W_out": weights(d_model, d_model),
        "ln2_gain": np.ones(d_model), "ln2_bias": np.zeros(d_model),
        "W_ff1": weights(d_model, 4 * d_model), "b_ff1": np.zeros(4 * d_model),
        "W_ff2": weights(4 * d_model, d_model), "b_ff2": np.zeros(d_model),
    })
final_gain, final_bias = np.ones(d_model), np.zeros(d_model)
W_logits = weights(d_model, vocab_size)            # final projection to one score per token


def split_heads(x):
    """(T, d_model) -> (n_heads, T, head_size): each head gets its own slice of the vector."""
    return x.reshape(len(x), n_heads, head_size).transpose(1, 0, 2)


def self_attention(x, block, causal=True):
    """Masked multi-head self-attention for one sequence x of shape (T, d_model)."""
    n = len(x)
    Q = split_heads(x @ block["W_query"])    # what each position is looking for
    K = split_heads(x @ block["W_key"])      # what each position offers to be matched against
    V = split_heads(x @ block["W_value"])    # what each position hands over if attended to
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(head_size)       # (n_heads, T, T)
    if causal:
        # The causal mask: position i may only look at positions 0..i.
        # Adding a huge negative number to "future" scores makes their softmax weight 0.
        future = np.triu(np.ones((n, n)), k=1).astype(bool)
        scores = np.where(future, -1e9, scores)
    attn = softmax(scores)                                       # each row sums to 1
    mixed = attn @ V                                             # (n_heads, T, head_size)
    joined = mixed.transpose(1, 0, 2).reshape(n, d_model)        # heads side by side again
    return joined @ block["W_out"], attn


def feed_forward(x, block):
    hidden = np.maximum(0, x @ block["W_ff1"] + block["b_ff1"])  # widen to 4 * d_model, ReLU
    return hidden @ block["W_ff2"] + block["b_ff2"]              # and back to d_model


def transformer(ids, causal=True, verbose=False):
    def show(name, array):
        if verbose:
            print(f"  {name:<44} shape {array.shape}")

    x = token_embedding[ids] + position_embedding[:len(ids)]
    show("token ids", ids)
    show("token embeddings + position embeddings", x)
    all_attn = []
    for number, block in enumerate(blocks, start=1):
        attn_out, attn = self_attention(layer_norm(x, block["ln1_gain"], block["ln1_bias"]),
                                        block, causal)
        x = x + attn_out                     # residual connection: ADD to x, do not replace it
        ff_out = feed_forward(layer_norm(x, block["ln2_gain"], block["ln2_bias"]), block)
        x = x + ff_out                       # second residual connection
        all_attn.append(attn)
        show(f"block {number}: attention weights", attn)
        show(f"block {number}: output", x)
    x = layer_norm(x, final_gain, final_bias)
    logits = x @ W_logits
    show("final layer norm", x)
    show("logits (one score per vocabulary token)", logits)
    return logits, all_attn


# --- 1. The forward pass, shape by shape -------------------------------------------
print("Sentence:", " ".join(words))
print("\n1. Forward pass")
logits, all_attn = transformer(ids, verbose=True)
n_params = (token_embedding.size + position_embedding.size + final_gain.size + final_bias.size
            + W_logits.size + sum(p.size for block in blocks for p in block.values()))
print(f"  parameters in this model: {n_params}")

# --- 2. Attention weights of one head ----------------------------------------------
print("\n2. Attention weights, block 1, head 1 (row = position looking, column = position looked at)")
print(" " * 11 + "".join(f"{w[:7]:>8}" for w in words))
for word, row in zip(words, all_attn[0][0]):
    print(f"{word:>10} " + "".join(f"{value:8.2f}" for value in row))
print("  The upper-right triangle is all zeros: no position looks at a later one.")

# --- 3. From logits to a prediction -------------------------------------------------
probs = softmax(logits)
print("\n3. Every position predicts ITS next token. Row t uses only tokens 0..t.")
for t in (0, T - 1):
    best = np.argsort(probs[t])[::-1][:3]
    guesses = ", ".join(f"{vocab[i]} {probs[t, i]:.2f}" for i in best)
    print(f"  after '{' '.join(words[:t + 1])}' -> {guesses}")
print("  (Random weights, so these guesses mean nothing yet. Training fixes that.)")

# --- 4. What the causal mask protects against ----------------------------------------
# Change only the LAST word. With the mask, earlier positions cannot see it, so their
# outputs must not move at all. Without the mask, every position changes: the future leaks.
changed = ids.copy()
changed[-1] = vocab.index("river")
print("\n4. Leak test: replace the last word 'bridge' by 'river'. How much do the logits move?")
for causal in (True, False):
    before, _ = transformer(ids, causal)
    after, _ = transformer(changed, causal)
    moved = np.abs(after - before).max(axis=1)        # largest change at each position
    label = "with causal mask   " if causal else "without causal mask"
    print(f"  {label}: " + " ".join(f"{m:5.2f}" for m in moved))
print("  With the mask only the last position changes. Without it, every position has")
print("  seen the word it will later be asked to predict, and training becomes copying.")

# --- Figure: the two heads of block 1 ------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for head, ax in enumerate(axes):
    image = ax.imshow(all_attn[0][head], cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(T))
    ax.set_xticklabels(words, rotation=45, ha="right")
    ax.set_yticks(range(T))
    ax.set_yticklabels(words)
    ax.set_title(f"Block 1, head {head + 1} (untrained)")
    ax.set_xlabel("position looked at")
axes[0].set_ylabel("position doing the looking")
fig.colorbar(image, ax=axes, label="attention weight")
plt.show()
