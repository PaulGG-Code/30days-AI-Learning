"""
Lesson 62: From token ids to training batches

1. Pack documents into one stream of ids, separated by an end-of-text token.
2. Cut context windows: input x, and target y = x shifted one step left.
   Random windows against epochs of non-overlapping windows.
3. Variable-length examples: padding, the attention mask, and bucketing by length.
4. Shuffling data too big for memory: shards plus a shuffle buffer, with a
   measurement of how well mixed the stream is for different buffer sizes.
5. Stopping and resuming without repeating or skipping data.

Standard library, numpy and matplotlib only. Runs in a second or two.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- A tokenised toy corpus ---------------------------------------------------------------------
DOCS = [
    "the miller opens the sluice and the wheel begins to turn",
    "grain goes in at the top and flour comes out at the bottom",
    "the stream is low in summer so the miller grinds at night",
    "a good miller always listens to the stones",
    "the baker comes at dawn for the first sacks of new flour",
    "when the stones run dry they spark and the flour can burn",
    "the apprentice sweeps the floor and counts the sacks",
    "rain in the hills means work at the mill for a week",
]
# A word-level tokeniser stands in for Lesson 59's BPE. Id 0 is reserved for end-of-text.
EOT = 0
words = sorted({w for doc in DOCS for w in doc.split()})
word_id = {w: i + 1 for i, w in enumerate(words)}
id_word = {i: w for w, i in word_id.items()} | {EOT: "[EOT]"}


def encode(text):
    return [word_id[w] for w in text.split()]


def decode(ids):
    return " ".join(id_word[int(i)] for i in ids)


# --- 1. Pack the documents into one long stream ---------------------------------------------------
stream = np.array([t for doc in DOCS for t in encode(doc) + [EOT]])
print(f"{len(DOCS)} documents -> one stream of {len(stream)} token ids (vocabulary {len(words) + 1}).")
print("Start of the stream:", decode(stream[:14]))

# --- 2. Context windows: x, and y shifted by one ------------------------------------------------------
BLOCK = 8                                            # the context length


def get_batch(rng, batch_size):
    """Random windows, as in Lesson 41. y[t] is the token that follows x[t]."""
    starts = rng.integers(0, len(stream) - BLOCK, batch_size)
    x = np.stack([stream[s:s + BLOCK] for s in starts])
    y = np.stack([stream[s + 1:s + BLOCK + 1] for s in starts])
    return x, y


rng = np.random.default_rng(0)
x, y = get_batch(rng, batch_size=4)
print(f"\nA batch is two arrays of shape {x.shape}. Its first window:")
print("   x:", decode(x[0]))
print("   y:", decode(y[0]))

# Random windows against one epoch of non-overlapping windows, same number of windows.
n_inputs = len(stream) - 1                                    # the last token is only ever a target
epoch_starts = np.arange(0, n_inputs - BLOCK + 1, BLOCK)      # 0, 8, 16, ...
n_windows = len(epoch_starts)
seen_random = np.zeros(n_inputs, dtype=bool)
for s in rng.integers(0, len(stream) - BLOCK, n_windows):
    seen_random[s:s + BLOCK] = True
seen_epoch = np.zeros(n_inputs, dtype=bool)
for s in rng.permutation(epoch_starts):                       # shuffled order, every window once
    seen_epoch[s:s + BLOCK] = True
print(f"\nAfter {n_windows} windows: random sampling has used {seen_random.mean():.0%} of the tokens as input,")
print(f"one epoch of non-overlapping windows {seen_epoch.mean():.0%}.")

# --- 3. Padding, masks and bucketing ---------------------------------------------------------------------
PAD = EOT                                            # any id will do: the mask says "ignore me"


def pad_batch(examples):
    """Examples of different lengths -> one rectangular array, plus a mask (1 = real token)."""
    longest = max(len(e) for e in examples)
    ids = np.full((len(examples), longest), PAD)
    mask = np.zeros((len(examples), longest), dtype=int)
    for row, e in enumerate(examples):
        ids[row, :len(e)] = e
        mask[row, :len(e)] = 1
    return ids, mask


ids, mask = pad_batch([encode(DOCS[3]), encode(DOCS[0]), encode(DOCS[6])])
print("\nThree examples of different lengths, padded into one batch:")
for row_ids, row_mask in zip(ids, mask):
    print("   ids ", " ".join(f"{i:>2}" for i in row_ids), "   mask", " ".join(str(m) for m in row_mask))


def padding_waste(lengths, batch_size=16):
    """Share of all positions in the padded batches that are padding."""
    batches = [lengths[i:i + batch_size] for i in range(0, len(lengths), batch_size)]
    return 1 - lengths.sum() / sum(len(b) * b.max() for b in batches)


lengths = np.clip(rng.lognormal(mean=3.5, sigma=0.8, size=3200), 4, 512).astype(int)   # 3,200 examples
shuffled = rng.permutation(lengths)
# Bucketing: sort chunks of 50 batches by length, so each batch holds examples of similar length.
chunk = 16 * 50
bucketed = np.concatenate([np.sort(shuffled[i:i + chunk]) for i in range(0, len(shuffled), chunk)])
print(f"\n3,200 examples, lengths from {lengths.min()} to {lengths.max()} tokens (median {int(np.median(lengths))}), batches of 16:")
print(f"   random batches:        {padding_waste(shuffled):.0%} of all positions are padding")
print(f"   bucketed by length:    {padding_waste(bucketed):.0%} of all positions are padding")

# --- 4. Shards and a shuffle buffer ------------------------------------------------------------------------
N_SHARDS, PER_SHARD = 20, 500                        # 10,000 examples stored as 20 files in crawl order
shard_of = np.repeat(np.arange(N_SHARDS), PER_SHARD) # example number -> the shard (and source) it is in


def shuffled_stream(buffer_size, rng):
    """Read the shards in random order through a buffer; emit a random buffer slot each time."""
    order = rng.permutation(N_SHARDS)
    incoming = np.concatenate([np.arange(s * PER_SHARD, (s + 1) * PER_SHARD) for s in order])
    buffer, out = [], []
    for example in incoming:
        if len(buffer) < buffer_size:
            buffer.append(example)                   # still filling
            continue
        slot = rng.integers(buffer_size)
        out.append(buffer[slot])                     # emit one at random...
        buffer[slot] = example                       # ...and put the newcomer in its place
    out.extend(rng.permutation(buffer))              # the input has ended: empty the buffer
    return np.array(out)


print("\nHow well mixed is the stream? 10,000 examples in 20 shards, batches of 50:")
print("   buffer size   distinct shards per batch   largest share of one shard")
streams = {}
for buffer_size in (1, 50, 500, 2000, 10000):
    out = shuffled_stream(buffer_size, np.random.default_rng(1))
    batches = shard_of[out].reshape(-1, 50)
    distinct = np.mean([len(set(b)) for b in batches])
    top = np.mean([np.bincount(b).max() / 50 for b in batches])
    streams[buffer_size] = out
    print(f"   {buffer_size:>8}            {distinct:>5.1f}                     {top:>5.0%}")

fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
for ax, buffer_size in zip(axes, (50, 2000, 10000)):
    ax.scatter(np.arange(10000)[::10], streams[buffer_size][::10], s=1)
    ax.set_title(f"buffer of {buffer_size}")
    ax.set_xlabel("position in the output")
axes[0].set_ylabel("position in the stored data")
plt.tight_layout()
plt.show()

# --- 5. Stop and resume -----------------------------------------------------------------------------------
def run(rng, n_steps):
    return [get_batch(rng, 2)[0][:, 0].tolist() for _ in range(n_steps)]   # first token of each window


uninterrupted = run(np.random.default_rng(7), 6)

rng = np.random.default_rng(7)
first_half = run(rng, 3)
checkpoint = {"step": 3, "rng_state": rng.bit_generator.state}   # saved next to the model's weights
# ... the machine crashes; a new process starts and loads the checkpoint ...
rng = np.random.default_rng()
rng.bit_generator.state = checkpoint["rng_state"]
resumed = first_half + run(rng, 3)
naive = first_half + run(np.random.default_rng(7), 3)            # "just use the same seed again"

print("\nSix steps without a crash:      ", uninterrupted)
print("Crash after 3, state restored:  ", resumed, "-> identical:", resumed == uninterrupted)
print("Crash after 3, seed reused:     ", naive, "-> identical:", naive == uninterrupted)
