"""
Lesson 67, Exercise 3: What fits on a 24 GB accelerator?

The lesson's memory estimator, in compact form, applied to a planning question:
for a 12-layer, 768-wide transformer and a memory budget of 24 GB, what is the
largest batch you can train with, and how does that change with 16-bit
activations and gradient checkpointing?

The script runs as it is, but `largest_batch` is a placeholder that always
answers 1 and `longest_sequence` always answers 256.
"""

GB = 1024 ** 3
BUDGET = 24 * GB
config = {"d_model": 768, "n_layers": 12, "n_heads": 12, "vocab": 50257, "context": 1024}


def count_parameters(cfg):
    d, layers = cfg["d_model"], cfg["n_layers"]
    block = (4 * d * d + 4 * d) + (8 * d * d + 5 * d) + 4 * d
    return cfg["vocab"] * d + cfg["context"] * d + layers * block + 2 * d


def total_memory(cfg, batch, seq_len, activation_bytes=4, checkpointing=False):
    """Estimated bytes for one training step with Adam and 32-bit weights."""
    d, layers, heads = cfg["d_model"], cfg["n_layers"], cfg["n_heads"]
    tokens = batch * seq_len
    per_block = tokens * (16 * d + 2 * heads * seq_len)
    logits = 2 * tokens * cfg["vocab"]
    if checkpointing:
        activations = layers * tokens * d + per_block + logits
    else:
        activations = layers * per_block + logits
    fixed = count_parameters(cfg) * 4 * 4          # weights + gradients + 2 Adam copies
    return fixed + activations * activation_bytes


def largest_batch(seq_len, **options):
    """Largest batch size whose estimated memory is within BUDGET (0 if none fits)."""
    # TODO 1: start from batch 0 and keep adding 1 while the NEXT batch size still
    # fits, i.e. while total_memory(config, batch + 1, seq_len, **options) <= BUDGET.
    return 1


def longest_sequence(**options):
    """Longest sequence (a multiple of 256) that fits with a batch of 1.
    (A longer sequence also needs a longer position table: under a million
    extra weights per 1024 positions, ignored here.)"""
    # TODO 2: the same search over seq_len = 256, 512, 768, ... with batch = 1.
    return 256


settings = [
    ("32-bit activations", {}),
    ("16-bit activations", {"activation_bytes": 2}),
    ("32-bit + gradient checkpointing", {"checkpointing": True}),
    ("16-bit + gradient checkpointing", {"activation_bytes": 2, "checkpointing": True}),
]
print(f"Budget: {BUDGET / GB:.0f} GB. Model: {count_parameters(config) / 1e6:.1f} million weights.\n")
print(f"{'setting':<34}{'largest batch':>14}{'tokens per step':>17}{'longest sequence':>18}")
print(f"{'':<34}{'(length 1024)':>14}{'':>17}{'(batch 1)':>18}")
for label, options in settings:
    batch = largest_batch(1024, **options)
    print(f"{label:<34}{batch:>14}{batch * 1024:>17,}{longest_sequence(**options):>18}")

# TODO 3: for the first setting, print how the 24 GB is divided between the fixed
# part (weights, gradients, optimiser state) and the activations at the largest batch.
