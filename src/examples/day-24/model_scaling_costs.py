"""
Day 24 Example: How the cost of a language model grows with its size

"Computational cost" and "Edge AI" are two of today's themes. This script
turns them into numbers you can check by hand:

  1. how many parameters a transformer has, from its width and depth,
  2. how much memory those parameters need (and why small devices struggle),
  3. how the work done by attention grows with the length of the input.

The model sizes below are illustrative shapes, not specific products, except
the first row, which uses the published shape of GPT-2 small as a sanity check.
"""


def transformer_parameters(layers, width, vocab=50_000, context=1024):
    """Approximate parameter count of a GPT-style transformer.

    Each layer has:
      - attention: 4 weight matrices of size width x width      -> 4 * width^2
      - feed-forward block: width -> 4*width -> width           -> 8 * width^2
    Plus the embedding tables: one row of `width` numbers per vocabulary token
    and per position. (Biases and normalisation weights are tiny; we skip them.)
    """
    per_layer = 4 * width**2 + 8 * width**2
    embeddings = vocab * width + context * width
    return layers * per_layer + embeddings


def human(n):
    """Format a big number: 124_000_000 -> '124.0 M'."""
    for unit, size in [("B", 1e9), ("M", 1e6), ("K", 1e3)]:
        if n >= size:
            return f"{n / size:.1f} {unit}"
    return str(n)


# --- 1. Parameters grow with depth, and with the SQUARE of width ------------
print("1. Parameter counts")
print(f"{'model shape':<24}{'layers':>7}{'width':>7}{'parameters':>13}")
shapes = [
    ("GPT-2 small (real)", 12, 768, 50_257, 1024),
    ("same, 2x deeper", 24, 768, 50_257, 1024),
    ("same, 2x wider", 12, 1536, 50_257, 1024),
    ("large (illustrative)", 48, 4096, 50_000, 8192),
    ("huge (illustrative)", 96, 12288, 50_000, 8192),
]
counts = {}
for name, layers, width, vocab, context in shapes:
    counts[name] = transformer_parameters(layers, width, vocab, context)
    print(f"{name:<24}{layers:>7}{width:>7}{human(counts[name]):>13}")

print("\nGPT-2 small is published as 124 M parameters, so the formula is close.")
print("Doubling depth roughly doubles the layers' share; doubling width quadruples it.")

# --- 2. Memory just to hold the weights -------------------------------------
print("\n2. Memory needed to store the weights")
print(f"{'model shape':<24}{'32-bit':>10}{'16-bit':>10}{'4-bit':>10}")
for name, n_params in counts.items():
    sizes = [n_params * bits / 8 / 1e9 for bits in (32, 16, 4)]   # bytes -> gigabytes
    print(f"{name:<24}" + "".join(f"{gb:>8.2f}GB" for gb in sizes))
print("\nStoring each weight with fewer bits (quantization) is one of the main")
print("tricks that lets models run on phones and other small devices.")

# --- 3. Attention compares every token with every other token ---------------
print("\n3. Attention work versus input length")
print(f"{'tokens in input':>16}{'token pairs compared':>24}{'vs 1,000 tokens':>18}")
base = 1_000**2
for n_tokens in [1_000, 2_000, 10_000, 100_000]:
    pairs = n_tokens**2
    print(f"{n_tokens:>16,}{pairs:>24,}{pairs / base:>17,.0f}x")
print("\nA 10x longer input means 100x more pairs: attention cost grows with the")
print("square of the input length. This is why long contexts are expensive.")
