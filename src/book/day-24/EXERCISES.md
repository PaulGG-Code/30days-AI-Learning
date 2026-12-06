These exercises practise connecting the lesson's trends to concrete situations and doing the arithmetic behind the cost of large models.

## Exercise 1: Match the trend

For each product idea, name the trend from the lesson it mainly depends on, and the grand challenge most likely to cause it trouble: (a) a hearing aid that separates voices from background noise with no internet connection; (b) a tutoring system that watches a student solve a problem on paper through a camera, listens to them think aloud, and replies in speech; (c) a spam filter that keeps up with new tricks every week without being retrained from scratch.

<details>
<summary>Show answer</summary>

(a) **Edge AI and TinyML.** The model must run on a tiny, battery-powered device. Main challenge: computational cost and energy, since the model has to fit in very little memory and power.

(b) **Multimodality.** The system combines vision, audio and language. Main challenge: robustness and reliability (messy handwriting, noisy rooms), with privacy close behind because it records a child.

(c) **Continual learning.** The model must learn from new data without forgetting what it already knows. Main challenge: robustness and reliability, because a system that keeps learning can also learn the wrong thing, for example from messages crafted by spammers.

Other challenges can be argued for. What matters is that your reason links the product to the challenge.

</details>

## Exercise 2: Scaling by hand

Use the rules from the lesson: parameters grow in proportion to depth and with the square of width, and attention work grows with the square of input length. A model has 2 billion parameters and handles inputs of 4,000 tokens. Ignoring the embedding tables, estimate (a) its parameter count if you double the number of layers, (b) its parameter count if you instead double the width, (c) how much more attention work an input of 12,000 tokens needs than one of 4,000, and (d) the memory needed to store the original model at 16 bits per parameter and at 4 bits.

<details>
<summary>Show answer</summary>

(a) Double the depth: 2 × 2 = **4 billion** parameters.

(b) Double the width: 2² = 4 times as many, so **8 billion** parameters.

(c) The input is 3 times longer, so attention compares 3² = **9 times** as many token pairs.

(d) 16 bits is 2 bytes: 2 billion × 2 bytes = **4 GB**. 4 bits is half a byte: 2 billion × 0.5 bytes = **1 GB**.

The pattern to remember is that anything growing with a square gets expensive quickly, and that storing weights with fewer bits (quantization) is a direct way to shrink a model for small devices.

</details>

## Exercise 3: Will it fit on a phone?

Open the "Run it" tab and pick `exercise_3_will_it_fit.py` from the file list. The function that estimates a transformer's parameter count is given. Complete `memory_gb` (bits to bytes to gigabytes), then for each of the three models print its memory at 16-bit and 4-bit precision and whether it fits in a phone's 8 GB. You are done when every model shows two lines ending in `fits` or `too big`.

<details>
<summary>Show answer</summary>

```python
def transformer_parameters(layers, width, vocab=50_000, context=2048):
    """Approximate parameter count of a GPT-style transformer.

    Each layer:  attention 4 * width^2  +  feed-forward 8 * width^2
    Embeddings:  (vocab + context) * width
    """
    return layers * 12 * width**2 + (vocab + context) * width


def memory_gb(n_parameters, bits):
    """Gigabytes needed to store n_parameters at `bits` bits each (1 GB = 1e9 bytes)."""
    return n_parameters * bits / 8 / 1e9


PHONE_GB = 8
models = {"small": (12, 768), "medium": (24, 2048), "large": (32, 4096)}   # (layers, width)

for name, (layers, width) in models.items():
    n = transformer_parameters(layers, width)
    print(f"{name}: {n / 1e9:.2f} billion parameters")
    for bits in (16, 4):
        gb = memory_gb(n, bits)
        status = "fits" if gb <= PHONE_GB else "too big"
        print(f"   {bits:>2}-bit: {gb:6.2f} GB  {status}")
```

Expected output:

```
small: 0.12 billion parameters
   16-bit:   0.25 GB  fits
    4-bit:   0.06 GB  fits
medium: 1.31 billion parameters
   16-bit:   2.63 GB  fits
    4-bit:   0.66 GB  fits
large: 6.66 billion parameters
   16-bit:  13.31 GB  too big
    4-bit:   3.33 GB  fits
```

The large model does not fit at 16 bits but does at 4 bits. This is the reasoning behind running quantized models on phones and laptops: the same parameters, stored more coarsely, take a quarter of the space. In practice a device also needs memory for the operating system and for the model's working data, so the real limit is tighter than 8 GB.

</details>

## Exercise 4: How long an input can we afford?

Open the "Run it" tab and pick `exercise_4_context_budget.py`. Assume the hardware allows 400 million token-to-token comparisons per attention layer. Complete `attention_pairs`, print a table that marks each input length as `ok` or `over budget`, and compute the longest input that fits within the budget and within twice the budget. You are done when the script prints the table and both lengths, and you can say whether doubling the budget doubles the input length.

<details>
<summary>Show answer</summary>

```python
BUDGET = 400_000_000


def attention_pairs(n_tokens):
    """Number of token-to-token comparisons for an input of n_tokens."""
    return n_tokens * n_tokens


print(f"{'tokens':>8} {'comparisons':>16}")
for n_tokens in [1_000, 5_000, 10_000, 20_000, 40_000]:
    pairs = attention_pairs(n_tokens)
    status = "ok" if pairs <= BUDGET else "over budget"
    print(f"{n_tokens:>8,} {pairs:>16,}  {status}")

longest = int(BUDGET ** 0.5)
longest_double = int((2 * BUDGET) ** 0.5)

print(f"Longest input within the budget:        {longest:,} tokens")
print(f"Longest input with double the budget:   {longest_double:,} tokens")
if longest:
    print(f"Doubling the budget multiplies the length by {longest_double / longest:.2f}")
```

Expected output:

```
  tokens      comparisons
   1,000        1,000,000  ok
   5,000       25,000,000  ok
  10,000      100,000,000  ok
  20,000      400,000,000  ok
  40,000    1,600,000,000  over budget
Longest input within the budget:        20,000 tokens
Longest input with double the budget:   28,284 tokens
Doubling the budget multiplies the length by 1.41
```

Doubling the budget does not double the input length. It multiplies it by the square root of 2, about 1.41. Because the work grows with the square of the length, each extra token costs more than the one before, and buying twice the hardware buys only 41% more input. This is why making attention cheaper for long inputs is an active research area.

</details>
