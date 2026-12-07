These exercises practise the accounting of this lesson: deciding what to change when a job does not fit, tracing a numerical fault to the format that caused it, and then doing the memory planning and the memory saving yourself in code.

## Exercise 1: The job that does not fit

A colleague is training the lesson's 12-layer transformer with Adam, 32-bit numbers, batch 16 and sequences of 1,024 tokens on an accelerator with 24 GB of memory. The job stops at once with an out-of-memory error. The lesson's estimator puts the job at 35.0 GB. They propose three fixes: (a) switch from Adam to plain gradient descent "to drop the optimiser state", (b) store the weights in 16 bits, (c) halve the sequence length to 512. Using the lesson's table (weights 0.46 GB, gradients 0.46 GB, optimiser state 0.93 GB, activations 16.57 GB at batch 8), say what each fix would save and whether it is a good idea. Then suggest what you would do instead.

<details>
<summary>Show answer</summary>

Start from where the memory is. At batch 16 the model-sized parts are unchanged, 1.85 GB in all, and the activations have doubled to about 33 GB. The job is about 11 GB over, and nearly all of it is activations.

*   **(a) Drop Adam.** Saves 0.93 GB of 35. It does not come close to fixing the problem, and it throws away the optimiser that makes transformers trainable (lesson 41). A bad trade.
*   **(b) 16-bit weights.** Saves half of the weights and gradients at most, under 0.5 GB, and breaks training: a weight is a running sum of tiny updates, and in 16 bits those updates are lost (the lesson's "16-bit everywhere" run). The weights are the one thing that should stay in 32 bits.
*   **(c) Sequence length 512.** This does fix the memory: activations fall by more than half (half the tokens, and a quarter of the attention scores). But it changes what the model learns. It can no longer be trained on, or learn to use, anything more than 512 tokens back. That is a change to the model's abilities made for an engineering reason, and should be a last resort.

Better options, in the order I would try them:

1.  **Mixed precision.** 16-bit activations with a 32-bit master copy of the weights roughly halves the 33 GB, which brings the job to about 18 to 19 GB. Nothing about the model or the data changes.
2.  **Gradient checkpointing** if that is not enough, accepting a slower step.
3.  **A smaller batch per step, with gradient accumulation** (lesson 68) so that the update is still computed from 16 sequences.

Whatever is chosen, measure the real peak memory on a short run: the estimate is good for proportions, not for the last gigabyte.

</details>

## Exercise 2: The evaluation that stopped counting

A team evaluates a language model on held-out text. Their loop goes token by token: it adds each token's loss (about 3.0 on average) to a 32-bit floating-point variable `total_loss`, adds 1 to a 32-bit floating-point variable `total_tokens`, and at the end reports `total_loss / total_tokens`. On 10 million tokens the reported loss is 2.995. On 20 million it is 3.50, and on 40 million it is 6.10, although the model and the kind of text are the same. Nothing crashed and no warning was printed. Explain what happened to each variable, using what the lesson showed about the gaps between floating-point numbers, and give two different fixes.

<details>
<summary>Show answer</summary>

A float32 has 24 significant binary digits, about 7 decimal ones. Every whole number up to 16,777,216 (2 to the power 24) can be stored exactly. Beyond that the gap between neighbouring float32 values is 2, then 4, then 8, doubling each time the number doubles.

**`total_tokens`** counts correctly up to 16,777,216. There the gap between neighbouring values becomes 2, so adding 1 lands exactly half-way to the next value and is rounded back. The counter stays at 16,777,216 for ever. This is the lesson's float16 sum that stuck at 32, at a larger scale.

**`total_loss`** keeps growing, because it adds numbers around 3 instead of 1, but less and less accurately. Past 33 million the gap is 4, so an added loss is rounded to 0, 4 or 8; past 67 million the gap is 8, and any loss below 4 adds nothing at all. Already at 10 million tokens, where the total is near 30 million and the gap is 2, the rounding has cost the answer its third decimal place (2.995 instead of 3.000).

The reported number is a damaged sum divided by a frozen count. Once the count stops, every further token raises the numerator and not the denominator, so the "loss" climbs with the amount of evaluation text: 3.50 at 20 million tokens, 6.10 at 40 million. (These three figures come from simulating exactly this loop on random losses with a true mean of 3.00.) A team that did not know the true value might conclude that the model had got worse.

Fixes (any two):

*   Keep the token count as an integer and the running loss in 64-bit floating point, which has about 16 significant digits. This is the simplest fix and what most code should do.
*   Add up one batch at a time before adding to the total. Each batch sum is a number in the thousands, so the total is built from far fewer, larger additions and the rounding is negligible. In the same simulation, adding batches of 512 tokens gave 3.0003 on 40 million tokens even in 32 bits.
*   Keep a running mean instead of a running sum: average each batch, then average the batch means, weighted by their token counts, so that no number in the calculation is ever much larger than 3.

The general rule: the forward and backward passes can run in low precision, but anything accumulated over many steps should not.

</details>

## Exercise 3: What fits on a 24 GB accelerator?

Open the "Run it" tab and pick `exercise_3_what_fits.py` from the file list. It contains the lesson's memory estimator in compact form and a memory budget of 24 GB. As it stands, `largest_batch` always answers 1 and `longest_sequence` always answers 256. Complete the three TODOs: search for the largest batch that fits at sequence length 1,024, search for the longest sequence that fits at batch 1, and print how the budget is divided at the largest batch for the 32-bit setting. You are done when the table has four different rows and you can say, from your own output, which of the two techniques buys more room and what one extra sequence costs.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 67, Exercise 3: What fits on a 24 GB accelerator?

The lesson's memory estimator, in compact form, applied to a planning question:
for a 12-layer, 768-wide transformer and a memory budget of 24 GB, what is the
largest batch you can train with, and how does that change with 16-bit
activations and gradient checkpointing?

This is the completed version.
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
    batch = 0
    while total_memory(config, batch + 1, seq_len, **options) <= BUDGET:
        batch += 1
    return batch


def longest_sequence(**options):
    """Longest sequence (a multiple of 256) that fits with a batch of 1.
    (A longer sequence also needs a longer position table: under a million
    extra weights per 1024 positions, ignored here.)"""
    seq_len = 0
    while total_memory(config, 1, seq_len + 256, **options) <= BUDGET:
        seq_len += 256
    return seq_len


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

batch = largest_batch(1024)
fixed = count_parameters(config) * 4 * 4
used = total_memory(config, batch, 1024)
print(f"\n32-bit, batch {batch}: fixed part {fixed / GB:.2f} GB, activations {(used - fixed) / GB:.2f} GB, "
      f"unused {(BUDGET - used) / GB:.2f} GB")
print(f"Each extra sequence of 1024 tokens costs "
      f"{(total_memory(config, 2, 1024) - total_memory(config, 1, 1024)) / GB:.2f} GB.")
```

```text
Budget: 24 GB. Model: 124.4 million weights.

setting                            largest batch  tokens per step  longest sequence
                                   (length 1024)                          (batch 1)
32-bit activations                            10           10,240              4096
16-bit activations                            21           21,504              5888
32-bit + gradient checkpointing               39           39,936             13312
16-bit + gradient checkpointing               79           80,896             19712

32-bit, batch 10: fixed part 1.85 GB, activations 20.71 GB, unused 1.44 GB
Each extra sequence of 1024 tokens costs 2.07 GB.
```

In 32 bits the budget holds a batch of 10. Sixteen-bit activations double that (21, a little more than double because the fixed 1.85 GB does not grow), and gradient checkpointing nearly quadruples it. Together they allow 79 sequences per step, eight times the starting point, on the same device. The last line is the number to remember when planning: here every extra sequence costs about 2 GB, against 1.85 GB for the whole model with its gradients and optimiser state.

The right-hand column grows much more slowly than the batch column. Going from the first row to the last multiplies the batch by eight but the longest sequence by less than five, because the attention scores grow with the square of the length. These are estimates from counting arrays: on a real system, find the largest batch by trying it.

</details>

## Exercise 4: Gradient checkpointing for real

Open the "Run it" tab and pick `exercise_4_gradient_checkpointing.py` from the file list. The lesson's estimator only claimed that gradient checkpointing saves memory; here you make it happen. The file has a 16-layer numpy network and an ordinary backward pass that keeps all 17 activations. `checkpointed_backward(k)` is a placeholder that calls the ordinary version. Complete it: on the forward pass keep only the input of every `k`-th layer, and on the backward pass rebuild one segment of `k` layers at a time. You are done when every row shows a gradient difference of exactly 0, the number of arrays held changes with `k`, and you can explain why the best `k` is 4.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 67, Exercise 4: Gradient checkpointing for real

The lesson's estimator CLAIMED that gradient checkpointing saves memory. Here
you make it happen on a small numpy network: 16 layers, each one
    h_next = tanh(h @ W)
Normal backpropagation keeps all 16 layer inputs. Checkpointed backpropagation
keeps only every k-th input and recomputes the others when it needs them.

This is the completed version.
"""
import numpy as np

rng = np.random.default_rng(0)
LAYERS, WIDTH, BATCH = 16, 32, 64
weights = [rng.normal(0, 1.0 / np.sqrt(WIDTH), (WIDTH, WIDTH)) for _ in range(LAYERS)]
x = rng.normal(size=(BATCH, WIDTH))
forward_calls = 0                                # how many layers we have computed


def layer(h, W):
    global forward_calls
    forward_calls += 1
    return np.tanh(h @ W)


def layer_backward(h_in, h_out, W, d_out):
    """From a layer's input, its output and the gradient at its output:
    (gradient of W, gradient at the layer's input)."""
    d_pre = d_out * (1 - h_out ** 2)             # tanh'(z) = 1 - tanh(z)**2
    return h_in.T @ d_pre, d_pre @ W.T


def ordinary_backward():
    """Keep every activation. Returns (gradients, most arrays held at once)."""
    hs = [x]                                     # hs[i] is the input of layer i
    for W in weights:
        hs.append(layer(hs[-1], W))              # every activation is stored
    d = hs[-1]                                   # loss = 0.5 * sum(h ** 2), so d(loss)/dh = h
    grads = [None] * LAYERS
    for i in reversed(range(LAYERS)):
        grads[i], d = layer_backward(hs[i], hs[i + 1], weights[i], d)
    return grads, len(hs)


def checkpointed_backward(k):
    """Keep only the input of every k-th layer. Returns (gradients, most arrays held at once)."""
    checkpoints, h = {}, x
    for i, W in enumerate(weights):              # forward pass
        if i % k == 0:
            checkpoints[i] = h                   # kept
        h = layer(h, W)                          # everything else is dropped
    d = h
    grads = [None] * LAYERS
    most_held = 0
    for s in reversed(range(0, LAYERS, k)):      # backward pass, segment by segment
        hs = [checkpoints[s]]
        for i in range(s, s + k):
            hs.append(layer(hs[-1], weights[i])) # rebuild this segment's activations
        most_held = max(most_held, len(checkpoints) + k)
        for i in reversed(range(s, s + k)):
            grads[i], d = layer_backward(hs[i - s], hs[i - s + 1], weights[i], d)
        del hs                                   # the segment's activations are freed
    return grads, most_held


forward_calls = 0
reference, held = ordinary_backward()
print(f"ordinary backpropagation : holds {held} arrays, computes {forward_calls} layers")

print(f"\n{'k':>3}{'arrays held':>13}{'layers computed':>17}{'largest gradient difference':>30}")
for k in [1, 2, 4, 8, 16]:
    forward_calls = 0
    grads, held = checkpointed_backward(k)
    worst = max(np.abs(g - r).max() for g, r in zip(grads, reference))
    print(f"{k:>3}{held:>13}{forward_calls:>17}{worst:>30.1e}")
```

```text
ordinary backpropagation : holds 17 arrays, computes 16 layers

  k  arrays held  layers computed   largest gradient difference
  1           17               32                       0.0e+00
  2           10               32                       0.0e+00
  4            8               32                       0.0e+00
  8           10               32                       0.0e+00
 16           17               32                       0.0e+00
```

The gradients are identical to the last bit, not merely close: checkpointing does the same arithmetic on the same numbers, later. The cost is in the third column. Every layer is computed twice, 32 layer evaluations instead of 16, which is the "one extra forward pass".

The memory held is `16 / k` checkpoints plus the `k` arrays rebuilt for one segment. With `k = 1` every input is a checkpoint and nothing is saved; with `k = 16` there is one checkpoint and the whole network is rebuilt at once, which again saves nothing. The sum `16 / k + k` is smallest when the two parts are equal, at `k = 4`, the square root of the number of layers: 8 arrays instead of 17. For a transformer the usual choice is simpler, one checkpoint per block, because one block's activations are already a small share of the total. A real implementation can also skip recomputing the final segment, since its activations are still in memory when the backward pass begins.

</details>
