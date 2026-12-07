
# Lesson 67: The hardware underneath: GPUs, memory and numerical precision

## Weighing the pack

Before a long crossing, our explorer lays everything out on the floor and weighs it. The route is already chosen. What decides whether the crossing is possible is what fits in the pack.

Lesson 66 counted parameters and compute and showed how they are traded against each other. This lesson and the next three are about carrying that plan out: what changes when the small GPT of lesson 41 becomes a model trained on many machines for weeks. We start at the bottom, with the machine itself. What does it actually do, what runs out first, and what happens to numbers when you store them in fewer bits to save room?

One example runs through the lesson: a 12-layer transformer, 768 numbers wide, with a context of 1,024 tokens. That is the shape of the smallest of the original GPT-2 models, published in 2019. By today's standards it is small, which makes it a good thing to weigh.

## Why it is all matrix multiplication

Look back at the numpy transformer of lesson 40. Embedding lookups aside, nearly every line that costs anything is a matrix multiplication: queries times keys, attention weights times values, the two layers of each MLP, the final projection to logits. Training adds the backward pass, which is matrix multiplications again.

A matrix multiplication is a very particular kind of work. Each cell of the result is one row of the first matrix times one column of the second: multiply matching entries, add them up. No cell needs the answer to any other cell. The example file checks this by computing the cells one at a time in a shuffled order:

```text
1. A 64x48 matrix times a 48x32 matrix
   2048 output cells x 48 multiply-adds each = 98,304 multiply-adds
   computed cell by cell in a random order, largest difference from A @ B: 1.4e-14
```

Work with this property is called **parallel**: it can be handed to thousands of workers at once and none of them has to wait for another. (The difference of `1.4e-14` is not an error. Adding the same numbers in a different order gives a slightly different rounding, a theme we return to below.)

## What an accelerator is, and what runs out first

An ordinary processor (CPU) has a handful of powerful cores, built to run complicated programs with many branches. A **GPU** (graphics processing unit) was designed for drawing images, which is also a matter of doing the same simple arithmetic for millions of pixels at once. It has thousands of simple arithmetic units and is poor at everything else. That turned out to be exactly what neural networks need. **Accelerator** is the general word for any chip built this way, whether or not it descends from graphics hardware.

Two facts about accelerators matter for everything that follows.

First, an accelerator has **its own memory**, separate from the computer's main memory and usually much smaller. Everything a training step touches must sit in that memory.

Second, the two limits fail differently. If the chip is too slow, training takes longer. If the memory is too small, training does not start: the program stops with an out-of-memory error. Speed is a cost; memory is a wall. That is why, in practice, memory is the first limit people hit, and why so much of this lesson is about it.

## What occupies memory during training

Four things, for a model with `n` weights:

1.  **The weights**: `n` numbers.
2.  **The gradients**: one per weight, so `n` more.
3.  **The optimiser state.** Adam (lessons 36 and 41) keeps two running averages for every weight, so `2n` more. Plain gradient descent keeps none.
4.  **The activations.** Backpropagation (lesson 38) needs the intermediate results of the forward pass to compute gradients, so they are kept until the backward pass has used them.

The first three depend only on the model. The fourth depends on how much data passes through at once: it grows in proportion to the **batch size** (sequences per step) times the **sequence length**, and the attention scores, one for every pair of positions, grow with the square of the sequence length.

The example builds an estimator from exactly these four parts:

```python
def training_memory(cfg, batch, seq_len, weight_bytes=4, activation_bytes=4,
                    optimiser_copies=2, checkpointing=False):
    """Bytes needed for one training step, split by what occupies them."""
    n = count_parameters(cfg)
    return {
        "weights": n * weight_bytes,
        "gradients": n * weight_bytes,
        "optimiser state": n * weight_bytes * optimiser_copies,   # Adam: 2 copies
        "activations": activation_numbers(cfg, batch, seq_len, checkpointing) * activation_bytes,
    }
```

`count_parameters` adds up the tables and matrices of lesson 40's blocks. `activation_numbers` counts the arrays a block produces for each token: about 16 arrays of the model's width, plus the attention scores.

```text
2. A 12-layer transformer, 768 wide: 124.4 million weights
   Training with Adam, batch 8, sequences of 1024 tokens, 32-bit numbers:
   weights           0.46 GB
   gradients         0.46 GB
   optimiser state   0.93 GB
   activations      16.57 GB
   total            18.42 GB
```

The parameter count agrees with the published figure for this configuration, about 124 million. The weights themselves are under half a gigabyte. Training them needs about forty times that, and nine tenths of it is activations. Anyone who sizes a training job from the weight file alone is wrong by a very large factor.

```text
   Total for other settings (GB):
   batch 8, length 1024 (as above)     18.4
   batch 16, length 1024               35.0
   batch 8, length 2048                53.0
   batch 8, 16-bit activations         10.1
   batch 8, gradient checkpointing      6.3
   batch 1, length 1024                 3.9
```

Doubling the batch nearly doubles the total. Doubling the sequence length nearly triples it, because of the squared term. The fourth and fifth rows are the two memory-saving techniques of this lesson.

Treat these numbers as estimates. A real framework frees some arrays early, keeps temporary copies of others, and has faster attention routines that never store the full table of scores. Expect the true figure to differ by a modest factor, and measure it on a short run before committing to a long one. The proportions are what stay true: activations dominate, and they scale with batch size and sequence length.

## Numbers in 32 and 16 bits

Lesson 42 squeezed finished weights into 8-bit integers for inference. Training needs fractions and a huge range of sizes, so it uses **floating-point** numbers: scientific notation in binary. A floating-point number stores a sign, an **exponent** (how big, as a power of two) and a **fraction** (the significant digits). The bits are divided like this:

| Format | Exponent bits | Fraction bits | Significant decimal digits | Largest value |
| :--- | :--- | :--- | :--- | :--- |
| 32-bit (float32) | 8 | 23 | about 7 | about 3.4e38 |
| 16-bit (float16) | 5 | 10 | about 3 | 65,504 |
| bfloat16 | 8 | 7 | 2 to 3 | about 3.4e38 |

Float16 gives up both range and precision. **bfloat16** is a 16-bit format designed for machine learning that makes a different trade: it keeps float32's full exponent, so the same enormous range, and pays with even fewer digits. numpy has float32 and float16 built in; the example simulates bfloat16 by keeping only the top 16 bits of a float32.

```text
3. The same numbers in three formats
   value              float32       float16    bfloat16 (simulated)
   0.1            0.100000001  0.0999755859             0.100097656
   1.001           1.00100005    1.00097656                       1
   1234.57         1234.56702          1235                    1232
   70000                70000           inf                   70144
   1e-10       1.00000001e-10             0          1.00044417e-10
```

Three failures are visible. **Rounding error**: none of the formats stores 0.1 exactly, and the 16-bit ones are off in the fourth digit. **Overflow**: 70,000 is beyond float16's largest value and becomes `inf` (infinity), which then spreads through every calculation it touches and usually ends as `nan` ("not a number"). **Underflow**: `1e-10` is below float16's smallest value and silently becomes 0. bfloat16 survives both extremes but cannot tell 1.001 from 1.

## Why a long sum goes wrong

Floating-point numbers are not evenly spaced. The gap between neighbouring values grows with the size of the number: fine near zero, coarse far from it. That has a consequence people rarely expect.

```text
4. Adding 0.01 ten thousand times (the true answer is 100)
   running total in float32: 100.0030
   running total in float16: 32.0000
   in float16, 32 + 0.01 = 32.0: near 32 the gap between neighbouring numbers is 0.03125
```

Once the running total reaches 32, adding 0.01 moves it less than half-way to the next number float16 can store, so the result rounds back to 32. The sum stops growing, with no error and no warning. Float32 has the same disease in a milder form: its answer is off in the sixth digit.

This matters in training in two places. A weight is a running sum of tiny updates, and an update much smaller than the gap around the weight is lost. And any total kept over many steps (a loss summed over a long evaluation, a count of tokens) should live in a wide format.

## Mixed precision

Sixteen-bit activations would halve the largest item in the memory table, and accelerators with 16-bit arithmetic built in also compute faster with them. The last two sections show the two dangers: updates vanish into weights, and small values underflow. **Mixed precision** training is the standard answer, and it has three parts.

1.  **Compute in 16 bits.** The forward and backward passes, where the memory and time go, use the low-precision format.
2.  **Keep a 32-bit master copy of the weights.** The optimiser applies its updates to this copy, where small updates are not lost. A 16-bit copy is made from it for the arithmetic.
3.  **Scale the loss.** Multiply the loss by a large constant before the backward pass. Every gradient is then that many times larger and stays clear of underflow. Divide the constant out again, in 32 bits, before the update.

The example trains one small regression five ways. The model is tiny, but the arithmetic problems are real:

```python
    for _ in range(steps):
        wc = w.astype(compute_dtype)             # low-precision copy for the arithmetic
        error = Xc @ wc - yc                     # forward pass, in the compute format
        grad = Xc.T @ (factor * error)           # backward pass, in the compute format
        grad = grad.astype(np.float32) / np.float32(loss_scale)     # unscale in 32 bits
        w = (w - (lr * grad).astype(weight_dtype)).astype(weight_dtype)
```

```text
5. The same 300 training steps, five ways (final loss as a fraction of the starting loss)
   32-bit everywhere                             1.8e-13
   16-bit everywhere                             2.3e-05
   16-bit compute, 32-bit master weights         6.4e-06
   16-bit compute, 32-bit master, loss x 1024    3.4e-08
   16-bit compute, 32-bit master, loss x 2**24   nan
   why scaling helps: an error of 0.00005 sends back 2.4e-08. The smallest positive float16 is 6.0e-08,
   so float16 stores it as 0.0e+00. Multiplied by 1024 first, it is stored as 2.497e-05 (exact: 2.500e-05).
```

Pure 16-bit training stalls early. The master copy helps a little. Loss scaling brings a further improvement of about two hundred times, because late in training the gradients are exactly the small numbers float16 cannot hold. The remaining distance to the 32-bit run is the rounding of the 16-bit forward pass; for a real network, whose loss never gets near zero, it is far below the noise of training. The last row is the warning: scale too hard and the gradients overflow instead. Frameworks therefore adjust the scale automatically, lowering it when an `inf` appears and raising it slowly otherwise. They also keep a few sensitive operations, typically the loss and large sums, in 32 bits.

With bfloat16, the range is the same as float32's, so the underflow that loss scaling protects against largely disappears, and loss scaling is usually left out. That simplicity is a large part of its appeal. The master copy is needed either way.

## Gradient checkpointing: paying compute for memory

The other memory-saver attacks the activations directly. **Gradient checkpointing** (also called activation checkpointing; no relation to the saved model files of lesson 41) keeps only a few activations during the forward pass, for example the input of each block, and throws the rest away. When the backward pass reaches a block, it runs that block's forward pass again to rebuild what it needs, uses it, and frees it.

Memory falls from "every block's activations" to "one block's activations plus a few saved inputs". In the table above that took the total from 18.4 GB to 6.3 GB. The price is time: roughly one extra forward pass per step. The gradients are identical, since the same arithmetic is done, only later. Exercise 4 has you implement it on a small network and confirm both claims.

## Common mistakes, and how to know it is working

*   **Sizing a job by its weights.** The weights were 2.5% of the total above. Estimate all four parts, then measure.
*   **Constants that do not survive 16 bits.** A mask value of minus one billion becomes `-inf` in float16. A safety constant of `1e-8` in a denominator becomes exactly 0. Both are harmless in 32 bits and both can turn a loss into `nan`.
*   **Accumulating in a narrow format.** A float32 counter that adds 1 per token stops at 16,777,216 and stays there for ever. Keep counters as integers and long sums in 64 bits.
*   **Expecting numpy to show the speed.** Ordinary processors have no fast 16-bit arithmetic, so float16 in numpy is slower than float32. The examples here show the numerical behaviour, not the speed-up, which exists only on hardware built for it.

Mixed precision is working when a short run in mixed precision follows the loss curve of the same run in 32 bits closely, with no `inf` or `nan` anywhere, and when measured memory has dropped as estimated. When not to use these techniques: gradient checkpointing only costs time if the job already fits in memory, and low precision is the wrong choice where the digits are the point, as in much scientific computing.

## How this differs at scale, and where it leads

Our estimator counts arrays for a model that fits on one device with room to spare. A large lab does the same accounting with measured numbers, for models whose weights alone exceed a single accelerator's memory, so the model itself must be divided between devices (lesson 69). The formats, the master copy, the scaled loss and recomputed activations are the same ideas at any size.

Knowing what fits tells us how big one step can be. Lesson 68 turns to the step itself: the large-scale training loop, with big batches, gradient accumulation for when the batch you want does not fit, clipping, and checkpoints from which a run can resume exactly.

---

*"Weigh the pack before the crossing: the mountain does not care how fast you walk if you cannot lift what you must carry."*

**End of Lesson 67**

---
