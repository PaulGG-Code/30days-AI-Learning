
# Lesson 63: The modern transformer block: what changed since the original

## A familiar machine, rebuilt

Our explorer comes back to the machine built in lesson 40, the small decoder-only transformer in numpy, with a notebook of changes collected from published model descriptions. None of the changes is dramatic. The attention calculation is the same as it was. What has changed is nearly everything around it: where the normalisation sits, which normalisation it is, what the feed-forward layer looks like, and which parameters were found to be unnecessary.

This lesson walks through those changes one at a time, rebuilds lesson 40's model with all of them, and then counts where the parameters are. One caution before we start. Published models differ from each other in these details, and details of unpublished models are not known. So this lesson says "common in published models", never "what model X uses". The worked example throughout is the sentence from lesson 40, "the explorer crossed the old stone bridge", going through a two-block model in `modern_block_forward_pass.py`.

## Decoder-only became the standard

The original transformer (Day 13) was built for translation and had two stacks. An **encoder** read the whole source sentence, with every position free to look at every other. A **decoder** wrote the translation one token at a time, looking back at its own output through a causal mask and across at the encoder's result through a second attention layer called cross-attention.

A language model that generates text needs only the second half. Remove the encoder and the cross-attention, and what remains is a stack of blocks with masked self-attention: the **decoder-only** transformer of lessons 40 and 41. It became the standard design for large language models for practical reasons:

*   **One training signal fits all text.** Predicting the next token needs no paired data (source and translation), only text.
*   **Every task becomes continuation.** The question and the answer are one sequence. Translation, summarising and conversation are all "continue this text", so one model and one interface cover them.
*   **Every position is a training example.** With the causal mask, a sequence of `T` tokens gives `T` predictions in one pass (lesson 40).
*   **One kind of block.** A single repeated unit is easier to scale, optimise and reason about than two stacks joined together.

The other designs have not gone away. Encoder-only models, which read text in both directions, are still a common choice for producing embeddings for retrieval (lesson 43) and for classification. Encoder-decoder models remain common where input and output are different kinds of thing, as in speech recognition. For generating text, decoder-only is the default, and it is what the rest of this stage assumes.

## Pre-normalisation: keep the main path clear

A block has two sub-layers, attention and feed-forward, each wrapped in a residual connection (lesson 56). The question is where the normalisation goes. The original transformer normalised *after* the addition: `x = norm(x + sublayer(x))`. This is **post-normalisation**. The arrangement now common in published models normalises only the copy of `x` that the sub-layer reads: `x = x + sublayer(norm(x))`. This is **pre-normalisation**, and lesson 40 already used it:

```python
        x = x + self_attention(rms_norm(x, block["norm1_gain"]), block)     # normalise, THEN attend
        x = x + feed_forward_gated(rms_norm(x, block["norm2_gain"]), block)  # normalise, THEN process
```

The difference is what sits on the main path. With post-normalisation, every block rescales the running vector `x` (the **residual stream**), so a gradient travelling from the last block to the first passes through a normalisation at every step. With pre-normalisation, the stream is only ever added to. There is an uninterrupted path of additions from the first embedding to the last block, and the gradient travels along it unchanged. Deep stacks train more reliably this way, with less dependence on a carefully tuned warmup.

Pre-normalisation has one consequence that is easy to forget. Since nothing rescales the stream itself, its values drift as blocks write into it. Our untrained model shows it:

```text
  rms of the residual stream    0.14 -> 1.10 -> 1.39   (input, after block 1, after block 2)
  after the final RMS norm      rms 1.00
```

The typical size of the numbers grows from 0.14 to 1.39 across two blocks. That is why a pre-norm model needs one more normalisation after the last block, before the logits. Leave it out and the output layer receives numbers on whatever scale the stack happened to produce.

## A simpler normalisation: RMS norm

Layer normalisation (lesson 40) does two things to each position's vector: it subtracts the mean (recentring), and it divides by the spread (rescaling). Then it applies a learned gain and a learned bias. A published simplification, **RMS normalisation**, keeps only the rescaling. It divides the vector by its **root mean square**, the square root of the average of the squared entries, which measures the typical size of the entries:

```python
def rms_norm(x, gain):
    """Divide each position's vector by its root mean square, then a learned gain. No mean, no bias."""
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-5)
    return gain * x / rms
```

The small constant `1e-5` only guards against dividing by zero. On one vector of eight numbers:

```text
1. Layer norm and RMS norm on one vector
  input      [ 2.  -1.   0.5  3.5 -2.   1.5  0.   2.5]   mean 0.875  rms 1.936
  layer norm [ 0.65 -1.09 -0.22  1.52 -1.66  0.36 -0.51  0.94]   mean -0.000  rms 1.000
  RMS norm   [ 1.03 -0.52  0.26  1.81 -1.03  0.77  0.    1.29]   mean 0.452  rms 1.000
  on a vector whose mean is already 0 the two agree: largest difference 0.0e+00
```

Both outputs have a root mean square of 1, which is the property that keeps a deep stack's numbers in a steady range. They differ in one way: layer norm's output has mean 0, RMS norm's keeps the sign and proportions of the input (it is the input divided by 1.936). When the mean is already zero, the two are the same calculation, as the last line confirms.

The published argument for RMS norm is that the rescaling is what helps training, and the recentring adds little. Dropping it removes one pass over the vector and half the parameters of the layer (a gain, no bias). The saving per layer is small, but the layer runs twice per block on every token. Do not expect a better model from this change. Expect a slightly simpler and cheaper one that trains about as well.

## The feed-forward layer: smoother activations and a gate

Lesson 40's feed-forward layer widened each vector to four times its size, applied ReLU, and narrowed it back. Two things have changed here.

**The activation.** ReLU, `max(0, x)`, has a sharp corner at zero and outputs exactly zero for every negative input. Two smooth replacements are common. **GELU** multiplies `x` by the probability that a standard normal random number is smaller than `x`. **SiLU** (also called swish) multiplies `x` by `sigmoid(x)`.

```text
2. Three activation functions at the same inputs
  x        -3.00   -1.00   -0.10    0.00    0.10    1.00    3.00
  ReLU     0.000   0.000   0.000   0.000   0.100   1.000   3.000
  GELU    -0.004  -0.159  -0.046   0.000   0.054   0.841   2.996
  SiLU    -0.142  -0.269  -0.048   0.000   0.052   0.731   2.858
```

For large positive inputs all three pass the value through, and for large negative inputs all three are near zero. In between, the smooth ones dip slightly below zero and have no corner, so a hidden unit with a slightly negative input still passes a little gradient instead of none.

**The gate.** The second change is to the shape of the layer. A gated feed-forward layer of the kind usually called **SwiGLU** computes two widened versions of the input and multiplies them, element by element, before narrowing back:

```python
def feed_forward_gated(x, block):
    """SwiGLU-style: one branch decides how much to let through, the other says what."""
    gate = silu(x @ block["W_gate"])          # (T, ff_hidden)
    content = x @ block["W_up"]               # (T, ff_hidden)
    return (gate * content) @ block["W_down"]  # multiply element by element, then narrow back
```

The word "gate" is loose here: a SiLU output is not confined between 0 and 1. What matters is the multiplication. Each hidden unit is the product of two different weighted sums of the input, which a single ReLU layer cannot compute directly. Published comparisons report a small, consistent improvement from this form at equal parameter count. That is an experimental finding, not something anyone can derive.

"At equal parameter count" needs care, because the gated layer has three matrices where the classic one has two. The usual fix is to shrink the hidden size to two thirds: `3 * d * (8d/3)` equals `2 * d * 4d`, both `8 * d * d`. That is why the example uses `d_model = 24`, so the hidden size is a whole number:

```text
3. Feed-forward layer: parameters for d_model = 24
  classic, hidden size 96: 2 matrices + 2 biases = 4728
  gated,   hidden size 64: 3 matrices, no biases  = 4608
```

The matrices hold 4,608 numbers either way. The classic layer's extra 120 are its biases.

## Weight tying and dropping biases

Two more changes remove parameters.

**Weight tying.** The model has a table at each end. At the input, the token embedding turns token number `k` into row `k` of a `vocab_size` by `d_model` table. At the output, a matrix of the same size (transposed) turns the final vector into one score per token. Weight tying uses the same table for both:

```python
    logits = x @ token_embedding.T                       # weight tying: reuse the embedding table
```

The score for token `k` is now the dot product of the final vector with token `k`'s own embedding: the model predicts a token by producing a vector that points the same way as that token's embedding. The saving is one whole `vocab_size * d_model` matrix. Tying was used in the original transformer and is common in published small and medium models. It is not universal: some published large models keep two separate tables, and at that size the saving is a small share of the total, as the count below shows.

**No biases.** Every linear layer in lesson 40's feed-forward network added a bias vector, and each layer norm had one too. In a block where every sub-layer reads a freshly normalised input and writes into a residual stream, these constants contribute little, and many published models leave them out: linear layers are a matrix multiplication and nothing else, and each normalisation has a gain only. Our attention layer in lesson 40 already had none.

## The rebuilt model, end to end

With every change in place, the forward pass is short:

```python
def transformer(ids, verbose=False):
    x = token_embedding[ids] + position_embedding[:len(ids)]
    stream = [np.sqrt(np.mean(x ** 2))]                  # size of the numbers in the residual stream
    for block in blocks:
        x = x + self_attention(rms_norm(x, block["norm1_gain"]), block)     # normalise, THEN attend
        x = x + feed_forward_gated(rms_norm(x, block["norm2_gain"]), block)  # normalise, THEN process
        stream.append(np.sqrt(np.mean(x ** 2)))
    x = rms_norm(x, final_gain)                          # the stream itself is normalised only here
    logits = x @ token_embedding.T                       # weight tying: reuse the embedding table
```

```text
4. Forward pass of the modern-style model on: the explorer crossed the old stone bridge
  token + position embeddings   shape (7, 24)
  rms of the residual stream    0.14 -> 1.10 -> 1.39   (input, after block 1, after block 2)
  after the final RMS norm      rms 1.00
  logits = x @ token_embedding.T shape (7, 12)
  leak test (change the last word): 0.00 0.00 0.00 0.00 0.00 0.00 0.82
```

Seven tokens in, seven rows of twelve logits out, and lesson 40's leak test still passes: changing the last word moves only the last position. One line is still old-fashioned. The model learns about order from `position_embedding`, a table with one row per position. The next lesson replaces it.

Be clear about what this example does not show. The weights are random and nothing is trained, so it cannot show that any of these choices gives a better model. It shows what each one computes. The evidence that they help comes from published experiments on deep models and large datasets, at a scale no browser can reach, and each gain is modest. A large lab's block also includes things we have left out, such as the batch dimension and careful initialisation (lesson 56).

## Where the parameters are

Counting needs only the shapes. For width `d` (our `d_model`):

*   token embedding: `vocab_size * d`
*   attention, per block: four `d` by `d` matrices (query, key, value, output), so `4 * d * d`
*   feed-forward, per block: `8 * d * d`, classic or gated
*   normalisation: `d` per layer, which is negligible

So a block holds about `12 * d * d` parameters, two thirds of them in the feed-forward layer, and the whole model about `vocab_size * d + 12 * n_blocks * d * d`. The number of heads does not appear: heads split the same matrices into slices. The example's `count_parameters` function applies these formulas, and its total for the tiny model matches the arrays actually created:

```text
5. Parameters of the tiny model, lesson-40 style and modern style
  token embedding        288     288
  position table         192     192
  attention             4608    4608
  feed-forward          9456    9216
  normalisation          240     120
  output projection      288       0
  total                15072   14424   (arrays above hold 14424: the formula is right)
```

A twelve-word vocabulary makes the embedding look tiny. A configuration of a more realistic shape, though still small, tells a different story:

```text
6. A concrete configuration: 32,000 tokens, d_model 512, 8 blocks, context 1,024
  token embedding     16,384,000
  position table         524,288
  attention            8,388,608
  feed-forward        16,773,120
  normalisation            8,704
  output projection            0
```

About 42 million parameters, and the single embedding table holds as many as all eight feed-forward layers together. Without weight tying there would be a second 16 million at the output, and the two tables would make up more than half the model.

## How the count changes with width, depth and vocabulary

The formula says how each size acts. Width enters the blocks squared and the embedding once. Depth multiplies the blocks only. Vocabulary touches the embedding only.

```text
7. How the total moves when one size changes
  base (as in part 6)            42.1M   embeddings 38.9%  attention 19.9%  feed-forward 39.9%
  width x2 (d_model 1024)       134.5M   embeddings 24.4%  attention 25.0%  feed-forward 49.9%
                                 3.20 times the base
  depth x2 (16 blocks)           67.2M   embeddings 24.4%  attention 24.9%  feed-forward 49.9%
                                 1.60 times the base
  vocabulary x2 (64,000)         58.5M   embeddings 56.0%  attention 14.3%  feed-forward 28.7%
                                 1.39 times the base
  d_model 4096, 32 blocks      6577.7M   embeddings  2.0%  attention 32.6%  feed-forward 65.3%
                               156.32 times the base
```

Doubling the width multiplies the blocks by four and the total by 3.2. Doubling the depth doubles the blocks. Doubling the vocabulary of a small model adds 39%, all of it in one table. The last row is the pattern to remember: as width and depth grow, the blocks swamp everything else, the embedding falls to 2% of the total, and the model's parameters are, to a good approximation, `12 * n_blocks * d * d`, one third attention and two thirds feed-forward.

Two things the count leaves out. The context length adds no parameters at all once the position table is gone, yet it drives the cost of running the model, which is lesson 65's subject. And a parameter count says how much the model can store, not how much computing it takes to train, which is lesson 66's.

## Common mistakes, and how to know it works

1.  **Forgetting the final normalisation.** In a pre-norm model the stream is never rescaled inside the stack. Without the last norm, the logits inherit an arbitrary scale.
2.  **Comparing feed-forward layers at the same hidden size.** A gated layer with hidden size `4 * d` has half as many parameters again as the classic one. A fair comparison shrinks it to two thirds.
3.  **Tying the weights with the wrong scale.** The shared table now sets the size of the logits. If the embeddings start large, the first logits are large and the first loss is far above `log(vocab_size)`. Check the loss before training (lesson 41).
4.  **Counting a tied table twice** when reporting a model's size, or forgetting that a count without tying includes it twice.
5.  **Changing the architecture of a trained model.** These are choices made before training. Trained weights were fitted to the layers they were trained with: you cannot swap layer norm for RMS norm, or tie two tables, in an existing checkpoint and expect it to work.

Signs that an implementation is right: after every normalisation the root mean square is 1; the leak test still shows zeros; the parameter formula matches the count of the arrays; and the loss before training is close to `log(vocab_size)`.

When is none of this worth doing? For a small model trained for an experiment, lesson 40's block works well, and the differences are within the noise between two random seeds. The changes earn their place in deep models trained for a long time, and each should be judged the same way as any other change: by held-out loss at equal parameter count and equal training budget.

## Where this leads

Our explorer's machine is now built the way published models commonly are: decoder-only, normalised before each sub-layer with RMS norm, a gated feed-forward layer, one shared embedding table, and no biases. One part is still from the first design: the table that tells the model where each token sits, which stops dead at its last row. Lesson 64 removes that table and builds position into attention itself, by rotating queries and keys.

---

*"The engine was right the first time; what the years changed was the fittings, and the habit of counting what each one costs."*

**End of Lesson 63**

---
