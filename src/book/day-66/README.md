
# Lesson 66: How big should it be? Parameters, compute and scaling laws

## Before the expedition, the budget

Our explorer has the plans for the machine (lesson 63), knows how it tells positions apart (lesson 64) and what it costs to run (lesson 65). Before building a large one, there is a question no blueprint answers: how large? A bigger model can learn more, but it needs more data to learn it from and more computing to get through that data. Three numbers are tied together: the number of parameters, the number of training tokens, and the compute that pays for both.

This lesson first shows how to estimate those numbers with arithmetic, before any training. Then it turns to the empirical finding that made large models plannable: loss falls smoothly, close to a power law, as models, data and compute grow. We reproduce the method behind that finding at toy scale, including the part that is usually left out, where the extrapolation goes wrong.

The two example files are `parameters_compute_memory.py` (arithmetic) and `toy_scaling_laws.py` (a family of small trained models).

## Parameters, once more

Lesson 63 gave the count for a modern-style model: `vocab_size * d` for the tied embedding, plus about `12 * d * d` for each block, where `d` is the width (`d_model`). Three shapes will serve as examples. They are illustrations, not descriptions of any real model.

```text
1. Parameters of three shapes (vocabulary 32,000)
   name    d_model  blocks      parameters  of which in blocks
   small       512       8      41,554,432               60.6%
   medium     1536      16     502,187,520               90.2%
   large      4096      32   6,573,527,040               98.0%
```

## Compute: about six operations per parameter per token

How much arithmetic does training take? The unit is the **FLOP**, one floating-point operation: one addition or one multiplication of two decimal numbers. There is a widely used rule of thumb:

`training compute = 6 * N * D` FLOPs, for `N` parameters and `D` training tokens.

The 6 can be seen in a single matrix. A matrix `W` with `N` entries multiplies each token's vector once. In the forward pass every entry takes part in one multiplication and one addition: `2 * N` operations. The backward pass (lesson 38) does two things of the same size: it computes the gradient for `W`, and it passes a gradient back to the layer below. That is about `4 * N`. The example counts this on real shapes:

```python
forward_ops = 2 * (x @ W).size * d_in                      # each of d_out outputs: d_in multiply-adds
backward_ops = 2 * np.outer(x, dy).size + 2 * (dy @ W.T).size * d_out
```

```text
2. Operations for one token through one matrix of shape (512, 1365)
   parameters N = 698,880;  forward 1,397,760 = 2 N;  backward 2,795,520 = 4 N;  together 6 N
```

A transformer is mostly such matrices, each used once per token, so the rule follows:

```text
   Training compute = 6 * N * D floating-point operations (FLOPs), for D training tokens
   name      parameters N    D = 1 billion tokens   D = 100 billion tokens   days at 10^15 FLOPs/s
   small       41,554,432                 2.5e+17                  2.5e+19                     0.3
   medium     502,187,520                 3.0e+18                  3.0e+20                     3.5
   large    6,573,527,040                 3.9e+19                  3.9e+21                    45.6
   (10^15 operations per second is a round number for illustration, not a real machine.)
   Generating text needs only the forward pass: about 2 * N operations per token.
```

This is an approximation, and it is worth knowing what it glosses over. It ignores the normalisations, the softmax and the activation functions, which are small. It ignores attention's table of scores, which is not small for long sequences (lesson 65). A more careful count for the small model:

```text
   The rule against a more careful count: small model, forward pass, operations per token
   rule: 2 * N                                      83,108,864
   block matrices + output layer                    83,091,456
   ... + attention score tables at T = 512           87,285,760   (1.05 times the rule)
   ... + attention score tables at T = 4096         116,645,888   (1.40 times the rule)
```

At a sequence length of 512 the rule is within 5%. At 4,096 it is 40% too low for this narrow model. Use it for what it is: a way to get the order of magnitude right before committing to anything. It also counts operations, not seconds. How many operations per second a machine actually delivers is the subject of lesson 67.

## Memory: bits per weight

The memory needed to hold a model is the parameter count times the size of one number. Lesson 42 showed that weights can be stored in fewer bits than the 32 they are usually trained with:

```text
3. Memory to hold the weights, by bits per weight
   name       32-bit     16-bit      8-bit      4-bit    while training (32-bit, Adam)
   small      0.17 GB    0.08 GB    0.04 GB    0.02 GB        0.66 GB + activations
   medium     2.01 GB    1.00 GB    0.50 GB    0.25 GB        8.04 GB + activations
   large     26.29 GB   13.15 GB    6.57 GB    3.29 GB      105.18 GB + activations
```

The last column is the reason training needs far more memory than running. Training holds, for every weight, the weight itself, its gradient, and the two running averages that Adam keeps (lesson 36): four numbers where inference holds one. On top come the activations of every layer for every token in the batch, which the backward pass needs. And at inference there is the key-value cache of lesson 65, which is counted separately from the weights.

## The finding: loss falls as a power law

So a model of any size can be costed. Which size is worth paying for? For a long time the honest answer was "train it and see". What changed this was a set of published measurements on transformer language models, repeated since by many groups. They found that the held-out loss falls smoothly and predictably as the model grows, as the training data grows, and as the compute grows, across many orders of magnitude, as long as the other two are not holding it back. The shape of the fall is close to a **power law**:

`loss = a * size ** (-b)`

Here `a` and `b` are positive constants found by fitting. A power law has a simple signature. Take logarithms of both sides and it becomes `log(loss) = log(a) - b * log(size)`: a straight line when both axes are logarithmic, with slope `-b`. In words: every doubling of the size multiplies the loss by the same factor. The first doubling and the tenth give the same relative improvement, while costing very different amounts.

A straight line can be extended. Train a few small models, fit the line, and read off what a model ten times larger should achieve. That is the method, and it is easy to try.

## The method at toy scale

The second example invents a small language so that the answer is known. There are 16 tokens, and the next token depends on the previous two through a hidden rule: a strong effect of the previous token, a weaker effect of the one before, and a weaker effect still of the pair together. Because we wrote the rule, we can compute its entropy, 1.422. No model can have a lower loss than that. This **floor** exists for real text too (text is not fully predictable), but there nobody knows its value.

The family is six one-hidden-layer language models in the style of lesson 39, with 96 to 3,072 parameters, each doubling the last. Each is trained with Adam on a single pass over fresh data, so that "training tokens" means what it means for a large model: tokens seen once. The loss is recorded after 2,048 tokens, 4,096, and so on up to 65,536.

```text
Loss of guessing uniformly: log(16) = 2.773.  Floor (entropy of the rule): 1.422

1. Loss after training, by model size (rows) and training tokens (columns)
   parameters    2,048   4,096   8,192  16,384  32,768  65,536
           96    2.660   2.543   2.458   2.403   2.365   2.325
          192    2.605   2.436   2.259   2.168   2.082   2.030
          384    2.375   2.119   1.924   1.835   1.791   1.771
          768    2.208   1.935   1.788   1.708   1.657   1.630
        1,536    1.976   1.792   1.712   1.661   1.613   1.577
        3,072    1.837   1.748   1.706   1.665   1.608   1.572
```

Read along a row and more data helps, by less each time. Read down a column and a bigger model helps, by less each time. The smallest model stays far from the floor however much data it sees: it is limited by its size. The largest is still improving at the right-hand edge: it is limited by its data.

## Fit a line, extrapolate, and check

Now the method, with an honest test: fit the line on the four smallest models, and predict the two largest, which the fit has not seen.

```python
def fit_power_law(x, y):
    """Least-squares line through (log x, log y). Returns a function x -> prediction, and the slope."""
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    return (lambda new_x: np.exp(intercept) * np.asarray(new_x, dtype=float) ** slope), slope
```

```text
2. Loss against model size at 65,536 tokens: fit the 4 smallest models, predict the 2 largest
   slopes on log-log axes: loss -0.17, loss above the floor -0.72
   parameters  measured  line through loss  line through (loss - floor) + floor
        1,536     1.577              1.422                               1.551
        3,072     1.572              1.261                               1.500
   The first line would cross the floor (1.422) at about 1,686 parameters: impossible.
```

The first attempt fits a line to the loss itself, and fails badly. It predicts 1.261 for the largest model, below the lowest loss that is possible at all. A power law heads for zero; a real loss heads for its floor. The repair is to fit the part of the loss that can be removed, `loss - floor`. That does better (1.551 against a measured 1.577), but it is still too hopeful for the largest model, which gained almost nothing from doubling. The reason is in the grid: at 65,536 tokens the largest model is short of data, and a line fitted on models that were not short of data knows nothing about that.

So grow the data with the model:

```text
3. Grow model and data together: each step doubles both (4 times the compute)
   parameters   tokens  measured  predicted from the first 4 steps
           96    2,048     2.660       (fit)
          192    4,096     2.436       (fit)
          384    8,192     1.924       (fit)
          768   16,384     1.708       (fit)
        1,536   32,768     1.613       1.604
        3,072   65,536     1.572       1.531
```

One step beyond the fitted range, the prediction is close: 1.604 against 1.613. Two steps beyond, it is too hopeful again. Our family's curve is not an exact power law: the early models were learning the strong, easy part of the rule, and the later ones are working on the weak part, which yields more slowly. A line fitted to four points over a factor of eight in size cannot know that.

This is the honest state of the method. It works a modest distance past what was measured. It fails when something that was not a limit becomes one: the floor, the amount of data, or a new and harder part of the problem. Published scaling laws were fitted over far wider ranges than ours, with each model tuned separately and runs repeated, and they are still summaries of measurements, not laws of nature. We also used one random seed and one learning rate for every size, which a careful study would not.

## A fixed budget: bigger model or more data?

Compute is `6 * N * D`, so one budget can be spent many ways: a small model on many tokens or a large model on few. In our grid, doubling the model and halving the tokens leaves the compute unchanged, so each budget is a diagonal. (The rule over-counts for our tiny models, whose embedding tables are mostly looked up, not multiplied, but along one row the comparison is fair.)

```text
4. Fixed compute = 6 * parameters * tokens. Each row: one budget, split in different ways.
   Loss above the floor; * marks the best split.
   compute (FLOPs)     N=96    N=192    N=384    N=768   N=1536   N=3072   tokens for the best N
         9,437,184   0.981    0.837    0.697*   0.786        -        -       4,096
        18,874,368   0.943    0.747    0.503*   0.514    0.555        -       8,192
        37,748,736   0.903    0.660    0.413    0.366*   0.371    0.415       8,192
        75,497,472       -    0.608    0.370    0.286*   0.290    0.326      16,384
       150,994,944       -        -    0.349    0.235*   0.239    0.284      32,768
       301,989,888       -        -        -    0.208    0.191*   0.243      32,768
   Compute grew 32 times; the best model grew 4 times, and the best loss above the floor fell from 0.697 to 0.191.
   That is a slope of -0.37 on log-log axes: halving the remaining loss costs about 6.4 times the compute.
```

Every row has a best split somewhere in the middle. In the third row, the smallest model sees 65,536 tokens and cannot use them (0.903); the largest sees 2,048 and has barely started (0.415); the model in between does best (0.366). As the budget grows, the best model grows and so does the best amount of data. This is the toy version of a published result: for each compute budget there is a best model size, and spending the whole budget on parameters or on data wastes it. One widely cited study concluded that parameters and training tokens should grow in roughly equal proportion. If that holds, the arithmetic is simple: since compute is their product, each grows with its square root, and a hundred times the compute buys a model ten times larger trained on ten times the data. Do not read our toy's own ratio (model times 4, data times 8) as evidence about real models.

## Depth or width?

A parameter budget can also be spent on different shapes, since blocks hold about `12 * n_blocks * d * d`:

```text
4. Shapes whose blocks hold about 453 million parameters (12 * n_blocks * d_model^2)
   blocks  d_model  parameters in blocks  embedding for 32,000 tokens  sub-layers in sequence
        1     6144           452,984,832                  196,608,000                       2
        4     3072           452,984,832                   98,304,000                       8
       16     1536           452,984,832                   49,152,000                      32
       64      768           452,984,832                   24,576,000                     128
      256      384           452,984,832                   12,288,000                     512
```

The extremes are poor choices for clear reasons. One enormous block gives attention a single chance to gather information and no later layer to build on the result (lesson 40: depth is where relations between relations come from). Hundreds of narrow blocks squeeze everything a position knows into a short vector, are harder to train, and must run one after another, which is slow. Between the extremes, the published finding is reassuring: across a broad range of sensible shapes, loss depends mainly on the total number of parameters and only weakly on how they are arranged. In practice, published models grow depth and width together.

## Diminishing returns, and why scaling still drove progress

A power law is a law of diminishing returns. In our toy, halving the remaining loss cost about 6.4 times the compute, every time. For real language models the published slopes are shallower than ours, so each step costs more. Why, then, did growing models work so well?

*   **Predictability.** A smooth curve lets people plan. A result that can be forecast from small experiments is one that large budgets can be committed to.
*   **Budgets grew by orders of magnitude.** A power law punishes doubling and rewards multiplying by a thousand. Hardware and investment supplied the thousands.
*   **Small changes in loss are large changes in ability.** The easy tokens are predicted well early. The last improvements in loss come from the hard ones: the fact, the correct step in an argument, the right line of code. Usefulness depends on those.
*   **The line itself can move.** Better architectures (lesson 63), data and training recipes shift the whole curve down, so the same compute buys more.

None of this says the lines continue for ever. Each published curve describes the range that was measured.

## Common mistakes, and how to know your estimate is sound

1.  **Extrapolating far from few points.** Hold back your largest runs, predict them from the smaller ones, and see how wrong you are before trusting the line any further.
2.  **Forgetting the floor.** A line through the raw loss will promise the impossible. With real text the floor is unknown and has to be fitted as well, which adds uncertainty.
3.  **Scaling one thing.** A bigger model on the same data, or more data for the same model, runs out of benefit.
4.  **Comparing badly tuned runs.** If the larger models are trained with settings chosen for the smaller ones, the curve bends for reasons that have nothing to do with size.
5.  **Treating FLOPs as time, or parameters as quality.** The first depends on hardware, the second on data and training.

When is all this the wrong tool? When you are not training from scratch on plentiful data. With a small fixed dataset the question is overfitting (lesson 36), not scaling. And for most projects the practical question is which existing model fits the memory and speed available (lesson 42), which the first half of this lesson answers with arithmetic.

## Where this leads

Our explorer can now put numbers on a plan: this many parameters, this many tokens, this many operations, this much memory. But operations are not seconds and gigabytes are not all alike. What turns a count of FLOPs into days of training is the machine: how fast it multiplies, how much it can hold, and how precisely it stores a number. Lesson 67 goes down to the hardware underneath: GPUs, memory and numerical precision.

---

*"A straight line on the right axes is a promise from the past about the future; measure one step further before you believe the next ten."*

**End of Lesson 66**

---
