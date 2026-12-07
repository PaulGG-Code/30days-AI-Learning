
# Lesson 42: Fine-tuning efficiently: LoRA and quantisation

## The cost of teaching a giant

In the last lesson our explorer trained a small GPT from an empty file, and learned at the end that this is rarely the practical route: a pretrained model has already paid for the expensive part. Day 18 described the alternative, fine-tuning, and mentioned a lighter variant called LoRA in a single paragraph. This lesson opens that paragraph up and builds it, together with a second technique for making models cheaper to hold: quantisation.

First, why ordinary fine-tuning is expensive. **Full fine-tuning** means every weight of the model may change. That has three costs:

1.  **Memory while training.** Besides the weights themselves, training keeps a gradient for every weight, and an optimiser such as AdamW keeps two more running averages per weight (lesson 41). The training process needs several times the memory of the model alone.
2.  **Storage afterwards.** The result is a complete new copy of the model. Ten tasks or ten customers mean ten full copies.
3.  **Risk.** With every weight free to move and only a small dataset, the model can overfit the new examples and lose some of what it knew before.

Both techniques in this lesson come from one observation: a trained model contains far more numbers, at far higher precision, than a small change to its behaviour requires.

There are three example files: `lora_low_rank_adaptation.py` and `quantise_weights_8bit.py` run in the browser, and `lora_finetune_causal_lm_colab.py` applies LoRA to a real pretrained language model in Colab.

## LoRA: freeze the matrix, learn a small correction

A transformer is mostly large weight matrices, inside every attention and feed-forward layer. Take one of them, `W`, with `d_out` rows and `d_in` columns. Fine-tuning changes it into `W + update`, where `update` has the same shape as `W`.

**LoRA** (low-rank adaptation, introduced in a 2021 paper) makes one restriction: the update must be the product of two thin matrices.

*   `B` has `d_out` rows and `r` columns.
*   `A` has `r` rows and `d_in` columns.
*   The model uses `W + B @ A`. `W` is frozen; only `B` and `A` are trained.

The number `r` is the **rank**. It is small: 4, 8 or 16 are typical. An input vector is first squeezed by `A` down to `r` numbers and then expanded by `B` back to full size, so whatever the update does, it has to do through a bottleneck `r` numbers wide.

Count the trainable numbers. `W` has `d_out * d_in`. The pair has `r * (d_in + d_out)`. For the matrix in our example, 40 by 60, that is 2,400 against 400 at rank 4. For a 1,000 by 1,000 matrix at rank 8 it is 1,000,000 against 16,000, the calculation Day 18 showed. The saving grows with the size of the matrix.

Here is the whole method, from the first example file:

```python
def train_lora(rank):
    A = rng.normal(0, 1 / np.sqrt(d_in), (rank, d_in))   # small random numbers
    B = np.zeros((d_out, rank))                          # zeros: B @ A = 0, so we START at the pretrained model

    def gradients():
        G = gradient_wrt_weights(W_pretrained + B @ A)   # how the error wants the weights to change
        return [G @ A.T, B.T @ G]                        # chain rule: the share of B, the share of A

    adam([B, A], gradients)                              # W_pretrained itself is never touched
    return B, A
```

Two details matter.

**The starting values.** `B` starts as zeros and `A` as small random numbers. The product `B @ A` is then zero, so training begins exactly at the pretrained model, not at a damaged version of it. They must not both be zero: the gradient for `B` is `G @ A.T` and the gradient for `A` is `B.T @ G`, so if both matrices are zero, both gradients are zero and nothing ever moves. (Exercise 3 lets you see this.)

**The gradients.** `G` is what full fine-tuning would use: how the error wants the whole matrix to change. LoRA cannot apply `G` directly. It passes `G` through the two thin matrices, and only the part of `G` that fits through the bottleneck is learned.

## Three ways to adapt, measured

The example builds a "pretrained" model by fitting a 40 by 60 weight matrix to plenty of data from task A. Task B is the same rule with a shift, and we have only 120 examples of it. The model is adapted three ways, and each result is judged on 2,000 held-out examples.

```text
Method                trainable weights   share of W   test error   gap closed
train nothing                         0        0.0%       0.3519          0%
LoRA, rank 1                        100        4.2%       0.1418         61%
LoRA, rank 2                        200        8.3%       0.0568         86%
LoRA, rank 4                        400       16.7%       0.0176         98%
LoRA, rank 8                        800       33.3%       0.0129         99%
LoRA, rank 16                      1600       66.7%       0.0160         98%
train everything                   2400      100.0%       0.0208         97%
(noise floor: no model can score below about 0.0100 on this test set)
```

"Gap closed" is how much of the distance between the untouched model and the best possible score each method covers. Three things stand out.

A small rank recovers most of the gain. Rank 1, with 100 trainable numbers, closes 61% of the gap. Rank 4, with a sixth of the weights, closes 98%.

More is not better. Rank 16 does slightly worse than rank 8, and training everything does worse than rank 4. With 120 examples and 2,400 free weights, full fine-tuning fits part of the noise: its training error is 0.0048, below the noise floor of 0.0100, which is only possible by memorising. The low-rank restriction acts as a regulariser. This will not always happen (with enough data, full fine-tuning can win), but when data is scarce it is common.

The rank is a hyperparameter with a sweet spot, and like every hyperparameter it is chosen on held-out data.

## Why a small rank is enough

Why should a bottleneck of four numbers do the work of 2,400 weights? The example looks at what full fine-tuning actually changed. Any matrix can be split into independent directions, each with a strength (its singular values), and the update `W_full - W_pretrained` looks like this:

```text
Strength of each independent direction in the full fine-tuning update (largest first):
   3.00 1.82 1.09 0.66 0.41 0.27 0.23 0.20 0.19 0.17 ...
```

A few directions carry most of the change, and the rest is small. A rank-4 update can represent the four strongest directions exactly and ignores the tail, much of which is noise.

Be clear about what is shown here and what is assumed. In the example the shift between the tasks was *built* to have this shape, with strengths falling off quickly. The claim behind LoRA is empirical: when large pretrained models are adapted to new tasks, the useful change often turns out to be approximately low-rank. It is an observation about real models that has held up well in practice, not a law. A task far from anything the model has seen may need a higher rank, or full fine-tuning.

## Using LoRA in practice

**Merging.** After training, `W + B @ A` can be computed once and stored as an ordinary matrix. The example checks that the merged matrix gives the same predictions as the base plus the adapter (largest difference 4.4e-15, which is rounding). A merged model is exactly as fast as the original.

**Swapping.** Alternatively, keep the base model as it is and store only `B` and `A` for each task, as a small **adapter** file. One base model can serve many tasks by loading different adapters. An adapter only works with the exact base model it was trained on.

**What LoRA does not save.** Each training step still runs the whole model forward and backward, so training is not as cheap as the parameter count suggests. The savings are in the gradients and optimiser state that must be kept, in storage, and in the risk of forgetting. And LoRA does not make the model faster to run.

With real models you rarely write this by hand. The `peft` library wraps a pretrained model, freezes it and inserts the thin matrices. From the Colab file:

```python
lora_config = LoraConfig(
    r=8,                          # the rank of the update B @ A
    lora_alpha=16,                # the update is scaled by lora_alpha / r (here 2)
    lora_dropout=0.05,            # dropout on the adapter's input, a little regularisation
    target_modules=["c_attn"],    # GPT-2's name for the layer that makes queries, keys and values
    fan_in_fan_out=True,          # GPT-2 stores this layer's weights transposed; peft needs to know
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)      # freezes every original weight, adds A and B
```

`target_modules` says which matrices get an adapter; the attention projections are the usual choice. `lora_alpha` sets a fixed multiplier on the update. The first thing to do after this call is print the number of trainable parameters: it should be a small fraction of the total.

## Quantisation: fewer bits per weight

LoRA reduces how many numbers you train. **Quantisation** reduces how much space each number takes.

Weights are normally stored as 32-bit floating-point numbers. But a weight of 0.3141592 does nothing that 0.314 would not. The simplest scheme, **affine quantisation**, stores each weight as an integer from 0 to 255 (8 bits) and keeps two extra numbers per matrix to translate back:

*   the **scale**: how much weight one integer step is worth, `(max - min) / 255`;
*   the **zero-point**: the integer that stands for the weight 0.0.

```python
def quantise(weights, bits=8):
    """Affine quantisation: map the range [min, max] onto the integers 0 .. 2**bits - 1."""
    levels = 2 ** bits - 1                                   # 255 for 8 bits
    scale = (weights.max() - weights.min()) / levels         # width of one integer step
    zero_point = np.round(-weights.min() / scale)            # the integer that stands for 0.0
    codes = np.clip(np.round(weights / scale) + zero_point, 0, levels).astype(np.uint8)
    return codes, scale, zero_point
```

To get a weight back: `(code - zero_point) * scale`. On six numbers:

```text
1. Six weights, quantised to 8 bits
   original weights : [-0.62 -0.2   0.    0.05  0.31  0.9 ]
   scale = (max - min) / 255 = 0.00596    zero-point = 104
   stored integers  : [  0  70 104 112 156 255]
   restored weights : [-0.62  -0.203  0.     0.048  0.31   0.9  ]
```

The smallest weight becomes 0, the largest 255, and everything else lands on the nearest of 256 evenly spaced values. Each weight moves by about half a step at most.

## Quantising a real network

Does a network survive this? The example trains a small digit classifier with scikit-learn (64 pixels, 32 hidden units, 10 digits), quantises its two weight matrices, and runs the test set through the restored weights.

```text
   accuracy with the original 32-bit weights: 0.9741 (scikit-learn itself reports 0.9741)
   memory, 32-bit floats : 9472 bytes
   memory, 8-bit integers: 2384 bytes  (4.0 times smaller)
   largest change to any weight: 0.0042 (the weights range from -1.14 to 1.04)
   accuracy with 8-bit weights: 0.9759
   test images whose predicted digit changed: 1 of 540
```

Four times smaller, and the accuracy is unchanged for practical purposes. It went *up* by one image, which is chance, not improvement: one prediction flipped, and it happened to flip the right way. A network's output is a sum over many weights, and small rounding errors in different directions largely cancel.

How far can it go?

```text
   bits   levels   size if packed   accuracy
      8      256       2368 bytes   0.9759
      6       64       1776 bytes   0.9759
      4       16       1184 bytes   0.9685
      3        8        888 bytes   0.9444
      2        4        592 bytes   0.8389
```

Down to 6 bits nothing happens. At 4 bits a little accuracy is lost, at 3 bits more, and at 2 bits, with only four possible values per weight, this simple method breaks down.

Two honest notes about the example. It restores the weights to floating point before using them, so it measures the accuracy effect and the storage saving but not speed; real systems that compute directly on the integers can also run faster on suitable hardware. And it leaves the few bias values alone.

## Four bits and smarter methods

Large language models are often run at 8 bits or 4 bits per weight, which is what lets a model that needs a data-centre GPU at full precision fit on a single consumer GPU or a laptop. Four bits works there although it started to hurt our small classifier, for two reasons: the methods are smarter than plain rounding, and large models tend to have more redundancy to absorb the errors.

The smarter methods share a few ideas, described here only in general terms. Use a separate scale for each row or small block of a matrix instead of one for the whole matrix (exercise 4). Place the available values where the weights actually are, rather than evenly. Use a small sample of real inputs to see which rounding errors change the model's outputs most, and spend the precision there. All of these are **post-training quantisation**: the model is trained normally and compressed afterwards.

**Quantisation-aware training** goes one step further: rounding is simulated during training, so the model learns weights that still work after being rounded. It costs a training run and gives the best results at very low bit widths.

The two halves of this lesson combine. A common recipe loads the frozen base model in 4-bit form, so it fits in memory, and trains LoRA adapters at normal precision on top of it.

## Fine-tune, prompt, or retrieve?

Day 18 gave the rule of thumb. Here it is as a sequence of questions, in the order to ask them.

1.  **Can a better prompt do it?** Clear instructions and a few examples in the prompt cost minutes and can be changed tomorrow. Try this first, always, and measure it.
2.  **Is the model missing knowledge?** If the answers depend on facts that are private, recent or changing, give the model the relevant text at question time (retrieval, Day 18). Fine-tuning is a poor way to store facts: they go in unreliably and cannot be updated without training again.
3.  **Is the model missing a behaviour?** A fixed output format, a house style, a narrow classification that examples describe better than any instruction: this is what fine-tuning is for, and LoRA is the default way to do it. It is also the way to get a small, cheap model to do a job that otherwise needs a large model and a long prompt.
4.  **Do you have the data to do it properly?** You need at least a few hundred good examples and a separate evaluation set that the fine-tuning never sees. Without the evaluation set you cannot tell whether the adapter helped.

The Colab file is an example of point 3: it teaches a small model to write log entries in one fixed format.

## Common mistakes, and how to know it worked

1.  **A wrong start.** If `A` and `B` are both zero, nothing trains. If both are random, the model is damaged before training begins.
2.  **Not checking what is trainable.** After adding adapters, print the trainable count. If it equals the full model, nothing was frozen.
3.  **Choosing the rank on training error.** A higher rank always fits the training data better. In our table rank 16 was worse than rank 8 where it counts.
4.  **Quantising without measuring again.** The same accuracy on average can hide changed individual predictions, and a method that is harmless on one model can hurt another. Measure on your own evaluation set after every compression step.
5.  **Expecting LoRA to cut inference cost,** or expecting an adapter to work on a different base model.

You know LoRA worked when the held-out error after adaptation is far better than the frozen model's and close to (or better than) full fine-tuning's, with a small fraction of the weights trained. You know quantisation worked when the size dropped by the factor you expected and your evaluation numbers did not move by more than you can accept.

## Where this leads

Our explorer can now do what most practitioners do: take a giant that someone else forged, teach it a new habit by training a sliver of new weights, and pack it into a quarter of the space.

That closes this stage of the expedition. From counting letter pairs to attention, to a trained GPT, to adapting and compressing one, every step has been the same loop of predicting, measuring on held-out data and adjusting.

---

*"To teach a giant a new habit, you need not rebuild the giant; a few well-placed numbers will do."*

**End of Lesson 42**

---
