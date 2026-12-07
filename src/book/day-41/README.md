
# Lesson 41: Training a small GPT: the full recipe

## From parts to a working model

Our explorer has the parts on the table. Lesson 39 gave the frame of every language model: tokens in, logits out, cross-entropy, a training loop, a sampling loop. Lesson 40 gave the engine: masked attention, wrapped in blocks. What is still missing is the craft of putting them together so that training goes well.

This lesson is that craft: the recipe followed, with small variations, by nearly everyone who trains a GPT-style model. Day 26 described it from a distance. Here we walk through it with code, in eight steps:

1. data and tokenisation
2. batches of context windows
3. the model
4. the loss
5. the optimiser
6. the learning-rate schedule and gradient clipping
7. evaluation and checkpoints
8. sampling

There are two example files. `train_small_gpt_pytorch.py` is the complete recipe in about 260 lines of PyTorch. It cannot run in the browser, so copy it into Colab or run it on your own computer; with its built-in text it trains in a few minutes on an ordinary CPU. `decoding_strategies_and_lr_schedule.py` runs here in the browser and covers the two steps that need no GPU to understand: the schedule and sampling.

## Steps 1 and 2: tokens and batches

**Tokenisation.** The text must become a sequence of integer ids. Our small GPT uses characters, as in lesson 39: the vocabulary is tiny and nothing needs to be learned beforehand. Real models use **subword** tokens (Day 10): a vocabulary of tens of thousands of word pieces, built from data before training starts. The trade is simple. Characters give a small vocabulary and long sequences, so the model spends its capacity learning to spell. Subwords give a large vocabulary and sequences several times shorter, so the same context length covers far more text. Either way, the model only ever sees ids.

Hold out the last part of the text for validation *before* doing anything else, so that no validation text can reach the training batches.

**Batches of context windows.** The training text is one long stream of ids. Each training step takes a random **batch** of windows from it:

```python
def get_batch(split):
    """Pick random windows. x is block_size tokens; y is the same window shifted one step left."""
    source = train_data if split == "train" else val_data
    starts = torch.randint(len(source) - block_size, (batch_size,))   # latest start leaves room for y
    x = torch.stack([source[s:s + block_size] for s in starts])
    y = torch.stack([source[s + 1:s + block_size + 1] for s in starts])
    return x.to(device), y.to(device)
```

`block_size` is the context length. `y` is `x` moved one token along, so `y[t]` is the token that follows `x[t]`. Thanks to the causal mask, one window of 32 tokens is 32 training examples: predict token 2 from token 1, token 3 from tokens 1 and 2, and so on. A batch of 32 windows gives 1,024 predictions per step. Exercise 3 has you write this function.

## Steps 3 and 4: the model and the loss

The model is lesson 40's decoder-only transformer, written with PyTorch layers: token and position embeddings, a stack of blocks (layer norm, masked multi-head attention, residual; layer norm, feed-forward, residual), a final layer norm and a projection to logits. PyTorch computes the gradients automatically, so the hand-written backward pass of the last two lessons is replaced by one call, `loss.backward()`.

Two additions are worth knowing. **Dropout** randomly sets a fraction of the activations to zero during training, which makes it harder for the model to memorise; it must be switched off when evaluating or generating (`model.eval()`). And the weights start as small random numbers, so that the first logits are close to zero.

The loss is the one from lesson 39, cross-entropy on the next token, averaged over every position of every window in the batch:

```python
            loss = F.cross_entropy(logits.view(B * T, vocab_size), targets.view(B * T))
```

The first number to look at is the loss before any training. Our vocabulary has 26 characters, so it should be near `log(26) = 3.26`. The run below starts at 3.29.

## Step 5: the optimiser, AdamW

Lessons 39 and 40 used plain gradient descent: `w = w - learning_rate * gradient`, with one learning rate for every weight. That is too blunt for a transformer, whose parameters see gradients of very different sizes: an embedding of a rare character is updated seldom and gently, a layer-norm gain constantly.

**Adam** keeps two running averages for every single weight: the average of its recent gradients (which direction it has been pushed lately) and the average of their squares (how big those pushes have been). The step is the first divided by the square root of the second. A weight with consistently large gradients takes measured steps; a weight with small ones is not left behind. Each weight in effect gets its own learning rate.

**AdamW** adds **weight decay**: at every step each weight is also shrunk slightly towards zero, which discourages the model from relying on a few very large weights. The "W" marks the detail that the shrinking is applied directly to the weights, separately from the gradient step.

```python
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
optimizer = torch.optim.AdamW(
    [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
    lr=max_lr, betas=(0.9, 0.99),
)
```

By convention the decay is applied to the weight matrices and not to biases or layer-norm parameters; the two groups above do that. Exercise 4 has you write the AdamW update by hand, in five lines of numpy.

## Step 6: warmup, decay and clipping

The learning rate is not held constant. It follows a **schedule**:

```python
def learning_rate_at(step):
    if step < warmup_steps:                              # linear warmup from almost 0 to max_lr
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)   # 0 at the peak, 1 at the end
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + np.cos(np.pi * progress))
```

```text
3. Learning rate during a 1500-step training run
   step    0: 0.00003
   step   50: 0.00153
   step   99: 0.00300
   step  100: 0.00300
   step  450: 0.00260
   step  800: 0.00165
   step 1150: 0.00070
   step 1500: 0.00030
```

**Warmup**: for the first steps the learning rate climbs from almost nothing to its peak. At the start the weights are random and Adam's running averages are based on a handful of gradients, so a full-sized step can throw the model somewhere it struggles to recover from. **Decay**: after the peak the learning rate glides down along half a cosine wave. Large steps make fast progress early; small steps let the model settle at the end.

**Gradient clipping** is a safety belt. Now and then a batch produces an enormous gradient. Clipping measures the overall size (the norm) of the gradient and, if it is above a limit, scales the whole gradient down to that limit. The direction is kept; only the length is capped.

One training step, complete:

```python
    x, y = get_batch("train")
    _, loss = model(x, y)                          # forward pass
    optimizer.zero_grad(set_to_none=True)          # clear old gradients
    loss.backward()                                # backward pass
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)   # gradient clipping
    optimizer.step()                               # update the weights
```

## Step 7: evaluate on held-out text, and keep the best

Every 150 steps the script pauses, measures the loss on training windows and on validation windows, and saves a **checkpoint** (a file with the model's weights) whenever the validation loss is the best so far. This is what one CPU run of the file on the built-in text printed (your numbers will differ slightly):

| Step | Training loss | Validation loss | Learning rate | Checkpoint |
| :--- | :--- | :--- | :--- | :--- |
| 0 | 3.288 | 3.290 | 0.00003 | saved |
| 300 | 0.517 | 0.691 | 0.00287 | saved |
| 600 | 0.357 | 0.553 | 0.00224 | saved |
| 750 | 0.302 | 0.539 | 0.00180 | saved |
| 900 | 0.268 | 0.578 | 0.00135 |  |
| 1,200 | 0.229 | 0.643 | 0.00059 |  |
| 1,500 | 0.219 | 0.655 | 0.00030 |  |

Read it the way lesson 39 taught. Up to step 750 both losses fall. After that the training loss keeps falling, to 0.22, while the validation loss turns and climbs to 0.66: with a hundred thousand parameters and 2,500 characters of training text, the model starts to memorise. Without the checkpoint we would be left with the last and worst of these models. With it, we reload step 750.

The honest comparison is with lesson 39 on the same text: bigram 1.63, three-character MLP 0.59, small GPT 0.54. The GPT wins, but narrowly. A transformer's advantage is its appetite for data, and this text is far too small to feed it. Its samples do show what the longer context buys, though: "the path to the mountain was near and quiet and the forest. in the morning the explorer loked at the path and the mountain was long.". Whole sentences now have the shape of the training text, which a three-character window could never produce.

## Step 8: sampling

The model outputs logits; turning them into one chosen token is called **decoding**, and the choice of method changes the text more than beginners expect. The browser example compares the methods on a small hand-built table of logits over twelve words, in which sensible continuations have high scores and all other pairs share a low score: a "tail" of nonsense, as every real model has.

```python
def next_token_probs(logits, temperature=1.0, top_k=None, top_p=None):
    """The usual order: temperature first, then top-k, then top-p, then softmax."""
    logits = logits / temperature
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    if top_p is not None:
        logits = top_p_filter(logits, top_p)
    return softmax(logits)
```

*   **Greedy:** always take the most likely token. Repeatable, and prone to loops.
*   **Temperature:** divide the logits by `T` before the softmax. Below 1, the distribution sharpens toward the favourite; above 1, it flattens and unlikely tokens gain. As `T` approaches 0, sampling becomes greedy.
*   **Top-k:** keep only the `k` most likely tokens and sample among them.
*   **Top-p (nucleus sampling):** keep the smallest set of most likely tokens whose probabilities add up to `p`, and sample among them.

```text
   greedy                the explorer crossed the explorer crossed the explorer crossed the explorer crossed the explorer crossed the explorer
                         nonsense pairs in a long run: 0.0%
   temperature 1.0       the old bridge . the river and followed the old bridge . the apprentice found and the
                         nonsense pairs in a long run: 7.9%
   temperature 0.5       the old bridge . the river . the explorer found the map . the bridge . the
                         nonsense pairs in a long run: 0.1%
   temperature 2.0       the found explorer . the bridge followed crossed the old bridge . explorer crossed crossed . the
                         nonsense pairs in a long run: 35.6%
   top-k 3               the river . the explorer followed the river and followed the river . the river . the
                         nonsense pairs in a long run: 0.9%
   top-p 0.9             the old bridge . the river . the explorer found the old bridge . the old bridge
                         nonsense pairs in a long run: 0.5%
   temp 0.8 + top-p 0.9  the old bridge . the river . the explorer found the old bridge . the old bridge
                         nonsense pairs in a long run: 0.0%
```

Greedy decoding is stuck in a loop after three words. Plain sampling at temperature 1 picks a nonsense pair about one time in thirteen: each tail token is unlikely, but there are many of them. Temperature 2 makes it one in three. Top-k and top-p cut the tail off instead of merely shrinking it.

The difference between the last two is worth understanding. Top-k keeps a fixed number of tokens. After "crossed", only "the" makes sense, yet `k = 3` still keeps three candidates, two of them nonsense. Top-p adapts: where the model is sure it keeps one or two tokens, where many continuations are reasonable it keeps many. A moderate temperature with top-p is a common default for that reason. For tasks with one right answer, use greedy decoding or a temperature near zero.

Decoding cannot repair a model. It only chooses among what the model already believes.

## What changes when you scale up

The recipe stays the same from this toy to the largest models. What changes is everything around it.

*   **Data.** More text, by many orders of magnitude, and most of the engineering effort: collecting, cleaning, removing duplicates, tokenising once and storing the ids. Our run shows why data comes first: a model with more capacity than data memorises.
*   **Parameters.** More blocks, wider vectors, more heads, longer context. The loss keeps improving with size only if the data grows as well.
*   **Compute.** Training moves to GPUs, where the matrix multiplications of thousands of windows run in parallel.
*   **Mixed precision.** Most of the arithmetic is done in 16-bit numbers instead of 32-bit, which saves memory and speeds up training, with a few sensitive steps kept at higher precision.
*   **Many GPUs.** A batch is split across devices, each computes gradients for its share, and the gradients are combined before one shared update. Very large models are themselves spread over several devices.
*   **Operations.** Runs last days or weeks, so checkpoints are also there for restarting after a failure; the loss curves are watched continuously; and evaluation goes beyond validation loss to tasks people care about (Day 26).

## Common mistakes, and how to know it is working

1.  **Targets not shifted.** If `y` equals `x`, the model learns to copy its input and the loss races to zero. A loss far below what the text allows always deserves suspicion (lesson 40, exercise 4).
2.  **Validation text that overlaps training text.** Splitting windows at random, instead of splitting the text first, puts near-copies of training windows into validation, and the validation loss stops warning you.
3.  **Evaluating with dropout on.** Forgetting `model.eval()` makes validation losses noisy and too high; forgetting to switch back with `model.train()` silently removes the regularisation.
4.  **A learning rate that is too high.** The loss jumps around, sticks near `log(vocab_size)`, or becomes `nan`. Lower the peak or lengthen the warmup before changing anything else.
5.  **Keeping the last checkpoint instead of the best.**

Healthy training looks like this: the first loss is near `log(vocab_size)`; both losses fall quickly at first, then slowly; the validation loss stays close to the training loss; and samples go from random characters to letter patterns to words to phrases. Before a long run, check that the model can drive the training loss to almost zero on one single batch. If it cannot memorise 32 windows, there is a bug.

## When not to train your own

Training a small GPT from scratch is the best way to understand one, and occasionally the right tool: an unusual kind of sequence (music notation, a private log format), or a tiny model for a constrained device. For almost every language task it is the wrong starting point. A pretrained model has already paid for the expensive part, and prompting it, giving it documents to read, or fine-tuning it will beat anything you can train yourself on a modest budget.

## Where this leads

Our explorer has now trained a GPT from an empty file: the same recipe, at a scale of minutes and kilobytes, that produces the giants of Day 15.

Since training from scratch is rarely the practical choice, the next lesson turns to what practitioners do instead: take a pretrained model and adapt it cheaply. We will freeze a model's weights and learn a small low-rank correction (LoRA), and shrink the weights themselves from 32 bits to 8 (quantisation).

---

*"The recipe is short; the patience to follow it, step by step and loss by loss, is the craft."*

**End of Lesson 41**

---
