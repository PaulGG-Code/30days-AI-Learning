
# Lesson 40: Attention from scratch: a tiny transformer in numpy

## The wall at three characters

In the last lesson our explorer built a language model that looked at the previous three characters, and watched it write "explorest was was liver". It could spell, but it could not hold a thought, because anything further back than three characters did not exist for it.

The obvious fix is a wider window, and it fails for two reasons. The first layer of that network has a separate set of weights for each position in the window, so what it learns about a word in one position does not carry over to the same word two places later. And the window is still a wall: the sentence "the explorer, who had carried the lantern all the way from the river, put it down" needs a link between "it" and a word many tokens earlier, at a distance nobody can fix in advance.

The older answer was **recurrence** (Days 9 and 12): read one token at a time and keep a running summary, the hidden state. In principle the summary can remember anything. In practice, information from far back has to survive every step in between, and it fades. Recurrence is also slow to train, because step 50 cannot be computed before step 49.

Day 13 introduced the idea that replaced both: **self-attention**. Every position looks directly at every earlier position, in one step, and decides for itself which ones matter. Day 13 showed the idea with one attention calculation on random numbers. This lesson builds everything around it, a complete small GPT-style model in numpy, and then trains an attention layer so that we can watch it learn where to look.

There are two example files: `tiny_transformer_forward_pass.py` (the whole model, untrained, every shape printed) and `train_attention_reverse.py` (one attention head, trained with hand-written gradients).

## Attention: one question, many keys and values

Think of each position as holding a vector, a list of numbers describing the token there and what is known about it so far. Attention updates each vector with information from the others, in three moves.

1.  Each position asks a question. Its vector is multiplied by a learned matrix to give a **query**: "what am I looking for?"
2.  Each position offers a **key**, "this is what I can be matched on", and a **value**, "this is what I hand over if you pick me". Two more learned matrices produce them.
3.  The match between a query and a key is their dot product: large when the two vectors point the same way. A softmax over one position's scores turns them into **attention weights** that sum to 1. The position's new information is the weighted average of the values.

In the code, `x` holds one row per position, and all positions are handled at once by matrix multiplication:

```python
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(head_size)       # (n_heads, T, T)
    if causal:
        # The causal mask: position i may only look at positions 0..i.
        # Adding a huge negative number to "future" scores makes their softmax weight 0.
        future = np.triu(np.ones((n, n)), k=1).astype(bool)
        scores = np.where(future, -1e9, scores)
    attn = softmax(scores)                                       # each row sums to 1
    mixed = attn @ V                                             # (n_heads, T, head_size)
```

`scores` is a table with one row per position doing the looking and one column per position looked at. The division by `np.sqrt(head_size)` is the "scaled" in **scaled dot-product attention**: dot products of longer vectors tend to be larger, and very large scores push the softmax to put all its weight on one position, which leaves almost no gradient to learn from. Dividing keeps the scores in a workable range.

Notice what is *not* in this calculation: any notion of distance. Position 40 can attend to position 2 as easily as to position 39. That is the property the fixed window and the recurrent network lacked.

## The causal mask

A language model is trained to predict the next token. If position 3 could look at position 4 while predicting token 4, it would simply copy the answer. The **causal mask** forbids this: before the softmax, every score for a later position is replaced by a huge negative number, so its weight becomes zero. Here are the weights of one head for the sentence "the explorer crossed the old stone bridge":

```text
                the explore crossed     the     old   stone  bridge
       the     1.00    0.00    0.00    0.00    0.00    0.00    0.00
  explorer     0.51    0.49    0.00    0.00    0.00    0.00    0.00
   crossed     0.33    0.24    0.43    0.00    0.00    0.00    0.00
       the     0.06    0.01    0.00    0.94    0.00    0.00    0.00
       old     0.02    0.02    0.77    0.01    0.18    0.00    0.00
     stone     0.00    0.00    0.00    0.99    0.00    0.01    0.00
    bridge     0.09    0.47    0.01    0.02    0.01    0.00    0.40
```

The upper-right triangle is all zeros. The first word can only look at itself. (The model is untrained, so the pattern below the diagonal means nothing yet.)

The mask also explains why transformers train efficiently. With it, the output at position `t` depends only on tokens `0..t`, so one pass over a sequence of `T` tokens gives `T` honest predictions at once, one per position, each a separate training example.

What goes wrong without it? The example runs a leak test: change only the last word of the sentence and measure how much the output moves at each position.

```text
4. Leak test: replace the last word 'bridge' by 'river'. How much do the logits move?
  with causal mask   :  0.00  0.00  0.00  0.00  0.00  0.00  1.87
  without causal mask:  0.69  2.56  1.75  1.21  1.81  3.22  2.89
```

With the mask, the first six positions do not move at all. Without it, every position has seen the future. A model trained that way reaches a wonderful training loss by copying, and then fails when it has to generate, because at generation time the future has not been written yet. Exercise 4 lets you catch a model doing exactly this.

## Positional information

Attention compares vectors. Nothing in the calculation knows where a token sits: a position gets the same weighted average whatever order the tokens it can see are in (Day 13's example demonstrated this by shuffling a sentence). Order has to be put in by hand.

Our model does it the simplest way that works: a second embedding table with one learned vector per *position*, added to the token's vector before the first block.

```python
    x = token_embedding[ids] + position_embedding[:len(ids)]
```

After this line, the vector for "the" at position 0 and the vector for "the" at position 3 are different, so queries and keys can be about position ("I want the token just before me") as well as content. The original transformer used fixed sine and cosine patterns instead of a learned table, and many newer models build relative position into the attention calculation itself. All are answers to the same need.

A learned position table has one practical consequence: the model has no vector for positions beyond the table's length. That length is the model's maximum context length.

## Several heads

One softmax produces one pattern of weights per position. But a token may need several things at once: the subject of the sentence, the previous word, the matching bracket. **Multi-head attention** runs several attention calculations side by side, each with its own slice of the query, key and value vectors, and joins the results.

```python
def split_heads(x):
    """(T, d_model) -> (n_heads, T, head_size): each head gets its own slice of the vector."""
    return x.reshape(len(x), n_heads, head_size).transpose(1, 0, 2)
```

With `d_model = 16` and 2 heads, each head works with 8 numbers per position. The total amount of computation is about the same as for one big head; the model simply gets two independent patterns instead of one. After the heads are joined, one more matrix (`W_out`) mixes their results.

## The rest of the block

Attention moves information between positions. Three more parts make it trainable and useful, and together they form one **transformer block**.

```python
        attn_out, attn = self_attention(layer_norm(x, block["ln1_gain"], block["ln1_bias"]),
                                        block, causal)
        x = x + attn_out                     # residual connection: ADD to x, do not replace it
        ff_out = feed_forward(layer_norm(x, block["ln2_gain"], block["ln2_bias"]), block)
        x = x + ff_out                       # second residual connection
```

**The residual connection.** The block does not replace `x`; it adds to it. Think of `x` as a shared notebook that runs through the whole model: each sub-layer reads it and writes a small note into it. This has a large effect on training. During backpropagation the gradient passes through an addition unchanged, so even the first block receives a clear learning signal however many blocks are stacked on top.

**Layer normalisation.** Before each sub-layer, each position's vector is rescaled to have mean 0 and spread 1 (then multiplied by a learned gain and shifted by a learned bias). This keeps the numbers in a steady range from block to block, which is what lets deep stacks train without the values exploding or dying out. Applying it *before* each sub-layer, as here, is the arrangement used by GPT-style models; the original transformer applied it after the addition.

**The feed-forward network.** After attention has gathered information from other positions, a small two-layer network processes each position on its own: widen the vector to four times its size, apply a non-linearity, and narrow it back. Attention decides what to collect; the feed-forward network works on what was collected. In a standard block, roughly two thirds of the parameters sit in these layers.

## Stacking blocks, and the final projection

A block takes in `(T, d_model)` numbers and gives back `(T, d_model)` numbers, so blocks can be stacked. In the second block, the vectors being compared already contain information gathered by the first, so attention can act on relations between relations. Depth is where a transformer's power comes from.

After the last block comes one more layer norm, and then a single matrix that turns each position's vector into one score per vocabulary token: the logits. From there on everything is as in the last lesson: softmax, cross-entropy, sample.

```text
1. Forward pass
  token ids                                    shape (7,)
  token embeddings + position embeddings       shape (7, 16)
  block 1: attention weights                   shape (2, 7, 7)
  block 1: output                              shape (7, 16)
  block 2: attention weights                   shape (2, 7, 7)
  block 2: output                              shape (7, 16)
  final layer norm                             shape (7, 16)
  logits (one score per vocabulary token)      shape (7, 12)
  parameters in this model: 6976
```

Seven tokens go in; seven rows of twelve logits come out. Row `t` is the model's prediction for the token after position `t`. This is a **decoder-only** transformer, the shape of the GPT family: there is no separate encoder, only masked self-attention blocks.

## Training one attention head

A forward pass with random weights proves the plumbing, not the idea. So the second example trains a model, on a task chosen so that attention is the only way to solve it: read six random letters and a separator, then write the letters backwards.

The model is cut down to the essentials: token and position embeddings, one attention head with a causal mask and a residual connection, and the projection to logits. The gradients are written by hand. Hand-written gradients are easy to get subtly wrong, so the file checks them first, by comparing each one with a direct measurement: nudge one weight up and down by a tiny amount and see how the loss changes.

```python
            numeric = (up - down) / (2 * eps)
            worst = max(worst, abs(numeric - g[name][i]) / (abs(numeric) + abs(g[name][i]) + 1e-12))
```

```text
1. Gradient check: largest relative error = 1.3e-08  (below 1e-6 means the hand-written backward pass is right)

2. Training with plain gradient descent on fresh random batches of 32 sequences
  step   0: loss 2.3865
  step  25: loss 1.9032
  step  50: loss 0.1195
  step 100: loss 0.0034
  step 300: loss 0.0006
  step 600: loss 0.0002
```

The loss moves slowly for the first 25 steps, then falls off a cliff. That shape is typical when a model has to discover a mechanism rather than tune one. Then comes the real test, generation: give the model six letters and the separator, and let it write six tokens, each time feeding its own output back in.

```text
3. Generation: 500 fresh random sequences, written one token at a time
  sequences reversed perfectly: 100.0%
   a b h d a f | f a d h b a
   g d c f b b | b b f c d g
   e e b b g b | b g b b e e

4. Where does each answer position look? (sequence: c a f b e d | d e b f a c)
  to write answer letter 1, position  6 puts 0.99 of its attention on position 5 ('d')
  to write answer letter 2, position  7 puts 0.97 of its attention on position 4 ('e')
  to write answer letter 3, position  8 puts 0.99 of its attention on position 3 ('b')
  to write answer letter 4, position  9 puts 1.00 of its attention on position 2 ('f')
  to write answer letter 5, position 10 puts 0.87 of its attention on position 1 ('a')
  to write answer letter 6, position 11 puts 0.96 of its attention on position 0 ('c')
```

Nobody told the model to look at the mirror-image position. It found that rule because it lowers the loss. The heatmap in the example shows it as a bright diagonal running the "wrong" way across the lower-left of the picture, where before training there was only a blur.

## Common mistakes, and how to know it works

1.  **Masking after the softmax instead of before.** Setting unwanted weights to zero afterwards leaves rows that no longer sum to 1, and the surviving weights were still computed with the future in the denominator. Mask the scores, then take the softmax. (Exercise 3.)
2.  **Getting the mask the wrong way round or off by one.** Position `i` may look at `0..i`, itself included. Check with a leak test like the one above: it takes five lines and catches both errors.
3.  **Forgetting positions.** A model without positional information still trains, and quietly treats the tokens each position can see as an unordered bag.
4.  **Trusting hand-written gradients.** If you write a backward pass yourself, run a numerical gradient check before you train. A wrong gradient often still lowers the loss a little, which makes the bug hard to see.
5.  **Reading too much into attention pictures.** In our one-head toy model the weights are the whole explanation. In a deep model with many heads, a single heatmap is one small part of the computation and can mislead.

Signs that an implementation is right: shapes match at every step, each row of attention weights sums to 1, the leak test shows zeros before the changed position, and the loss before training is close to `log(vocab_size)`.

## When attention is the wrong tool

Attention compares every position with every other, so its cost grows with the *square* of the sequence length: twice the context means four times the scores. That is the main reason context lengths are limited. Transformers also assume very little about the data, which is a strength when data is plentiful and a weakness when it is not: on a small table of numbers or a few hundred examples, the models from the first weeks of the course usually do better and train in seconds. And for fixed, short-range patterns, a small convolutional or even a counted model can be enough.

## Where this leads

Our explorer now has every part of a GPT on the table: embeddings, positions, masked multi-head attention, residual connections, layer normalisation, feed-forward layers, and the projection to logits. One head has even been trained.

What is missing is the recipe that turns the full model into something that writes: batches of text, a proper optimiser, a learning-rate schedule, checkpoints, and choices about how to sample. That is the next lesson, where we train a small GPT end to end.

---

*"A window shows what is near; attention lets every word choose what to look at."*

**End of Lesson 40**

---
