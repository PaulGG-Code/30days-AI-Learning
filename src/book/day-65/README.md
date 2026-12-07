
# Lesson 65: Making attention affordable: caching, memory and long contexts

## The bill for looking everywhere

Our explorer's model now has no table of positions to run out of, and in principle it can read a sequence of any length. So the explorer tries a long one, and the lantern dims: the machine slows down and the memory fills up. Attention's great strength, that every token can look directly at every earlier token, is also its cost. Every one of those looks has to be computed.

This lesson measures that cost and then works through the ideas that make it bearable. The most important is the **key-value cache**, without which no language model could generate text at a usable speed. After it come the memory the cache itself needs, a published way to shrink it, attention that looks at less, and what all of this means for the "context window" you see quoted for a model.

There are two example files. `kv_cache_generation.py` carries the model of lessons 63 and 64 (pre-norm, RMS norm, gated feed-forward, tied embeddings, rotary positions) and generates text with and without a cache. `cheaper_attention_variants.py` shows three ways of making attention itself cheaper. All costs are reported as counts, such as the size of an array or the number of scores computed. Counts are the same on every machine; seconds measured in a browser are not worth quoting.

## The table of scores grows with the square

For a sequence of `T` tokens, each attention head fills a table with one row per position doing the looking and one column per position looked at: `T * T` scores. Double the length and the table has four times as many entries. The rest of the block, the matrix multiplications that produce queries, keys and values and the feed-forward layer, handles each position on its own, so it merely doubles.

```text
1. One attention layer on sequences of growing length (d_model 48, 4 heads)
                                                               multiply-adds needed for
        T  score table shape   scores held  bytes (64-bit)   rest of the block  attention table
       32  (4, 32, 32)              4,096          32,768             884,736           98,304
       64  (4, 64, 64)             16,384         131,072           1,769,472          393,216
      128  (4, 128, 128)           65,536         524,288           3,538,944        1,572,864
      256  (4, 256, 256)          262,144       2,097,152           7,077,888        6,291,456
      512  (4, 512, 512)        1,048,576       8,388,608          14,155,776       25,165,824
     1024  (4, 1024, 1024)      4,194,304      33,554,432          28,311,552      100,663,296
   Doubling T doubles the 'rest of the block' column and multiplies the attention columns by 4.
   The attention table overtakes the rest of the block near T = 6 * d_model = 288.
```

The shapes and sizes in the first columns are read from real arrays. The last two columns count multiplications from the shapes. The rest of the block costs about `12 * d * d` per token (lesson 63's parameter count: each parameter is used once per token). The table costs about `2 * d * T * T`: a dot product of `d` numbers in total for every pair of positions, and as much again to mix the values.

Two things follow. For short sequences the quadratic part is the small one: at 32 tokens the table is a ninth of the block's work. And there is a crossover, at roughly `T = 6 * d`, beyond which attention dominates and every further doubling of the length costs four times as much. The crossover is later for wider models, but it always comes.

## Generation repeats itself

Training pays this cost once per sequence and gets a prediction at every position in return (lesson 40). Generation is different. To write one token, the model needs only the output at the last position. The obvious loop (lesson 41) runs the whole model on the whole sequence, takes the last row, appends the new token and starts again:

```python
def generate_without_cache(prompt, n_new):
    ids, all_logits, sampler = list(prompt), [], np.random.default_rng(1)
    for _ in range(n_new):
        logits, _ = transformer(np.array(ids))        # the WHOLE sequence, every time
        all_logits.append(logits[-1])
        ids.append(pick(logits[-1], sampler))
    return ids, np.array(all_logits)
```

Almost all of that work is repeated. The causal mask guarantees that what the model computes at position 3 depends only on tokens 0 to 3. That was lesson 40's leak test: change a later token, and earlier positions do not move. So when token 21 is appended, everything computed at positions 0 to 20, in every block, comes out exactly as it did last time. The naive loop computes it again anyway.

## The key-value cache

What does the new position need from the old ones? Look at the attention calculation. The new token's query is compared with every position's key, and the result is a weighted average of every position's value. Keys and values of old positions are the only things the new token reads, and they do not change. So keep them. That store, one pair of arrays per block, is the **key-value cache** (KV cache).

With a cache, a generation step pushes only the new token through the model. In each block it computes that one token's query, key and value, appends the key and value to the cache, and compares the one query against all cached keys:

```python
    if cache is not None:                                         # put the old keys/values in front
        K = np.concatenate([cache["K"], K], axis=1)
        V = np.concatenate([cache["V"], V], axis=1)
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(head_size)        # (n_heads, new, all so far)
```

The score table for one new token has a single row. The generation loop reads the prompt in one ordinary pass, which fills the cache, and after that feeds one token at a time:

```python
def generate_with_cache(prompt, n_new):
    ids, all_logits, sampler = list(prompt), [], np.random.default_rng(1)
    logits, caches = transformer(np.array(prompt))    # the prompt, once, in one pass
    for step in range(n_new):
        if step > 0:
            logits, caches = transformer(np.array(ids[-1:]), caches)   # ONLY the newest token
        all_logits.append(logits[-1])
        ids.append(pick(logits[-1], sampler))
    return ids, np.array(all_logits), caches
```

One detail matters with rotary positions (lesson 64): the new token must be rotated by its true position in the sequence, which is the number of tokens already in the cache, not by 0. In the example that is the line `positions = start + np.arange(n)`.

A cache is an optimisation, and an optimisation must not change the answer. Both loops use the same random seed for sampling, so if the logits agree, the text agrees:

```text
2. Generate 20 tokens after a prompt of 5 (sampled with a fixed seed, untrained weights)
   without cache: old . apprentice and apprentice old river old ...
   with cache   : old . apprentice and apprentice old river old ...
   same 20 tokens: True.  Largest difference between the two sets of logits: 1.8e-15

3. Work done (both blocks together)
                      token vectors through a block   query-key pairs compared
   without cache                             580                      9,740
   with cache                                 48                        620
   The cache did 12.1 times less block work and compared 15.7 times fewer pairs.
   The same count for longer generations (prompt 5), from the formulas:
        20 new tokens:          9,740 pairs without,        620 with  (16 times fewer)
       200 new tokens:      5,701,400 pairs without,     41,840 with  (136 times fewer)
      2000 new tokens:  5,369,414,000 pairs without,  4,018,040 with  (1,336 times fewer)
```

The text is nonsense because the weights are random; what matters is that the two lines are the same, and that the logits agree to fifteen decimal places. The saving grows with length because the naive loop's cost grows with the cube of the length (a table of `T * T`, rebuilt `T` times) and the cached loop's with the square. Note what the cache does not do: each new token is still compared with every earlier one, so the tokens of a long answer get steadily more expensive.

## The cache is not free: memory

The cache trades computing for memory. It holds a key and a value for every token, in every block:

```text
4. The cache after 24 tokens: keys and values of shape (4, 24, 12) in each of 2 blocks = 4,608 numbers
   formula: 2 * n_blocks * T * d_model = 4,608
   The same formula for 32 blocks of d_model 4096 at 2 bytes per number (one sequence):
       1,000 tokens:    0.5 GB
      10,000 tokens:    5.2 GB
     100,000 tokens:   52.4 GB
```

The second half applies the formula to the large configuration from the last row of lesson 63's table (an illustration, not any particular model). That model's weights, about 6.6 billion numbers at 2 bytes each, take 13 GB. Its cache for a single sequence of 100,000 tokens takes four times as much. And weights are shared by everyone using the model, while a cache belongs to one sequence: a machine serving many conversations at once needs one for each. At long lengths, this memory, more than the arithmetic, is what limits how many requests a machine can serve.

## Grouped-query attention: fewer keys and values

The cache holds keys and values, never queries. That suggests where to save. In ordinary multi-head attention every head has its own queries, keys and values. In **grouped-query attention**, a published design now common in open models, the heads are put into groups, and each group shares one set of keys and values while every head keeps its own queries:

```python
    Q = split_heads(x @ layer["W_query"], n_heads)                # (n_heads, T, head_size)
    K = split_heads(x @ layer["W_key"], n_kv_heads)               # (n_kv_heads, T, head_size)
    V = split_heads(x @ layer["W_value"], n_kv_heads)             # this is what a cache would store
    group = n_heads // n_kv_heads                                 # query heads per key/value head
    K, V = np.repeat(K, group, axis=0), np.repeat(V, group, axis=0)   # share: copy for each group member
```

The key and value matrices become narrower, and the cache shrinks by the same factor:

```text
A. Grouped-query attention: 4 query heads, fewer key/value heads
   key/value heads  parameters in the layer  cached numbers per token  output shape
                 4                    9,216                        96  (10, 48)
                 2                    6,912                        48  (10, 48)
                 1                    5,760                        24  (10, 48)
   2 shared key/value heads against 4 heads that are copies in pairs: largest difference 0.0e+00
   Key-value cache of one 100,000-token sequence, 32 blocks, 32 query heads of size 128, 2 bytes per number:
     32 key/value heads:  52.4 GB
      8 key/value heads:  13.1 GB
      1 key/value heads:   1.6 GB
```

The fourth line is the check that the sharing is implemented correctly: it gives exactly the output of an ordinary layer whose key and value heads are copies of each other in pairs. So grouped-query attention is ordinary attention with a restriction, and the question is how much the restriction hurts. The published finding is that a single shared key/value head (the extreme case, called multi-query attention) costs some quality, while a moderate number of groups stays close to full multi-head attention. Our random weights can show the saving but not the quality, which only training can.

## Looking at less: windows and sparse patterns

A different saving is to compute fewer scores. With a **sliding window**, each position attends only to the most recent `window` tokens. The number of scores then grows in proportion to the length, and the cache never needs more than `window` entries per block.

```text
B. Sliding window: scores that have to be computed (pairs of positions, one head)
        T  full causal  window 64  window share
       64        2,080      2,080        100.0%
      256       32,896     14,368         43.7%
     1024      524,800     63,520         12.1%
     4096    8,390,656    260,128          3.1%
   Reach test: change token 0 of 16. Furthest position whose vector moves, layer by layer:
     full attention  after layers 1, 2, 3: positions [15, 15, 15]
     window 4        after layers 1, 2, 3: positions [3, 6, 9]
```

The reach test shows what is lost and what is kept. With a window of 4, one layer carries information from token 0 no further than position 3. But position 3's vector now contains something of token 0, and the next layer passes it on to position 6, the third to position 9. Stacked layers relay information beyond the window, a step at a time. It arrives second-hand, though: a late position can no longer look directly at an early token and copy an exact detail from it.

More generally, **sparse attention** patterns let each position attend to a chosen subset: a local window plus a few positions that everything may look at, for example. All of them buy a lower cost by giving up some direct connections, and all are fixed before training. (Our code applies the window as a mask over a full table, which shows the result but saves nothing; a real implementation computes only the scores inside the window.)

## The same answer with less shuffling

There is one more saving, and it changes nothing about the model. Ordinary code builds the complete table of scores, turns it into weights, and multiplies by the values. But a row of the table is needed only while that row's output is being computed. So the work can be done in pieces:

```python
    for start in range(0, T, chunk):                              # a block of query positions at a time
        rows = slice(start, start + chunk)
        scores = Q[:, rows] @ K.transpose(0, 2, 1) / np.sqrt(head_size)   # (n_heads, chunk, T)
        attn = softmax(np.where(hidden[rows], -1e9, scores))
        mixed[:, rows] = attn @ V
        largest_table = max(largest_table, scores.size)
```

```text
C. Attention over 256 positions, computed all at once and in blocks of query positions
   block size  largest score table held  largest difference from the all-at-once output
          all                   262,144           -
           64                    65,536     0.0e+00
           16                    16,384     0.0e+00
            1                     1,024     1.0e-15
```

The output is the same, and the full table never exists. This is the idea, in its simplest form, behind the optimised attention routines in modern libraries: they compute exact attention, the same numbers, while arranging the work in small pieces so that the large table is never written to memory and read back. On real hardware, moving data in and out of memory is often what takes the time, so less traffic means more speed. The details belong to the libraries and the hardware (lesson 67). What to remember is that this kind of saving is free of any trade in quality, which windows and shared heads are not.

## What a long context costs in practice

A model's **context window** is the longest sequence it accepts. Putting these pieces together, a long context costs:

*   **Reading time.** Every prompt token passes through every block, and attention compares it with everything before it. Ten times the prompt is at least ten times the work, and more once the table dominates.
*   **Slower writing.** Each generated token is compared with the whole context, so the same answer takes longer after a long prompt than after a short one.
*   **Memory per conversation.** The cache grows with every token read or written and is not shared between sequences. A cache can be reused only for text that begins identically: change one early token and everything after it must be recomputed. Some services exploit this by storing the cache of a common opening and reusing it across requests.
*   **Reliability.** A model that accepts a long input does not necessarily use all of it equally well. Published evaluations have found information in the middle of very long inputs used less reliably than information near the start or the end, and lesson 64 showed that length itself has to be trained for.

So the practical advice has not changed since lesson 43: give the model what it needs, not everything you have, and test at the length you intend to use.

## Common mistakes, and how to know it works

1.  **Wrong positions with a cache.** The new token sits at position `start`, not 0. With rotary positions this bug raises no error; the output is simply wrong.
2.  **The wrong mask when several tokens arrive at once.** New token `i` may see the cached positions and new tokens up to itself. The example's mask is shifted by `start` for this reason.
3.  **Keeping a cache after the text changed.** Editing or removing an early token invalidates every later entry.
4.  **Using a cache where it does not apply.** It relies on the causal mask. During training, or in a model that reads in both directions, there is nothing to reuse.
5.  **Judging by the clock on a toy.** At this size, overheads swamp the arithmetic. Count operations, as the example does.

The test for a cache is exact: generate with and without it and compare the logits. Agreement to rounding error, as above, means it is right; anything larger is a bug.

When not to use these techniques: the cache has no drawback but memory, and every serious generation loop uses one. Grouped heads and windows are different. They are decisions about the model, made before training, with a possible cost in quality, and a window is a poor fit for tasks that need exact recall of distant text.

A large system differs from our toy in scale, not in kind: sequences are processed in batches, the cache lives in the accelerator's memory, and the libraries choose the fast attention routine for you.

## Where this leads

Our explorer can now say what a longer context costs, and how a cache, shared heads and careful computation pay part of the bill. That settles how expensive a model of a given size is to run. It leaves the larger question open: how big should the model be in the first place, and how much data and computing does a model of that size deserve? Lesson 66 counts parameters and compute, and looks at the scaling laws that guide the choice.

---

*"Looking everywhere is the gift; remembering what you have already seen is how you afford it."*

**End of Lesson 65**

---
