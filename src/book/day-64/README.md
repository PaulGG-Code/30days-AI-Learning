
# Lesson 64: Position without a table: rotary and relative position encodings

## Two sentences, one bag of words

Our explorer writes two lines in the logbook: "the explorer followed the apprentice." and "the apprentice followed the explorer." The same six tokens, and opposite meanings: who is leading whom depends entirely on the order. Then the explorer feeds both to the attention layer from lesson 63 with the position table switched off, and looks at the output for the final token. The two outputs are identical, to the last decimal place.

This lesson is about how a transformer is told where its tokens are. Lesson 40 used a table with one learned vector per position, and lesson 63 left that table as the last old-fashioned part of the model. We will see why some answer is needed, why the table and its formula-based cousin stop working past the length they were trained on, and how the method most common in published models today, **rotary position embeddings** (RoPE), puts position into the attention calculation itself. Then we check its central property with numbers, and test honestly how far it reaches.

There are two example files: `rotary_position_embeddings.py` (the mechanics, on the two sentences above) and `train_positions_length_test.py` (three small trained models, tested on sequences longer than they were trained on).

## Why attention has to be told

Recall the attention calculation (lesson 40). The output at a position is a weighted average of value vectors, with weights that come from dot products between that position's query and the other positions' keys. Queries, keys and values are computed from each token's vector alone. Nothing in the calculation refers to where a token sits. So if the tokens a position can see are rearranged, each one gets the same weight as before, and the weighted average does not change.

The **permutation test** makes this concrete. The final position of our two sentences sees the same six tokens in a different order. We compare its output for the two sentences, with position information supplied in four ways:

```text
1. Permutation test: two sentences with the same words in a different order
   A: the explorer followed the apprentice .     B: the apprentice followed the explorer .
   largest difference between A and B in the output at the LAST position:
     positions: none        0.0000
     positions: table       1.2453
     positions: sinusoidal  0.9430
     positions: rotary      0.4568
```

Without position information the difference is exactly zero: at that position, the layer cannot know who followed whom. (Earlier positions do differ, but only because the causal mask lets them see different sets of tokens, not because they know the order.) Any of the three methods breaks the tie. The sizes of the three differences mean nothing, since the weights are random; what matters is zero against not zero.

## Two absolute answers: a table and a formula

**A learned table.** Lesson 40's answer was a second embedding table, one row per position, added to the token vectors before the first block. It is simple and works well up to its last row. Past it there is nothing:

```text
2. The learned table has 8 rows. Rows available for position 8: 0
```

You could add rows later, but they would be untrained random numbers. The table fixes the model's maximum length on the day training starts.

**A formula.** The original transformer (Day 13) used **sinusoidal positions** instead: the vector for position `p` is made of sines and cosines of `p` at many different speeds, from fast (a full cycle every six positions or so) to very slow.

```python
def sinusoidal(positions, size):
    """Row p = sines and cosines of p at `size / 2` different speeds, fast to slow."""
    speeds = 10000.0 ** (-np.arange(0, size, 2) / size)          # 1, ..., about 1/10000
    angles = np.outer(positions, speeds)                         # (T, size / 2)
    out = np.empty((len(positions), size))
    out[:, 0::2], out[:, 1::2] = np.sin(angles), np.cos(angles)
    return out
```

A formula has a vector for every position, however large, and no parameters. But having a vector is not the same as knowing what to do with it. Both methods are **absolute**: they tell the model "this token is at position 37". A model trained on sequences up to length 16 has never seen what position 37 looks like, and nothing forces it to treat that vector sensibly. The second example measures exactly this, further down.

## What matters is the offset

Think about what a language model needs position for. "The adjective just before this noun", "the opening bracket a few tokens back", "the subject earlier in this sentence": nearly always it is the distance between two tokens, the **offset**, not the address of either. A phrase means the same at the start of a document and on page ten. Methods built on this idea are called **relative position encodings**.

The sinusoidal vectors already hint at it:

```text
3. Sinusoidal vectors: dot product of the vectors for two positions 3 apart
     positions   2 and   5: 8.928679
     positions  40 and  43: 8.928679
     positions 900 and 903: 8.928679
   The same every time: the dot product depends on the offset, not on where you are.
```

The offset information is there, but it is added into the token vector at the input, where it is mixed with the content and passed through learned matrices before any dot product is taken. The model has to learn to dig it out. Published relative methods instead act directly on the attention scores. Some add a learned number to each score, chosen by the offset between query and key. Some subtract a penalty that grows with distance. The one that has become most common in published language models changes the queries and keys themselves, by rotating them.

## Rotary position embeddings: turn the vectors

Take two numbers of a query vector and treat them as an arrow on a flat sheet of paper. Do the same with two numbers of a key. The dot product of two arrows depends on their lengths and on the angle between them: largest when they point the same way, zero at a right angle, negative when opposed.

Now turn each arrow by an angle proportional to its token's position: the query at position `m` by `m * speed`, the key at position `n` by `n * speed`. The lengths do not change. The angle between the arrows changes by `(m - n) * speed`, which depends only on the offset. Move both tokens ten places along and both arrows turn by the same extra amount, so the angle between them, and with it the dot product, stays the same.

That is the whole idea. RoPE splits each query and key vector into pairs of dimensions, (0, 1), (2, 3) and so on, and turns every pair this way, each pair at its own speed:

```python
def rotate(x, positions):
    """Rotate each pair of dimensions (0,1), (2,3), ... of x by angle = position * speed of the pair.

    x has shape (..., T, size). Pair i turns at speed 10000 ** (-2i / size) radians per position.
    """
    size = x.shape[-1]
    speeds = 10000.0 ** (-np.arange(0, size, 2) / size)          # one speed per pair
    angles = np.outer(positions, speeds)                         # (T, size / 2)
    cos, sin = np.cos(angles), np.sin(angles)
    first, second = x[..., 0::2], x[..., 1::2]                   # the two members of every pair
    out = np.empty_like(x)
    out[..., 0::2] = first * cos - second * sin                  # the standard 2-D rotation
    out[..., 1::2] = first * sin + second * cos
    return out
```

The two lines that fill `out` are the school formula for turning a point `(a, b)` by an angle: `(a cos - b sin, a sin + b cos)`. The speeds are the same family as the sinusoidal ones. In the attention layer, it is one extra line:

```python
    if positions is not None:
        Q, K = rotate(Q, positions), rotate(K, positions)        # the values are NOT rotated
```

Three things to notice. The rotation is applied to queries and keys inside every attention layer, not once at the input. The values are left alone: position decides *where* to look, and what is collected stays unrotated. And there are no new parameters, and no table to run out of.

## The check: shift everything, nothing changes

The claim is that the score between a query and a key depends on their offset and not on where they are. The example takes one random query and one random key and places them at various positions:

```text
4. RoPE: score between a query at position m and a key at position n
   rotation keeps lengths: |q| = 3.654152, |q rotated to position 7| = 3.654152
   same offset (key 2 places before the query), different places:
     m =      2, n =      0: score 0.102313615
     m =     10, n =      8: score 0.102313615
     m =    503, n =    501: score 0.102313615
     m = 100002, n = 100000: score 0.102313615
   same query position, different offsets:
     m =     10, n =     10: score 1.259001183   (offset 0)
     m =     10, n =      9: score 1.504457991   (offset 1)
     m =     10, n =      8: score 0.102313615   (offset 2)
     m =     10, n =      7: score -1.808166412   (offset 3)
```

With the offset held at 2, the score agrees to nine decimal places whether the pair sits at the start or a hundred thousand tokens in. Change the offset and the score changes. The same holds for the whole attention layer. Move sentence A from positions 0 to 5 up to positions 100 to 105:

```text
5. Shift test: move sentence A from positions 0-5 to positions 100-105.
   largest change anywhere in the attention layer's output:
     positions: sinusoidal  1.93e+00
     positions: rotary      6.66e-16
```

With sinusoidal vectors added at the input, the output changes a great deal: the same sentence looks different in a different place. With RoPE the change is a rounding error. This **shift test** is the first thing to run on any RoPE implementation.

## Does it reach further than it was trained?

The table cannot go past its last row. RoPE can compute a score at any position. It is tempting to conclude that a RoPE model handles any length. It does not, and the reason is visible in the speeds:

```text
6. The four pairs of one head turn at different speeds
   pair  radians per position  positions per full turn  turns covered by offsets up to
                                                         63 (training)   511 (8 times longer)
      0                 1.000                      6.3         10.027                 81.328
      1                 0.100                     62.8          1.003                  8.133
      2                 0.010                    628.3          0.100                  0.813
      3                 0.001                   6283.2          0.010                  0.081
```

The fast pairs tell neighbouring offsets apart but repeat: pair 0 comes back to where it started every 6.28 positions, so on its own it can hardly separate offset 3 from offset 47, seven turns further back. The slow pairs separate distant offsets, but a model trained with offsets up to 63 has seen pair 2 cover only a tenth of a turn. Run it at eight times the length, and that pair reaches angles the model has never met. RoPE guarantees that an offset the model knows gives the same score everywhere. It promises nothing about offsets the model has never seen.

The second example tests this on trained models. The task needs relative position only: at each position, write the token that appeared three places earlier. One attention head is trained on sequences of 16 tokens (with hand-written gradients, checked numerically as in lesson 40) and tested on longer ones. For the longer tests, only positions 16 and beyond are scored.

```text
2. Trained on length 16. Share of answers correct (chance = 0.125).
   For longer tests only positions 16 and later are scored: the ones training never saw.
   positions    final loss    T = 16   T = 24   T = 32   T = 64  T = 128
   table            0.0000     1.000  no rows  no rows  no rows  no rows
   sinusoidal       0.0000     1.000    0.275    0.329    0.280    0.243
   rotary           0.0000     1.000    0.989    0.967    0.576    0.344
```

All three solve the task perfectly at the trained length. The table cannot run beyond it. The sinusoidal model can run, and is close to guessing as soon as it meets a position it was not trained on. The rotary model carries on almost perfectly to twice the trained length, then fades: 58% at four times, 34% at eight times. The last table shows why:

```text
3. Rotary model: where does the LAST position look?
   length  weight on the right token (3 back)  weight on offsets 16 and beyond
       16                               0.994                           0.000
       24                               0.871                           0.124
       32                               0.888                           0.108
       64                               0.074                           0.926
      128                               0.050                           0.950
```

Training taught the head to give offset 3 a higher score than offsets 0 to 15. It never had a reason to give offsets 16 and beyond a low score, because they never occurred. In a long sequence there are many of them, some happen to score high, and together they take the attention away. This is the honest summary: relative position makes a learned pattern hold wherever it occurs, which is real help, but length generalisation is not free. A model is reliable at the lengths it was trained and tested on.

## What changes at scale

A large model applies the same rotation in every head of every block, to much longer vectors, so there are dozens of speeds instead of our four or eight. The cosines and sines depend only on position, so they are computed once and reused. Published models that are meant to work at long lengths are trained on long sequences. There are also published methods for stretching a trained model's range by slowing down the rotation speeds, normally followed by further training at the new length. No published method makes the problem disappear, and long-range behaviour has to be measured, not assumed.

Our toy differs from a real model in the obvious ways: one head, one layer, a task with a single fixed offset, and sequences of random letters. A real model learns many patterns at many ranges at once. The sharp collapse in our table is the toy's version of what is usually a gradual decline.

## Common mistakes, and how to know it works

1.  **Rotating the values, or only the queries.** Queries and keys both, values never. Rotate only one side and the score depends on absolute position again.
2.  **An odd vector size.** The dimensions are rotated in pairs, so the size of each head's vectors must be even.
3.  **Wrong positions during generation.** When a model generates one token at a time and reuses earlier work (the next lesson), the new token must be rotated by its true position in the sequence, not by 0.
4.  **Passing only the shift test.** A model with no position information at all also passes it. Run the permutation test as well: one checks that absolute position has no effect, the other that order has one.
5.  **Assuming the context is unlimited.** The model will run at any length. Whether its answers are any good there is a separate question, answered only by testing at that length.

When is a table the better choice? When inputs have a fixed size and layout, such as a small grid of image patches, absolute position is exactly what you want and a learned table is the simplest thing that works. RoPE earns its place where sequences vary in length and the same patterns recur at every position, which describes text.

## Where this leads

The explorer's model no longer has a last row to run out of. What it has instead is a bill. Every token looks at every earlier token, so a sequence twice as long costs four times as many scores, and generating text repeats most of that work for each new token. Lesson 65 measures that cost, and builds the cache that makes generation affordable.

---

*"A table tells each word its address; a rotation tells each pair of words how far apart they stand, and that was the question all along."*

**End of Lesson 64**

---
