These exercises practise reasoning about position the way an engineer has to: what a model can and cannot do past its trained length, how to tell a working implementation from a broken one, and what the rotation can express.

## Exercise 1: The 512-row model and the 2,000-token report

A team trained a small language model with a learned position table of 512 rows. Users now want it to summarise reports of about 2,000 tokens. Three proposals are on the table: (a) append 1,488 new rows to the position table; (b) retrain the same model with rotary position embeddings on the same data, which was cut into windows of 512 tokens, and then run it on 2,000 tokens; (c) cut each report into overlapping pieces of 512 tokens, summarise each, and summarise the summaries. For each proposal, say what will happen and why. What would you recommend?

<details>
<summary>Show answer</summary>

**(a) Appending rows.** The new rows are random numbers. The model has never seen them, so from position 512 onwards its input is noise added to the token vectors. The model will run, and its output for the later part of the report will be poor. The rows would have to be trained, which means training on sequences of 2,000 tokens. At that point the real work is the training, not the rows.

**(b) Rotary positions, still trained on 512-token windows.** The model will run at 2,000 tokens with no error, and patterns that span short distances (the grammar of a sentence, a name mentioned a few lines earlier) will work at every position, because the same offset gives the same score everywhere. But every offset larger than 511 is one the model has never been trained on. The lesson's experiment showed what that can do: nearly perfect at twice the trained length, 58% at four times, with attention drifting to offsets training never constrained. Four times the trained length is exactly this proposal. And a summary depends on long-range links more than most tasks. So (b) is better than (a) and still not something to ship untested.

**(c) Pieces, then a summary of summaries.** This keeps the model inside the length it was trained for, so each call is reliable. The cost is that links between distant parts of the report are seen only through the intermediate summaries, and detail can be lost in the first round.

Recommendation: (c) works today and can be evaluated today. If long reports matter enough, the durable fix is a rotary model trained (or further trained) on sequences as long as the ones it will be used on, and then tested at that length with examples whose answer depends on the far end of the document. Whatever is chosen, measure quality as a function of input length: a single average score hides exactly the failure in question.

</details>

## Exercise 2: The shift test passes, but something is wrong

A reader adds RoPE to lesson 63's attention layer. The shift test passes beautifully: moving the sentence from positions 0-5 to positions 100-105 changes the output by `0.0e+00`. Pleased, they train a model, and it behaves as if word order did not exist. The relevant lines are:

`positions = np.arange(len(x))`, then `Q = rotate(Q, positions)`, then `K = rotate(K, np.zeros(len(x)))` followed, two lines later, by `scores = rotate(Q, -positions) @ K.transpose(0, 2, 1) / np.sqrt(head_size)`.

What has happened, why did the shift test not catch it, and which test would have?

<details>
<summary>Show answer</summary>

Follow the rotations. The keys are "rotated" by position 0 for every token, which is no rotation. The queries are rotated by their positions and then, in the `scores` line, rotated back by the same amounts. A rotation followed by its reverse is nothing. So the scores are computed from unrotated queries and unrotated keys: this is attention with no position information at all, exactly lesson 63's layer with the position table removed.

The shift test passed because a layer that ignores position entirely is unaffected by a shift of positions. The clue was in the number: a correct RoPE layer gives a change like `6.66e-16`, the rounding error of real rotations that cancel. Exactly `0.0e+00` suggests that nothing was computed differently at all.

The permutation test would have caught it at once. Feed "the explorer followed the apprentice ." and "the apprentice followed the explorer ." and compare the output at the last position. A layer with working position information gives a clear difference; this one gives `0.0000`.

The two tests check opposite things, and an implementation needs both. The shift test checks that the layer does *not* depend on absolute position. The permutation test checks that it *does* depend on order. No position information passes the first and fails the second. Absolute positions (a table, or sinusoidal vectors) pass the second and fail the first. Only relative position passes both. A third quick check is to print the scores for one query against the same key placed at several offsets, as in part 4 of the lesson's example: if they are all equal, there is no position in them.

</details>

## Exercise 3: RoPE with complex numbers

Open the "Run it" tab and pick `exercise_3_rope_with_complex_numbers.py` from the file list. Many implementations of RoPE treat each pair of dimensions `(a, b)` as one complex number `a + bi`, because multiplying a complex number by `e^(i * angle)` turns it by that angle. The file contains the lesson's `rotate` and a placeholder `rotate_complex` that returns its input unchanged. Write `rotate_complex`. You are done when check 1 prints a difference below `1e-12`, check 2 (a shift of 1,000 positions) prints a change below `1e-10`, and the two numbers in check 4 agree. Notice what the unfinished starter prints for check 2, and connect it to exercise 2.

<details>
<summary>Show answer</summary>

```python
import numpy as np

rng = np.random.default_rng(0)
head_size = 8


def rotate(x, positions):
    """The lesson's version: rotate pair i of every row by angle = position * speed of pair i."""
    size = x.shape[-1]
    speeds = 10000.0 ** (-np.arange(0, size, 2) / size)
    angles = np.outer(positions, speeds)
    cos, sin = np.cos(angles), np.sin(angles)
    first, second = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = first * cos - second * sin
    out[..., 1::2] = first * sin + second * cos
    return out


def rotate_complex(x, positions):
    """The same rotation, with each pair treated as one complex number."""
    size = x.shape[-1]
    speeds = 10000.0 ** (-np.arange(0, size, 2) / size)
    angles = np.outer(positions, speeds)                     # (T, size / 2)
    z = x[..., 0::2] + 1j * x[..., 1::2]                     # pair (a, b) becomes a + bi
    z = z * np.exp(1j * angles)                              # multiplying by e^(i angle) rotates
    out = np.empty_like(x)
    out[..., 0::2], out[..., 1::2] = z.real, z.imag
    return out


T = 6
Q = rng.normal(0, 1, (T, head_size))          # one query vector per position
K = rng.normal(0, 1, (T, head_size))          # one key vector per position
positions = np.arange(T)

gap = np.abs(rotate_complex(Q, positions) - rotate(Q, positions)).max()
print(f"1. largest difference from the lesson's rotate: {gap:.1e}")

scores = rotate_complex(Q, positions) @ rotate_complex(K, positions).T
shifted = rotate_complex(Q, positions + 1000) @ rotate_complex(K, positions + 1000).T
print(f"2. shift every position by 1000: scores change by at most {np.abs(shifted - scores).max():.1e}")

plain = Q @ K.T
print(f"3. diagonal (offset 0) scores equal the unrotated ones: "
      f"largest difference {np.abs(np.diag(scores) - np.diag(plain)).max():.1e}")
print(f"   off-diagonal scores differ from the unrotated ones by up to "
      f"{np.abs(scores - plain).max():.3f}")

zq = Q[4, 0::2] + 1j * Q[4, 1::2]             # query at position 4, as 4 complex numbers
zk = K[1, 0::2] + 1j * K[1, 1::2]             # key at position 1
speeds = 10000.0 ** (-np.arange(0, head_size, 2) / head_size)
one_line = np.sum(zq * np.conj(zk) * np.exp(1j * (4 - 1) * speeds)).real
print(f"4. score(4, 1) from the table {scores[4, 1]:.6f}, from the one-line formula {one_line:.6f}")
```

Output:

```text
1. largest difference from the lesson's rotate: 4.4e-16
2. shift every position by 1000: scores change by at most 3.9e-14
3. diagonal (offset 0) scores equal the unrotated ones: largest difference 4.4e-16
   off-diagonal scores differ from the unrotated ones by up to 3.570
4. score(4, 1) from the table 0.333605, from the one-line formula 0.333605
```

Check 1 confirms that the complex version is the same rotation as the lesson's, to rounding error. Check 2 is the shift test. Check 3 shows two things at once: a token's score with itself (offset 0) is untouched by RoPE, because query and key are turned by the same angle, while the scores between different positions do change, which is the position information.

Check 4 is RoPE in one line. For each pair, `q * conj(k)` is a complex number that holds the content match between the query and the key, and `e^(i * offset * speed)` turns it by an angle that depends only on the offset. The positions `m` and `n` never appear separately, only as `m - n`. That is the lesson's central claim, visible in the formula.

The unfinished starter printed a change of exactly `0.0e+00` for the shift test, with no rotation at all. That is the bug of exercise 2: a shift test that passes with exactly zero is a warning, not a success.

</details>

## Exercise 4: Build a "look 3 back" head by hand

Open the "Run it" tab and pick `exercise_4_look_three_back_by_hand.py`. This uses the `rotate` function of exercise 3 and the lesson's example. The lesson's second example trained a head to look at the token 3 places back. Here you build one by hand. Every token offers the same key, and you choose the query (TODO 1) so that, after RoPE, the last position's score is highest for the key 3 places back. Then do the same for a head that uses only the fastest pair (TODO 2). You are done when, at sharpness 32, the head puts 0.800 of its attention on the token 3 back at length 16. Then read the table: what happens as the sequence grows, where does the stray attention go, and what does the last line tell you about why RoPE uses many speeds?

<details>
<summary>Show answer</summary>

```python
import numpy as np

head_size = 8
LAG = 3


def rotate(x, positions):
    """The lesson's RoPE: rotate pair i of every row by angle = position * speed of pair i."""
    size = x.shape[-1]
    speeds = 10000.0 ** (-np.arange(0, size, 2) / size)
    angles = np.outer(positions, speeds)
    cos, sin = np.cos(angles), np.sin(angles)
    first, second = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = first * cos - second * sin
    out[..., 1::2] = first * sin + second * cos
    return out


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def last_position_attention(key, query, T):
    """Attention weights of the last position of a T-token sequence, indexed by offset (0 = itself)."""
    positions = np.arange(T)
    K = rotate(np.tile(key, (T, 1)), positions)              # every token offers the same key
    q = rotate(query[None, :], [T - 1])[0]                   # the query of the last position
    return softmax(K @ q)[::-1]                              # reversed: index = how far back


key = np.ones(head_size) / np.sqrt(head_size)                # the same for every token, length 1

for sharpness in (8.0, 32.0):
    # Turning the key BACK by 3 positions gives a query that lines up with the key 3 places earlier.
    query = sharpness * rotate(key[None, :], [-LAG])[0]
    print(f"sharpness {sharpness:.0f}")
    print("  length  weight on 3 back  largest other weight (at offset)")
    for T in (16, 32, 64, 128, 512):
        w = last_position_attention(key, query, T)
        others = w.copy()
        others[LAG] = 0
        print(f"  {T:>6}  {w[LAG]:>16.3f}  {others.max():>20.3f} ({others.argmax()})")

# Which pairs do the work? Keep only the fastest pair and look again at length 512.
fast_key = np.zeros(head_size)
fast_key[:2] = 1 / np.sqrt(2)                                # pair 0 only (a full turn every 6.28 positions)
fast_query = 32.0 * rotate(fast_key[None, :], [-LAG])[0]
w = last_position_attention(fast_key, fast_query, 512)
rivals = np.sum(w >= w[LAG] / 2) - 1
print(f"\nfastest pair only, length 512: weight on 3 back {w[LAG]:.3f}; "
      f"other offsets with at least half that weight: {rivals}")
```

Output:

```text
sharpness 8
  length  weight on 3 back  largest other weight (at offset)
      16             0.285                 0.185 (9)
      32             0.255                 0.166 (9)
      64             0.183                 0.119 (9)
     128             0.116                 0.076 (66)
     512             0.087                 0.057 (66)
sharpness 32
  length  weight on 3 back  largest other weight (at offset)
      16             0.800                 0.142 (9)
      32             0.799                 0.142 (9)
      64             0.769                 0.136 (9)
     128             0.648                 0.122 (66)
     512             0.645                 0.122 (66)

fastest pair only, length 512: weight on 3 back 0.028; other offsets with at least half that weight: 33
```

**The construction.** At the last position `m`, the query is turned by `m` steps. The key 3 places back is turned by `m - 3` steps. If the query starts out as the key turned back by 3 steps, then after rotation both have been turned by `m - 3` steps in total and point the same way: the highest possible score. Every other offset leaves an angle between them and a lower score. Multiplying the query by a larger number (the sharpness) stretches the differences between scores, so the softmax concentrates more. A trained model does the same thing by growing its weights.

**What the table shows.** At sharpness 32 the head puts 0.800 on the right token at length 16, and still 0.645 at length 512. Unlike the trained model in the lesson, it does not collapse, because by construction every other offset scores lower than offset 3, including the ones a short training run would never have seen. That is the difference between what the mechanism can express and what training happened to teach.

It does lose weight, though, and the rival offsets say why. The largest rival is offset 9, then offset 66 once the sequence is long enough to contain it. Offset 9 is 3 plus about one full turn of the fastest pair (6.28 positions); offset 66 is 3 plus about one full turn of the second pair (62.8 positions), which is also ten turns of the fastest. At those offsets one or two pairs look exactly as they do at offset 3, and only the slower pairs tell them apart. The longer the sequence, the more such near-matches there are to share the attention.

**The last line** makes the point sharply. With only the fastest pair, the head cannot distinguish offset 3 from 3 plus any whole number of turns: at length 512 it puts 0.028 on the right token and 33 other offsets get at least half as much. One speed gives a ruler that repeats. Many speeds together, fast ones for precision and slow ones to tell the repeats apart, give a position signal that is unique over a long range. It is the same idea as the hands of a clock.

</details>
