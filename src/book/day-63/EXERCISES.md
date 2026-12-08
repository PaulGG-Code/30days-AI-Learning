These exercises practise the two habits of this lesson: knowing what each piece of a modern block computes, and counting what each piece costs.

## Exercise 1: Where did the parameters go?

A team has a small modern-style model: vocabulary 50,000 tokens, `d_model = 256`, 6 blocks, tied embedding, no position table. They want a better model and can afford one of two changes: (a) double the vocabulary to 100,000 tokens so that more words become single tokens, or (b) double the depth to 12 blocks. Using the lesson's formula, work out the parameter count before and after each change. Which change adds more parameters, and which adds more capacity for computing on every token? Explain the difference.

<details>
<summary>Show answer</summary>

Use `total = vocab_size * d + 12 * n_blocks * d * d` (the normalisation gains are too few to matter).

*   **Now:** embedding `50,000 * 256 = 12.8 million`; blocks `12 * 6 * 256 * 256 = 4.7 million`; total about 17.5 million. Already 73% of this model is one table.
*   **(a) Vocabulary doubled:** embedding 25.6 million, blocks unchanged, total about 30.3 million: 73% more parameters.
*   **(b) Depth doubled:** embedding unchanged, blocks 9.4 million, total about 22.2 million: 27% more parameters.

Change (a) adds nearly three times as many parameters as (b), but they are a different kind of parameter. An embedding row is looked up only when its token appears. The 50,000 new rows belong to rarer tokens, so most of them are touched rarely, and none of them takes part in processing any other token. Block parameters are used on every token of every sequence: they are where the computing happens. Change (b) doubles those, for a quarter of the parameter cost.

So the parameter count alone misleads here. "A 30 million parameter model" from (a) has the same 4.7 million parameters of machinery as before. Whether a larger vocabulary is worth having is a question about tokenisation (shorter sequences, fewer split words) and about whether there is enough data to train the rare rows, not about model size. For small models it is good practice to report the count with and without the embedding table.

</details>

## Exercise 2: The first loss is wrong

A reader converts lesson 40's tiny model (12-token vocabulary) to the modern style in one go: RMS norm, gated feed-forward layer, tied weights, no biases. Lesson 40 created every array with `rng.normal(0, 0.5, shape)`, and the reader keeps that, with `d_model = 24`. Before any training, the average loss on random targets comes out at about 4.7. Lesson 41 said the first loss should be close to `log(vocab_size)`. What should it have been, which of the four changes is the likely cause, and how would you confirm it with one experiment?

<details>
<summary>Show answer</summary>

It should have been close to `log(12) = 2.48`, the loss of a model that gives every token the same probability. A first loss of 4.7 means the untrained model is confidently wrong: its logits differ widely from token to token, so the softmax puts most of the probability on one or two tokens, and the correct one usually gets very little.

The likely cause is **weight tying combined with the old initialisation**. After the final RMS norm, the vector at each position has 24 entries with root mean square 1. A logit is the dot product of that vector with a row of the embedding table, whose entries have spread 0.5. A sum of 24 such products has a spread of about `0.5 * sqrt(24) = 2.4`. Logits that differ by two or three units between tokens mean probabilities that differ by factors of ten or more. In lesson 40 the output matrix was separate, so it could have been given its own smaller starting values; with tying, the embedding table sets the size of the logits directly.

The other three changes are unlikely causes. RMS norm and the final norm fix the size of the vector going into the output layer, whatever the blocks did, so the gated layer and the missing biases cannot change the scale of the logits.

The experiment: change only the embedding's starting spread, from 0.5 to 0.1 (as in this lesson's example), and measure the first loss again. The logit spread drops to about `0.1 * sqrt(24) = 0.5`, and the loss comes out near 2.6, close to 2.48. One change, one measurement, and the cause is confirmed. The general habit: check the loss before training every time you change the architecture, because it costs one forward pass and catches scale mistakes immediately.

</details>

## Exercise 3: Write RMS normalisation and test it

Open the "Run it" tab and pick `exercise_3_rms_norm.py` from the file list. It contains lesson 40's `layer_norm` and a placeholder `rms_norm` that returns its input unchanged, followed by five small tests. Write `rms_norm`. You are done when test 1 prints a root mean square of 1 for every row, test 2 prints a change smaller than 0.0001, test 3 prints a difference smaller than 0.000001, and test 5 prints 0.500. Before you run it, predict test 4: when 3 is added to every entry of the input, which of the two normalisations notices?

<details>
<summary>Show answer</summary>

```python
import numpy as np

rng = np.random.default_rng(0)


def layer_norm(x, gain, bias):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gain * (x - mean) / np.sqrt(var + 1e-5) + bias


def rms_norm(x, gain):
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-5)
    return gain * x / rms


def rms(x):
    return np.sqrt(np.mean(x ** 2, axis=-1))


d_model = 16
x = rng.normal(0.5, 2.0, (5, d_model))            # 5 positions, 16 numbers each, mean not zero
gain, bias = np.ones(d_model), np.zeros(d_model)

out = rms_norm(x, gain)
print("1. rms of each input row :", np.round(rms(x), 3))
print("   rms of each output row:", np.round(rms(out), 3))

bigger = rms_norm(10 * x, gain)
print(f"2. input multiplied by 10: output changes by at most {np.abs(bigger - out).max():.1e}")

centred = x - x.mean(axis=-1, keepdims=True)
gap = np.abs(rms_norm(centred, gain) - layer_norm(centred, gain, bias)).max()
print(f"3. mean-zero input: largest difference from layer norm {gap:.1e}")

shifted = x + 3.0
print(f"4. add 3 to every entry: layer norm output moves by "
      f"{np.abs(layer_norm(shifted, gain, bias) - layer_norm(x, gain, bias)).max():.3f}, "
      f"RMS norm output moves by {np.abs(rms_norm(shifted, gain) - out).max():.3f}")

learned = rms_norm(x, np.full(d_model, 0.5))
print(f"5. with every gain set to 0.5, the output rms is {rms(learned)[0]:.3f}")
```

Output:

```text
1. rms of each input row : [1.759 1.445 2.308 2.099 2.53 ]
   rms of each output row: [1. 1. 1. 1. 1.]
2. input multiplied by 10: output changes by at most 5.3e-06
3. mean-zero input: largest difference from layer norm 1.1e-16
4. add 3 to every entry: layer norm output moves by 0.000, RMS norm output moves by 2.027
5. with every gain set to 0.5, the output rms is 0.500
```

Tests 1 and 5 show the job of the layer: whatever the size of the input, the output has the size the gain asks for. Test 2 shows why this protects a deep stack: a sub-layer that makes its output ten times too large has no effect on what the next sub-layer reads. (The change is not exactly zero because of the small constant inside the square root.) Test 3 confirms the lesson's claim that RMS norm is layer norm without the recentring.

Test 4 is the one real difference. Layer norm subtracts the mean, so a constant added to every entry disappears completely. RMS norm keeps it: the shifted vector points in a different direction, and so does the output. This is neither good nor bad in itself. It means a model with RMS norm can use the average of the vector as information, and a model with layer norm cannot. Published results suggest that for training stability the rescaling is the part that matters.

</details>

## Exercise 4: Spend a parameter budget

Open the "Run it" tab and pick `exercise_4_parameter_budget.py`. This extends the lesson's `count_parameters`. You have a budget of 30 million parameters for a modern-style model (tied embedding, no position table, gated feed-forward layer). Complete `count_parameters`, then write `widest_that_fits`, which finds the largest `d_model` (a multiple of 8) that stays within the budget for a given number of blocks. You are done when the script prints, for vocabularies of 32,000 and 8,000 tokens and for 2, 4, 8, 16 and 32 blocks, the width that fits, the total, and the share taken by the embedding table. Then answer: which shape leaves the most parameters for the blocks, and what does the vocabulary size do to that answer?

<details>
<summary>Show answer</summary>

```python
def count_parameters(vocab_size, d_model, n_blocks):
    """Modern-style model: tied embedding, no position table, no biases."""
    d = d_model
    return {
        "embedding": vocab_size * d,
        "attention": n_blocks * 4 * d * d,
        "feed-forward": n_blocks * 3 * d * (8 * d // 3),
        "normalisation": (2 * n_blocks + 1) * d,
    }


def widest_that_fits(vocab_size, n_blocks, budget):
    """The largest d_model (a multiple of 8) whose total stays within the budget."""
    d_model = 8
    while sum(count_parameters(vocab_size, d_model + 8, n_blocks).values()) <= budget:
        d_model += 8
    return d_model


budget = 30_000_000
for vocab_size in (32_000, 8_000):
    print(f"Budget {budget:,} parameters, vocabulary {vocab_size:,}")
    print("  blocks  d_model       total  embedding share  parameters in blocks")
    for n_blocks in (2, 4, 8, 16, 32):
        d_model = widest_that_fits(vocab_size, n_blocks, budget)
        count = count_parameters(vocab_size, d_model, n_blocks)
        total = sum(count.values())
        in_blocks = count["attention"] + count["feed-forward"]
        print(f"  {n_blocks:>6}  {d_model:>7}  {total:>10,}  {100 * count['embedding'] / total:>14.1f}%"
              f"  {in_blocks:>20,}")
    print()
```

Output:

```text
Budget 30,000,000 parameters, vocabulary 32,000
  blocks  d_model       total  embedding share  parameters in blocks
       2      632  29,812,072            67.8%             9,584,912
       4      520  29,619,720            56.2%            12,975,040
       8      416  29,929,120            44.5%            16,610,048
      16      320  29,906,240            34.2%            19,655,680
      32      240  29,814,000            25.8%            22,118,400

Budget 30,000,000 parameters, vocabulary 8,000
  blocks  d_model       total  embedding share  parameters in blocks
       2      960  29,803,200            25.8%            22,118,400
       4      704  29,425,088            19.1%            23,786,752
       8      512  29,266,432            14.0%            25,161,728
      16      368  28,951,664            10.2%            25,995,520
      32      264  28,892,424             7.3%            26,763,264
```

With a 32,000-token vocabulary, a wide two-block model spends 68% of its budget on the embedding table and has under 10 million parameters of machinery. The 32-block model is much narrower (240 instead of 632), so its embedding table is small and 22 million parameters go into blocks. The reason is in the formula: the embedding grows in proportion to the width, the blocks with its square, so for a fixed total a deeper, narrower model always has the smaller table.

The smaller vocabulary moves every row the same way: with 8,000 tokens even the two-block model has 22 million parameters in its blocks. For small models, the vocabulary size is one of the largest decisions in the parameter budget. For very large models it hardly matters, as the lesson's last table showed.

What the table cannot tell you is which shape learns best. Thirty-two blocks of width 240 and two blocks of width 960 are very different models, and "most parameters in blocks" is not the same as "lowest loss": very narrow vectors limit how much each position can carry, and very deep stacks are harder to train. Counting says what a design costs. Only training and a held-out loss say what it is worth. Lesson 66 comes back to depth against width.

</details>
