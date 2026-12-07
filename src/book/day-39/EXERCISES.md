These exercises practise the lesson's two habits: reading a loss as "how surprised was the model?", and checking every claim on text the model has not seen.

## Exercise 1: A suspicious first loss

You build a character-level model with a vocabulary of 65 characters. Before any training, you print the loss on one batch and get 6.9. What loss would you expect from a model that knows nothing, and what does 6.9 tell you? Name one likely cause and one fix.

<details>
<summary>Show answer</summary>

A model that knows nothing should spread its probability evenly over the 65 characters, which gives a loss of `log(65)`, about 4.17 (a perplexity of 65).

A loss of 6.9 is a perplexity of about 990: the model is doing far worse than an even guess. That is only possible if it is *confident and wrong*: it gives some characters a high probability before it has seen any data, so the true character often gets a very small one.

The usual cause is that the weights of the last layer start out too large, so the initial logits are far from zero and the softmax is sharply peaked on arbitrary characters. The fix is to start the output layer with small weights (the lesson's example uses a standard deviation of 0.01 for `W2`, and zeros for the bigram table), so the first logits are all close to zero. Training would still work without the fix, but the first few hundred steps would be wasted on undoing the bad start.

This is why the lesson prints the loss at step 0: 3.258 for the bigram table and 3.217 for the MLP, both next to `log(26) = 3.258`.

</details>

## Exercise 2: Fifteen times better?

A colleague compares two models on the same held-out article. Model A predicts whole words and has a perplexity of 45. Model B predicts single characters and has a perplexity of 3.1. The colleague concludes that B is about fifteen times better. What is wrong with the comparison? Assuming an average of six characters per word (five letters and a space), put the two models on the same scale and say which one is really ahead.

<details>
<summary>Show answer</summary>

The two numbers measure different things. A perplexity is "how many equally likely tokens the model is choosing between, per token". Choosing between 3.1 characters and choosing between 45 words are not the same kind of choice, because one word is several characters. Perplexities can only be compared when the tokens are the same.

To compare them, convert B to a per-word figure. To get a whole word right, B has to predict about six characters in a row. Uncertainty multiplies along the way: `3.1 ** 6` is about 888. So on the scale of words, B is choosing between roughly 888 equally likely words while A is choosing between 45.

Model A is far ahead, the opposite of the colleague's conclusion. (In terms of loss: B pays `log(3.1) = 1.13` per character, so about `6 * 1.13 = 6.8` per word, against `log(45) = 3.8` per word for A.)

The six-characters-per-word figure is rough, so the 888 is rough too, but no reasonable figure reverses the result.

</details>

## Exercise 3: Measure the surprise yourself

Open the "Run it" tab and pick `exercise_3_perplexity.py` from the file list. It contains a new short text (a sea voyage) and a bigram count table, and it prints placeholder losses of 0.000. Complete the TODOs: turn the counts into probabilities with a pseudo-count, write the average surprise, and compute the perplexity. Then read the three rows.

You are done when the validation perplexity for a pseudo-count of 0.1 is about 7.7 (the uniform guess is 24), and you can say which pseudo-count is best and why the largest and the smallest are both worse.

<details>
<summary>Show answer</summary>

```python
import numpy as np

text = """
the ship left the harbour at dawn. the sea was calm and the sky was grey. the captain stood at
the wheel and watched the waves. a gull followed the ship for an hour. the crew pulled the ropes
and raised the sail. the wind was strong and the ship was fast. at noon the sky was clear and the
sea was blue. the cook made soup and the crew ate on the deck. the captain looked at the chart
and marked the course. a storm came from the west in the evening. the waves were tall and the
wind was loud. the crew lowered the sail and tied the ropes. the ship rolled and the deck was
wet. at dawn the storm was gone and the sea was calm. the captain steered the ship to a small
island. the crew dropped the anchor near the shore. the sand was white and the water was warm.
a gull stood on the deck and watched the cook. the crew rowed a boat to the shore and found
fresh water. at noon the captain raised the anchor and the ship left the island. the wind was
fair and the course was clear. the crew sang on the deck in the evening. the sky was dark and
the stars were bright. the captain watched the stars and marked the chart. at dawn the crew saw
the harbour. the ship was home and the voyage was done.
"""
text = " ".join(text.split())

chars = sorted(set(text))
vocab_size = len(chars)
char_to_id = {c: i for i, c in enumerate(chars)}
data = np.array([char_to_id[c] for c in text])
n_train = int(0.85 * len(data))
train, val = data[:n_train], data[n_train:]
print(f"{len(train)} training tokens, {len(val)} validation tokens, vocabulary of {vocab_size}")

# counts[a, b] = how many times character b followed character a in the training text
counts = np.zeros((vocab_size, vocab_size))
np.add.at(counts, (train[:-1], train[1:]), 1)

unseen = int((counts[val[:-1], val[1:]] == 0).sum())
print(f"Validation pairs that never occur in the training text: {unseen}")


def bigram_probabilities(pseudo_count):
    smoothed = counts + pseudo_count
    return smoothed / smoothed.sum(axis=1, keepdims=True)


def average_surprise(probs, ids):
    p_true = probs[ids[:-1], ids[1:]]       # probability given to each true next character
    return -np.log(p_true).mean()


print(f"\nUniform guess: loss {np.log(vocab_size):.3f}, perplexity {vocab_size:.2f}")
for pseudo_count in (1.0, 0.1, 0.01):
    probs = bigram_probabilities(pseudo_count)
    train_loss = average_surprise(probs, train)
    val_loss = average_surprise(probs, val)
    print(f"pseudo-count {pseudo_count:<5} train loss {train_loss:.3f}   val loss {val_loss:.3f}   "
          f"val perplexity {np.exp(val_loss):.2f}")

# With no pseudo-count at all, one unseen pair is enough to make the loss infinite.
with np.errstate(divide="ignore", invalid="ignore"):
    raw = counts / counts.sum(axis=1, keepdims=True)
    print(f"pseudo-count 0     val loss {average_surprise(raw, val)}")
```

Output:

```text
1014 training tokens, 179 validation tokens, vocabulary of 24
Validation pairs that never occur in the training text: 12

Uniform guess: loss 3.178, perplexity 24.00
pseudo-count 1.0   train loss 1.940   val loss 2.108   val perplexity 8.23
pseudo-count 0.1   train loss 1.734   val loss 2.040   val perplexity 7.69
pseudo-count 0.01  train loss 1.702   val loss 2.155   val perplexity 8.63
pseudo-count 0     val loss inf
```

Three things to notice.

The bigram model cuts the perplexity from 24 to under 8, even on a text of only about a thousand characters.

The training loss keeps falling as the pseudo-count shrinks, but the validation loss does not: 0.1 is best. With a pseudo-count of 1 the model is too cautious. It hands a large share of every row to pairs that never occur, and takes it away from the pairs that do. With 0.01 it trusts the training counts too much, and the 12 validation pairs it never saw in training (the words "bright" and "voyage" account for eleven of them) each cost a large surprise. The pseudo-count is a hyperparameter, and like every hyperparameter it is chosen on validation text, not training text.

With no pseudo-count at all, those 12 pairs have a probability of exactly zero, and the validation loss is infinite.

</details>

## Exercise 4: Two characters of context, by counting

Open the "Run it" tab and pick `exercise_4_trigram_counts.py`. This extends exercise 3: the same text, but now you build a **trigram** model that predicts the next character from the previous two, still by counting. Fill the three-dimensional count table, write `trigram_loss`, and sample some text. Before you run it, predict: will the trigram's validation loss be better than the bigram's? Will its gap between training and validation loss be larger or smaller?

You are done when the trigram's validation loss with a pseudo-count of 0.1 is below 1.7 (the bigram's is 2.040), and you can explain what the "cells ever used" lines say about going on to four or five characters of context.

<details>
<summary>Show answer</summary>

```python
import numpy as np

text = """
the ship left the harbour at dawn. the sea was calm and the sky was grey. the captain stood at
the wheel and watched the waves. a gull followed the ship for an hour. the crew pulled the ropes
and raised the sail. the wind was strong and the ship was fast. at noon the sky was clear and the
sea was blue. the cook made soup and the crew ate on the deck. the captain looked at the chart
and marked the course. a storm came from the west in the evening. the waves were tall and the
wind was loud. the crew lowered the sail and tied the ropes. the ship rolled and the deck was
wet. at dawn the storm was gone and the sea was calm. the captain steered the ship to a small
island. the crew dropped the anchor near the shore. the sand was white and the water was warm.
a gull stood on the deck and watched the cook. the crew rowed a boat to the shore and found
fresh water. at noon the captain raised the anchor and the ship left the island. the wind was
fair and the course was clear. the crew sang on the deck in the evening. the sky was dark and
the stars were bright. the captain watched the stars and marked the chart. at dawn the crew saw
the harbour. the ship was home and the voyage was done.
"""
text = " ".join(text.split())

chars = sorted(set(text))
vocab_size = len(chars)
char_to_id = {c: i for i, c in enumerate(chars)}
data = np.array([char_to_id[c] for c in text])
n_train = int(0.85 * len(data))
train, val = data[:n_train], data[n_train:]
print(f"{len(train)} training tokens, {len(val)} validation tokens, vocabulary of {vocab_size}")

# Bigram: counts2[a, b] = how often b followed a.
counts2 = np.zeros((vocab_size, vocab_size))
np.add.at(counts2, (train[:-1], train[1:]), 1)

# Trigram: counts3[a, b, c] = how often c followed the two characters a, b.
counts3 = np.zeros((vocab_size, vocab_size, vocab_size))
np.add.at(counts3, (train[:-2], train[1:-1], train[2:]), 1)

print(f"Bigram table:  {counts2.size:>6} cells, {int((counts2 > 0).sum()):>4} ever used "
      f"({(counts2 > 0).mean():.0%})")
print(f"Trigram table: {counts3.size:>6} cells, {int((counts3 > 0).sum()):>4} ever used "
      f"({(counts3 > 0).mean():.0%})")


def normalise(counts, pseudo_count):
    smoothed = counts + pseudo_count
    return smoothed / smoothed.sum(axis=-1, keepdims=True)


def bigram_loss(probs, ids):
    return -np.log(probs[ids[:-1], ids[1:]]).mean()


def trigram_loss(probs, ids):
    return -np.log(probs[ids[:-2], ids[1:-1], ids[2:]]).mean()


print("\npseudo-count   bigram train / val     trigram train / val")
for pseudo_count in (1.0, 0.1, 0.01):
    p2 = normalise(counts2, pseudo_count)
    p3 = normalise(counts3, pseudo_count)
    print(f"{pseudo_count:<12}   {bigram_loss(p2, train):.3f} / {bigram_loss(p2, val):.3f}"
          f"          {trigram_loss(p3, train):.3f} / {trigram_loss(p3, val):.3f}")

# Sample from the trigram model: the context is the last TWO characters.
rng = np.random.default_rng(1)
p3 = normalise(counts3, 0.1)
ids = [char_to_id["t"], char_to_id["h"]]
for _ in range(80):
    ids.append(int(rng.choice(vocab_size, p=p3[ids[-2], ids[-1]])))
print("\nTrigram sample:", "".join(chars[i] for i in ids))
```

Output:

```text
1014 training tokens, 179 validation tokens, vocabulary of 24
Bigram table:     576 cells,  165 ever used (29%)
Trigram table:  13824 cells,  358 ever used (3%)

pseudo-count   bigram train / val     trigram train / val
1.0            1.940 / 2.108          1.739 / 1.980
0.1            1.734 / 2.040          1.033 / 1.591
0.01           1.702 / 2.155          0.820 / 1.693

Trigram sample: thed waschias cres fair atsrleaveerfnw nn.kund. the st.oc.uuvke sound to kvin the
```

Two characters of context beat one: the best validation loss falls from 2.040 to 1.591 (perplexity from 7.7 to 4.9), and the sample has more word-like pieces.

Now look at the price. The trigram table has 13,824 cells and the training text touches 358 of them, under 3%. With a pseudo-count of 0.1 the gap between training and validation loss is 0.56 for the trigram against 0.31 for the bigram, and with 0.01 it grows to 0.87: the table has many rows that were seen once or twice, and it repeats them with a confidence it has not earned. The choice of pseudo-count now matters a great deal (1.980 against 1.591), because most of the table *is* the pseudo-count.

Each extra character of context multiplies the table by 24. Four characters of context would need 331,776 cells for a thousand characters of text. This is why the lesson switches from counting to a network with embeddings: its size grows gently with the context, and what it learns about one context helps with similar ones.

</details>
