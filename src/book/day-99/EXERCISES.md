These exercises practise the capstone's habit: change one stage of the pipeline, predict what will happen further down, then measure it. The first two are judgement calls about a budget and a training log; the last two change the tokeniser and the cleaning step and measure the effect.

## Exercise 1: The recipe model

A friend has typed up three generations of family recipes: about 2 megabytes of text, roughly 500,000 tokens. They want a model that writes new recipes in the family's style, and plan to train a 50-million-parameter transformer from scratch on a laptop, "because bigger models are better". Using this lesson's budget reasoning, say what will go wrong, what size of model the data can support if they insist on training from scratch, and what you would do instead.

<details>
<summary>Show answer</summary>

**What goes wrong.** The model would have 100 parameters for every token of training text. With that much capacity and so little data, the cheapest way to lower the training loss is to memorise the recipes. The training loss will fall towards zero while the held-out loss falls for a while and then rises, and the samples will be near-copies of existing recipes with small corruptions. The compute is wasted too: by lesson 66's rule each pass over the data costs about `6 * 50,000,000 * 500,000`, which is 150 trillion operations, spent on learning the corpus by heart.

**What the data can support.** The two models in this lesson read their corpus about 11 and 15 times and did not overfit, with fewer parameters than the corpus had tokens (about 9,000 parameters for 10,000 tokens; 370,000 for 164,000). By the same proportion, 500,000 tokens supports a model of a few hundred thousand parameters, perhaps a million with dropout and early stopping. Such a model can learn the format of a recipe (ingredients, then steps, quantities with units) and the family's favourite phrases. It cannot learn cooking, or English, from 2 megabytes.

**What to do instead.** This is the case from the lesson's "when not to do this". General knowledge of language and of food has to come from somewhere, and 500,000 tokens cannot supply it. Take a pretrained model and adapt it to the recipes with the efficient fine-tuning of lesson 42, or simply put several of the family's recipes in the prompt as examples. Hold back a few recipes either way, compare the held-out loss before and after, and read the output. The small from-scratch model is still worth an afternoon, as a baseline and to see what the data alone contains.

</details>

## Exercise 2: Three logs, two reference points

Three people train the lesson's kind of model on the same corpus, with a vocabulary of 8,000 tokens (so `log(8000)` is about 8.99) and a bigram held-out loss of 5.20. Each shows you the start and end of a log:

*   **Run A:** step 1 loss 14.6; after 5,000 steps training loss 4.1, held-out loss 4.2.
*   **Run B:** step 1 loss 9.0; after 5,000 steps training loss 5.2, held-out loss 5.2, and flat for the last 3,000 steps.
*   **Run C:** step 1 loss 9.0; after 5,000 steps training loss 0.4, held-out loss 0.3.

For each run, say what the numbers tell you and what you would check first.

<details>
<summary>Show answer</summary>

**Run A: a bad start, a normal finish.** A model that knows nothing should score about 8.99. A first loss of 14.6 means the model began confidently wrong: the initial weights are too large (often the output projection or the embeddings), so the first logits are far from zero. Training recovered, because the loss ended below the bigram's 5.20 with training and held-out together, but the first steps were spent undoing the initialisation, and at larger scale that kind of start can diverge. Check the initial standard deviations and the scale of the first logits. The cure is in the initialisation, not in the learning rate.

**Run B: a model that has become a bigram table.** The start is right. The finish sits exactly on the bigram reference and stays there, which means the model has learned which token follows which and nothing else: it is not using its context. The usual causes are that attention cannot see the past at all (a mask applied the wrong way round, or one that hides everything but the current position), that position information is missing or wrong, or that the attention weights are not receiving gradient. Print the attention weights for one batch, as lesson 40 did. If every row puts all its weight on the current token, or the weights are uniform and never change, that is the fault. A learning rate that is far too low for the attention parameters can look the same, so check the update sizes as lesson 70 described.

**Run C: too good to be true.** A held-out loss of 0.3 on real text with 8,000 tokens would mean almost every next token is nearly certain, which real language does not allow, and held-out below training is a second warning. The model is seeing the answer. The usual causes: the causal mask is missing, so each position can read the token it is asked to predict; the targets are not shifted by one, so the model copies its input; or the held-out set is full of copies of training documents because the split was made before deduplication. Decode one batch and read inputs against targets, then test the mask: change a later token in the input and confirm that the logits at earlier positions do not move. Sampling is the quickest test of all. A model that scores 0.3 by cheating writes nonsense when it has to generate, because at generation time there is no future to look at.

</details>

## Exercise 3: Halve the vocabulary

The lesson's tokeniser used 64 merges. Open the "Run it" tab and pick `exercise_3_vocabulary_budget.py` from the file list. It builds the logbook, the tokeniser and a bigram model, and prints the held-out loss per token for 64 merges. Before changing anything, predict: with 32 merges, will there be more or fewer tokens, and will the loss per token go up or down? Then print, for 0, 16, 32, 64 and 128 merges, the vocabulary size, the number of held-out tokens, the loss per token and the loss per character (the sum of all token losses divided by the number of characters). You are done when you can say which of the two losses can be compared between tokenisers.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 99, Exercise 3 (solution): vocabulary size against loss per token and per character
"""
from collections import Counter

import numpy as np

rng = np.random.default_rng(0)
PEOPLE = ["ana", "ben", "cal", "dee", "eve", "fay"]
PLACES = ["northcamp", "southcamp", "basecamp", "highcamp"]
ITEMS = ["rope", "map", "lamp", "tent", "stove", "radio", "axe", "flag", "boat", "sled", "kite", "gold"]
WORLD = {item: (PEOPLE[i % 6], PLACES[(i * 5 + i // 4) % 4]) for i, item in enumerate(ITEMS)}


def sentence():
    item = ITEMS[rng.integers(len(ITEMS))]
    who, where = WORLD[item]
    other, place = PEOPLE[rng.integers(len(PEOPLE))], PLACES[rng.integers(len(PLACES))]
    return [
        f"the {item} is at {where} .", f"the {item} is with {who} .",
        f"where is the {item} ? asked {other} .", f"who has the {item} ? asked {other} .",
        f"{other} walked to {place} .",
    ][(0, 0, 0, 1, 1, 1, 2, 3, 4, 4)[rng.integers(10)]]


entries = [" ".join(sentence() for _ in range(3)) for _ in range(420)]
docs = list(dict.fromkeys(entries))            # exact duplicates removed, order kept
n_held = len(docs) // 10
held_docs, train_docs = docs[:n_held], docs[n_held:]


def train_bpe(documents, n_merges):
    """The lesson's tokeniser: returns the vocabulary and each word's pieces."""
    words = Counter(" " + w for d in documents for w in d.split())
    pieces = {w: list(w) for w in words}
    vocab = sorted(set("".join(words)))
    for _ in range(n_merges):
        pairs = Counter()
        for w, count in words.items():
            for pair in zip(pieces[w], pieces[w][1:]):
                pairs[pair] += count
        if not pairs:
            break
        a, b = max(pairs, key=pairs.get)
        vocab.append(a + b)
        for s in pieces.values():
            i = 0
            while i < len(s) - 1:
                if s[i] == a and s[i + 1] == b:
                    s[i:i + 2] = [a + b]
                else:
                    i += 1
    return vocab, pieces


def bigram_losses(n_merges):
    """Train the tokeniser and a bigram model; return (vocabulary size, the loss of every held-out token)."""
    # The tokeniser sees every document so that every held-out word has pieces. (The lesson's
    # PyTorch file avoids this by falling back to single bytes for words it has not seen.)
    vocab, pieces = train_bpe(train_docs + held_docs, n_merges)
    token_id = {tok: i for i, tok in enumerate(vocab)}
    eot, size = len(vocab), len(vocab) + 1

    def stream(documents):
        return np.array([t for d in documents
                         for t in [token_id[p] for w in d.split() for p in pieces[" " + w]] + [eot]])

    train, held = stream(train_docs), stream(held_docs)
    counts = np.ones((size, size))                       # add-one smoothing
    np.add.at(counts, (train[:-1], train[1:]), 1)
    probs = counts / counts.sum(axis=1, keepdims=True)
    return size, -np.log(probs[held[:-1], held[1:]])     # one loss per predicted token


held_characters = sum(len(d) + 1 for d in held_docs)     # +1: the space or end mark after each document
print("merges  vocabulary  held-out tokens  loss per token  loss per character")
for n_merges in (0, 16, 32, 64, 128):
    size, losses = bigram_losses(n_merges)
    print(f"{n_merges:>6}  {size:>10}  {len(losses):>15}  {losses.mean():>14.2f}  {losses.sum() / held_characters:>18.2f}")
print("\nLoss per token barely moves and is not even monotonic; loss per character falls steadily.")
print("Only the per-character column measures the same thing in every row.")
```

```text
merges  vocabulary  held-out tokens  loss per token  loss per character
     0          27             3258            1.49                1.50
    16          43             2013            1.49                0.93
    32          59             1568            1.36                0.66
    64          91             1085            1.33                0.45
   128         127              796            1.53                0.38

Loss per token barely moves and is not even monotonic; loss per character falls steadily.
Only the per-character column measures the same thing in every row.
```

Halving the merges from 64 to 32 turns 1,085 held-out tokens into 1,568, as expected: fewer merges, smaller pieces, longer sequences. The loss per token hardly changes (1.33 to 1.36), and across the whole table it wanders between 1.33 and 1.53 with no pattern. That column is not measuring one thing. With a small vocabulary many tokens are easy (the second half of a word is nearly certain once you have the first), with a large one each token carries more and is harder, and the average mixes the two effects.

The loss per character divides the same total surprise by the same amount of text in every row, so it can be compared, and it tells a clear story: 1.50 for single characters, 0.45 at 64 merges, 0.38 when every word is one token. (At 128 the tokeniser stopped after 100 merges, because nothing was left to merge, which is why the vocabulary is 127.) A bigram model sees one token back. The larger the tokens, the more text that one token covers, so the same simple model predicts better.

This does not mean the largest vocabulary is always best. Every token needs a row in the embedding table and enough occurrences to train it, and a word-level vocabulary cannot spell a word it has never seen. The lesson's 64 merges left the rarest words in pieces on purpose. What the exercise shows is narrower and more important: when you change the tokeniser, compare models per character or per byte, never per token.

</details>

## Exercise 4: Remove deduplication

Open the "Run it" tab and pick `exercise_4_duplicates_and_the_split.py`. It builds the same logbook, but a third of the raw lines are reposts of three entries, and it splits the raw lines into training and held-out sets without deduplicating. It reports a bigram model's held-out loss (line A). Predict first whether the loss will be higher or lower once duplicates are removed. Then count how many held-out documents are exact copies of training documents, build the careful pipeline (deduplicate, then hold out the last tenth) and report its loss (line B), and finally train with the duplicates but test on the clean held-out set (line C). You are done when lines A, B and C tell you whether the duplicates improved the model or only the test.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 99, Exercise 4 (solution): what skipping deduplication does to the held-out loss
"""
import numpy as np

rng = np.random.default_rng(0)
PEOPLE = ["ana", "ben", "cal", "dee", "eve", "fay"]
PLACES = ["northcamp", "southcamp", "basecamp", "highcamp"]
ITEMS = ["rope", "map", "lamp", "tent", "stove", "radio", "axe", "flag", "boat", "sled", "kite", "gold"]
WORLD = {item: (PEOPLE[i % 6], PLACES[(i * 5 + i // 4) % 4]) for i, item in enumerate(ITEMS)}


def sentence():
    item = ITEMS[rng.integers(len(ITEMS))]
    who, where = WORLD[item]
    other, place = PEOPLE[rng.integers(len(PEOPLE))], PLACES[rng.integers(len(PLACES))]
    return [
        f"the {item} is at {where} .", f"the {item} is with {who} .",
        f"where is the {item} ? asked {other} .", f"who has the {item} ? asked {other} .",
        f"{other} walked to {place} .",
    ][(0, 0, 0, 1, 1, 1, 2, 3, 4, 4)[rng.integers(10)]]


entries = [" ".join(sentence() for _ in range(3)) for _ in range(420)]
raw = entries + [entries[rng.integers(3)] for _ in range(200)]      # 200 reposts of three entries
raw = [raw[i] for i in rng.permutation(len(raw))]

words = sorted({w for d in raw for w in d.split()}) + ["<|endoftext|>"]
word_id = {w: i for i, w in enumerate(words)}
V = len(words)


def stream(documents):
    return np.array([word_id[w] for d in documents for w in d.split() + ["<|endoftext|>"]])


def bigram_loss(train_documents, test_documents):
    """Fit bigram counts on one list of documents, return the mean loss on another."""
    train, test = stream(train_documents), stream(test_documents)
    counts = np.ones((V, V))
    np.add.at(counts, (train[:-1], train[1:]), 1)
    probs = counts / counts.sum(axis=1, keepdims=True)
    return -np.log(probs[test[:-1], test[1:]]).mean()


# --- The careless pipeline: split the raw lines, no deduplication -------------------
n_held = len(raw) // 10
raw_train, raw_held = raw[:-n_held], raw[-n_held:]     # the last tenth is held out
print(f"A. no deduplication: {len(raw_train)} training documents, {len(raw_held)} held out, "
      f"held-out loss {bigram_loss(raw_train, raw_held):.2f}")

# How many held-out documents are exact copies of a training document?
train_set = set(raw_train)
leaked = sum(d in train_set for d in raw_held)
print(f"   {leaked} of the {len(raw_held)} held-out documents also occur in the training set")

# --- The careful pipeline: deduplicate, then split ------------------------------------
docs = list(dict.fromkeys(raw))                      # first copy of each, order kept
n_clean = len(docs) // 10
clean_train, clean_held = docs[:-n_clean], docs[-n_clean:]
print(f"B. deduplicate, then split: {len(clean_train)} training documents, {len(clean_held)} held out, "
      f"held-out loss {bigram_loss(clean_train, clean_held):.2f}")

# --- Duplicates in training, but an honest test -----------------------------------------
held_set = set(clean_held)
dup_train = [d for d in raw if d not in held_set]    # all the reposts stay in
print(f"C. duplicates kept in training, clean held-out set: {len(dup_train)} training documents, "
      f"held-out loss {bigram_loss(dup_train, clean_held):.2f}")
print("\nA looks better than B, but C equals B: the duplicates did not improve the model,")
print("they made the test easier.")
```

```text
A. no deduplication: 558 training documents, 62 held out, held-out loss 1.12
   21 of the 62 held-out documents also occur in the training set
B. deduplicate, then split: 378 training documents, 41 held out, held-out loss 1.24
C. duplicates kept in training, clean held-out set: 579 training documents, held-out loss 1.24

A looks better than B, but C equals B: the duplicates did not improve the model,
they made the test easier.
```

Without deduplication the held-out loss is 1.12, and with it 1.24. It is tempting to read that as "the first pipeline trained a better model". Line C shows it did not: the model trained with all 200 reposts scores 1.24 on the clean held-out set, exactly what the model trained without them scores. The duplicates changed the test, not the model. A third of the careless held-out set (21 documents of 62) consists of entries that are also in the training set, and text the model has already seen is easy to predict.

This is the reason the lesson deduplicates before it splits. A bigram model is too simple to memorise whole documents, so here the leak is worth about 0.1. A transformer with spare capacity can memorise reposted entries word for word, and for it the gap between the flattering number and the honest one is larger. Duplicates have a second cost that this exercise does not show: at scale, text repeated thousands of times takes a real share of the training budget and pulls the model's samples towards it, which is why lesson 60 spent so long on finding copies that are not exact.

</details>
