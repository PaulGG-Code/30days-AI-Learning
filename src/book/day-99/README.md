
# Lesson 99: Grand capstone, part one: build and train your own small language model

## Everything out of the pack

At the last camp below the summit, our explorer empties the pack onto a groundsheet. Every tool in it was earned on an earlier day: the tokeniser, the cleaning rules, the data loader, the transformer block, the training loop, the logbook of curves. Nothing new is needed for the final climb. What is left is to use all of it, in the right order, on one thing.

This lesson and the next do exactly that, and introduce no new theory. Lesson 99 builds a **base model**: a language model trained only to predict the next token of text (lesson 70). Lesson 100 turns that model into an assistant, evaluates it and serves it. Each stage has had its own lesson, so each gets one short section here: what the stage decides, the few lines that do it, and what the output looks like when it has gone right. The last section sets every stage beside what a large lab does at the same point.

Two files carry the work. The browser file runs the whole pipeline in numpy in about a second. The PyTorch file is the real small version, with the modern block of lessons 63 and 64.

## What the model is for, and what it may cost

Purpose comes first, because it decides everything after it. Our expedition keeps a logbook: short entries saying where each piece of kit is and who has it. In lesson 100 we want a small assistant that answers questions about the kit. So the base model's job is to learn the language of the logbook and the facts in it.

The logbook is generated inside the file from a small world: twelve items, six people, four camps, and a table `WORLD` that gives each item one holder and one place. Each entry is three sentences drawn from five kinds:

```python
    return [
        f"the {item} is at {where} .",                    # the place depends on the item, 3 words back
        f"the {item} is with {who} .",
        f"where is the {item} ? asked {other} .",
        f"who has the {item} ? asked {other} .",
        f"{other} walked to {place} .",
    ][(0, 0, 0, 1, 1, 1, 2, 3, 4, 4)[rng.integers(10)]]
```

Generated text has one great advantage, the same one lesson 49 used: we know every fact, so we can mark the model's output. Look also at where the information sits. In `the stove is at southcamp .` the last word is decided by a word three places back. A model that sees only the previous word cannot know it. That is the structure we want the model to find.

Now the budget. Lesson 66 gave the rule: training costs about `6 * parameters * tokens read` operations. A browser can spare about a second of numpy, which buys roughly 9,000 parameters reading 115,000 tokens: `6 * 8976 * 115200`, about 6 billion operations. The second budget is data. We will have about 10,000 tokens of clean text, so the model passes over it 11 times, and a model with many more parameters than that would memorise entries instead of learning the pattern. Every size in the pipeline is fixed in two lines:

```python
CONTEXT, D_MODEL, D_HIDDEN = 24, 24, 48      # tokens the model sees; width; feed-forward width
N_MERGES, STEPS, BATCH = 64, 300, 16         # tokeniser size; training steps; windows per step
```

## The corpus: collect, clean, deduplicate

Collected text is never clean (lesson 60). So that there is something to clean, the file spoils its own corpus: to 420 entries it adds 70 reposts of six "viral" entries, 20 entries repeated in capitals with odd spacing, and 20 lines of junk (table markup, an advert, rows of digits, fragments).

```python
        text = " ".join(line.lower().split())             # one case, single spaces
        wordy = sum(ch.isalpha() or ch == " " for ch in text)
        if len(text.split()) < 4 or wordy < 0.9 * len(text):
            n_junk += 1                                   # too short, or mostly symbols and digits
        elif text in seen:
            n_dup += 1                                    # an exact copy AFTER normalising
```

The order matters. The capitalised copies only become exact duplicates once case and spacing are normalised, so normalising has to come first.

```text
1-2. Corpus: 530 raw lines -> 20 junk and 91 duplicates removed -> 419 documents
     e.g. 'the radio is with fay . the sled is with dee . the kite is at northcamp .'
```

The 91 are the 70 reposts, the 20 respaced copies, and one entry the generator happened to write twice. A real pipeline adds what lessons 60 and 61 covered and this one skips: near-duplicate detection, language identification, a quality score, and care with personal data.

## The tokeniser

The tokeniser is lesson 59's byte-pair encoding: count neighbouring pairs, merge the most frequent, repeat. It runs on a table of word counts instead of the whole text, which is the pre-splitting that lesson 59 listed among the things production tokenisers add: a word keeps its leading space, and no merge crosses a word boundary. To keep the browser model's tables small, the starting alphabet is the 26 characters that occur in the cleaned corpus instead of all 256 byte values. That is safe only because we control the text; the PyTorch file starts from bytes.

```text
3.   Tokeniser: 91 tokens (26 characters + 64 merges + end-of-text)
      the| s|to|ve| is| at| southcamp| .   round trip exact: True
```

Frequent words have become single tokens. Rarer ones, such as `stove`, are spelled in pieces, which the model will have to learn to put together. How many merges to allow is a budget decision like any other, and exercise 3 measures what it does downstream. The one special token, end-of-text, is added after training and never produced by encoding text.

## Batches and a held-out split

Lesson 62's arrangement: every document is encoded, an end-of-text token is put after each, and all of them are joined into one stream. A training example is a random window of 24 tokens, and its target is the same window moved one step.

```python
n_held = len(docs) // 10                                  # whole documents, never seen in training
held = np.array([t for d in docs[:n_held] for t in encode(d) + [EOT]])
train = np.array([t for d in docs[n_held:] for t in encode(d) + [EOT]])
```

```text
4.   Tokens: 10183 for training, 1095 held out (41 whole documents)
```

The split is by whole documents, and it is made after deduplication. Made before, a repost of a training entry can land in the held-out set, and the held-out loss then partly measures memory. Exercise 4 shows how much that flatters the number.

## Two reference points before any training

A loss means nothing alone. Lesson 70 gave the first reference: a model that knows nothing guesses uniformly and scores `log(vocabulary size)`. The second is the bigram model of lesson 39, a table of counts of which token follows which.

```text
5.   Reference points on held-out text: uniform log(91) = 4.51, bigram = 1.30
```

These two numbers tell you how to read everything that follows. A first loss far from 4.51 means a fault in the initialisation or the loss. A final loss near 1.30 means the model has learned which token follows which and is ignoring the rest of its context: the attention is doing nothing. Only a loss clearly below 1.30 shows that the transformer is earning its cost. There is also a floor above zero, because nobody can predict which item the next sentence will be about. From the generator's own probabilities it is about 0.5 here.

## The model

The browser model is lesson 40's with a feed-forward layer added: token and position embeddings, one attention head with a causal mask, a ReLU feed-forward layer, a residual connection around each, and a projection to logits. It has 8,976 parameters.

```python
    X = p["tok"][x] + p["pos"][:t]                        # token + position embeddings
    Q, K, Vv = X @ p["Wq"], X @ p["Wk"], X @ p["Wv"]
    A = softmax(Q @ T_(K) / np.sqrt(D_MODEL) + MASK[:t, :t])   # attention weights
    H = X + A @ Vv                                        # residual around attention
    R = np.maximum(H @ p["W1"], 0)                        # feed-forward, ReLU
    Z = H + R @ p["W2"]                                   # residual around feed-forward
```

The backward pass is written by hand in `loss_and_grads`, and while this lesson was being written it was checked against numerical gradients, the way lesson 40 did. Be clear about what this is: one block, one head, a learned position table, no normalisation. It is the original design in miniature, not the block of lesson 63.

## The training loop

The loop is lesson 68's: AdamW, a linear warmup over 30 steps to a peak learning rate of 0.03, cosine decay to 5% of the peak, and clipping of the global gradient norm at 0.5.

```python
    norm = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
    scale = min(1.0, CLIP / norm)                         # clip by global norm (lesson 68)
    for k in params:
        g = grads[k] * scale
        m[k] = 0.9 * m[k] + 0.1 * g
        v[k] = 0.99 * v[k] + 0.01 * g ** 2
        update = (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.99 ** step)) + 1e-8)
        params[k] -= lr * (update + DECAY * params[k])    # AdamW: decay applied apart from the gradient
```

```text
7.   step     lr   train loss   held-out loss   gradient norm
        1  0.0010     4.51          4.50            0.21
       25  0.0250     2.05          1.80            0.87
       50  0.0296     1.09          1.01            1.03
      100  0.0255     0.70          0.71            0.40
      150  0.0182     0.60          0.68            0.28
      200  0.0101     0.61          0.62            0.22
      250  0.0038     0.57          0.59            0.30
      300  0.0015     0.57          0.59            0.31
```

Read it as lesson 70 taught. The first row matches uniform guessing, so the model starts where it should. By step 50 the held-out loss is under the bigram's 1.30 and still falling, so attention is being used. Training and held-out loss move together, so 11 passes have not caused overfitting. The gradient norm is above 0.5 around steps 25 to 50, where clipping was shortening the steps, and below it afterwards. Your numbers may differ slightly in the last digit.

At each evaluation the loop keeps a copy of the weights if the held-out loss is the best so far. That copy is the **checkpoint**. In a browser it lives in memory, because there are no files. A real checkpoint is a file holding the weights, the optimiser's state, the step and the position in the data (lesson 68), so that a run can resume exactly.

## Evaluating the base model: the number, then the samples

```text
8.   Checkpoint from step 300: held-out loss 0.59, perplexity 1.80   (uniform 91, bigram 3.66)
     sample: the map is with ben . the stove is with eve . the stove is with eve .
     sample: the axe is with ana . the kite is with eve . ana walked to northcamp .
     sample: the lamp ? asked ana . the boat is with cal . the flag is at northcamp .
     facts stated in 40 samples: 97 right, 0 wrong
```

Perplexity is `exp(loss)` (lesson 70): on average the model is as unsure as someone choosing among 1.8 tokens, where the bigram model chooses among 3.7. The loss of 0.59 is close to the floor of about 0.5, but not on it.

Then the samples, drawn at temperature 0.7 starting from an end-of-text token. Because we wrote the world, the file can mark every fact a sample states: 97 of 97 are right. Now read the third sample. `the lamp ? asked ana .` is not a sentence of the logbook, and the fact counter never noticed, because it only counts sentences of the form it expects. A metric measures what you thought to measure. Reading the output finds the rest, which is why lesson 70 insisted on both.

## The real small version, in PyTorch

`train_small_language_model_pytorch.py` is the same pipeline with the real parts: a larger world (24 items, 8 people, 6 places, more sentence kinds), byte-pair encoding over bytes, and a three-block decoder-only transformer with pre-normalisation, RMS normalisation, rotary positions, a gated feed-forward layer, no biases and tied embeddings (lessons 63 and 64). It trains with AdamW, warmup, cosine decay and clipping, evaluates every 200 steps, writes a checkpoint file whenever the held-out loss improves, and samples with temperature and top-k. It needs PyTorch, so it does not run in the browser. This is what it printed on a four-core CPU in about a minute:

| Quantity | Result |
|---|---|
| Cleaning | 7,400 raw lines, 200 junk and 1,223 duplicates removed, 5,977 documents |
| Vocabulary | 377 tokens: 256 bytes, 120 merges, end-of-text |
| Tokens | 163,606 for training, 8,237 held out |
| Model | 3 blocks, width 96, 4 heads, context 64: 368,640 parameters |
| Tokens read in training | 2,457,600 (15 passes) |
| Reference points | uniform 5.93, bigram 1.51 |
| Held-out loss at steps 0, 200, 600, 1,200 | 5.94, 0.89, 0.83, 0.83 |
| Perplexity | 2.28 (bigram 4.55) |
| Facts stated in 100 samples | 167 right, 0 wrong |

Three things in that run are worth a sentence each. The byte tokeniser encoded `zoë brought 12 ropes`, none of which it had seen, by falling back to smaller pieces and single bytes, and decoded it exactly. At every logged step the gradient norm was between 0.19 and 0.29, under the limit of 1.0, so clipping never acted: it is insurance, and most of the time insurance does nothing. And the loss stopped at 0.83 by step 600, because this generator's floor is about 0.8: once the facts are learned, what remains is chance.

## Common mistakes, and how to know it is working

*   **Splitting before deduplicating.** Copies cross the split and the held-out loss flatters the model.
*   **Changing the tokeniser after training.** The model's weights are tied to the ids (lesson 59). Retrain the tokeniser and the model must be retrained too.
*   **Comparing per-token losses across tokenisers.** Bigger tokens are harder to predict and there are fewer of them. Compare loss per character or per byte.
*   **Reading only the loss.** A loss near the bigram's, or samples nobody looked at, hide a model that learned little.

It is working when the checks pass in order: the cleaning counts add up; the tokeniser's round trip is exact; a decoded batch shows the target as the input moved one step; the first loss is near `log(vocabulary size)`; the held-out loss falls well below the bigram's and stays close to the training loss; and the samples read like the corpus.

When not to do this at all: in practice, almost always. If a pretrained model exists for your language and task, adapting it (lesson 42) or prompting it will beat anything you can train from nothing on a small budget. Training from scratch is for learning how it works, for data that is not ordinary text, and for cases with strict limits on size or on where the data may come from.

## What a large lab does differently, and where this leads

| Stage (lessons) | Our small version | At a large lab |
|---|---|---|
| Purpose and budget (66) | One logbook; thousands of parameters; seconds | A general model; size and data chosen from scaling forecasts and the compute available; billions of parameters or more |
| Corpus (60, 61) | Generated text; three rules | Web, licensed and public text and code; near-duplicate removal, quality and safety filters, legal review, documentation |
| Tokeniser (59) | 64 or 120 merges | Tens of thousands of tokens or more, trained on a sample, then fixed for the model's life |
| Batches (62) | Random windows from an array in memory | Sharded files, streaming loaders, shuffling that never holds the corpus in memory, resumable positions |
| Model (63 to 65) | One to three blocks | The same block, dozens of times, thousands wide, with long contexts |
| Training (67 to 69) | One process, 300 to 1,200 steps | Many accelerators for weeks, mixed precision, failures expected, frequent checkpoints |
| Watching (70) | Eight printed rows | Live curves for loss, gradient norm and per-layer statistics, with people on call |
| Evaluation (70, 91) | Held-out loss, 40 samples, a fact count | Held-out loss, large benchmark suites, contamination checks, people reading output |

No row of that table contains an idea you have not built. What changes is the scale, and the engineering that the scale demands.

Our explorer now holds a base model that writes the logbook's language and knows its facts. Ask it `where is the stove ?` and it will carry on writing the logbook, because continuing text is all it was trained to do. Lesson 100, the last of the course, teaches it to answer: a chat template, instruction tuning, a behaviour specification with an evaluation suite built from it, a serving loop, a model card and a release checklist.

---

*"The summit is not a new mountain; it is every earlier day's climb, taken in the right order."*

**End of Lesson 99**

---
