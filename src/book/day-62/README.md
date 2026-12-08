
# Lesson 62: Feeding the model: batching, shuffling and data loaders that scale

## The mill must never wait

In the harbour town, our explorer watches the miller at work and notices where the skill lies. The stones do the grinding. The miller's whole attention is on the feed: grain arriving steadily, well mixed, never running dry, and if the wheel stops in the night, starting again from the same sack.

The last three lessons made tokens (Lesson 59), a clean corpus (Lesson 60) and a corpus worth learning from (Lesson 61). This lesson delivers it to the model. The component that does this is the **data loader**: the code that turns stored token ids into the batches a training loop consumes. Lesson 41 wrote one in six lines, `get_batch`, for a text that fitted in memory. Here we take that function apart, then deal with everything it assumed: examples of different lengths, data too large to hold, a machine that crashes, and a model that must never be kept waiting. The worked example throughout is a toy corpus of eight sentences about a mill.

## One long stream: packing documents with end-of-text

After tokenisation a corpus is a collection of documents, each a list of ids. For pretraining, the standard arrangement is to join them all into one long sequence, with a special **end-of-text** token (Lesson 59) after each document.

```python
stream = np.array([t for doc in DOCS for t in encode(doc) + [EOT]])
```

```text
8 documents -> one stream of 97 token ids (vocabulary 55).
Start of the stream: the miller opens the sluice and the wheel begins to turn [EOT] grain goes
```

Our toy uses a word-level tokeniser as a stand-in for BPE; the model only ever sees ids, so nothing below depends on that. The end-of-text token does two jobs. It tells the model that what came before is unrelated to what follows. And because the model is trained to predict it, the model learns when a document is complete, which is how a trained model knows to stop generating.

This arrangement is called **packing**. Its virtue is that no position is wasted: every slot in every batch holds a real token. At scale the stream is not a Python list. The corpus is tokenised once, ahead of time, and the ids are written to disk as plain arrays of integers, which the loader reads in slices without loading the whole file.

## Windows and the shift by one

The model reads a fixed number of tokens at a time, its **context window** (Lesson 15), here 8. A training example is a window of the stream, and the target is the same window moved one token along:

```python
def get_batch(rng, batch_size):
    """Random windows, as in Lesson 41. y[t] is the token that follows x[t]."""
    starts = rng.integers(0, len(stream) - BLOCK, batch_size)
    x = np.stack([stream[s:s + BLOCK] for s in starts])
    y = np.stack([stream[s + 1:s + BLOCK + 1] for s in starts])
    return x, y
```

```text
A batch is two arrays of shape (4, 8). Its first window:
   x: apprentice sweeps the floor and counts the sacks
   y: sweeps the floor and counts the sacks [EOT]
```

Read `x` and `y` against each other. At every position, `y` holds the token that comes next in `x`: after "apprentice" comes "sweeps", after "sacks" comes end-of-text. Because of the causal mask (Lesson 40), one window is eight training examples at once, each predicting from a longer prefix. A **batch** stacks several windows into two arrays of shape `(batch_size, BLOCK)`, and that pair of arrays is all a training step receives.

A window can start anywhere, so most windows begin in the middle of one document and many run across an end-of-text token into the next. That is intended. The model has to cope with partial context, and the boundary token tells it where the subject changes.

## Random windows or epochs

`get_batch` picks window positions at random, every step, forever. The alternative is the **epoch**: cut the stream into non-overlapping windows, shuffle their order, and go through all of them once before starting again.

```text
After 12 windows: random sampling has used 80% of the tokens as input,
one epoch of non-overlapping windows 100%.
```

After the same number of windows, random sampling had used 80% of the tokens and the epoch had used all of them. On a long stream the gap is wider: random sampling tends to cover about 63% in the time an epoch covers 100%, and shows some tokens several times.

Random windows are simple and need no bookkeeping, which is why small projects use them. Large pretraining runs want every token of an expensive corpus used, and each used about once, so they work in epochs, often a single pass or less. If you do make several passes, a common refinement is to shift where the windows are cut on each pass, so the model does not always see the same boundaries.

## Padding, masks and bucketing

Packing suits pretraining, where the text is one undifferentiated stream. It does not suit data made of separate examples that must stay whole: a question with its answer, a conversation, a document with its summary. Those have different lengths, and a batch must be a rectangle.

The fix is **padding**: extend every example in the batch to the length of the longest by appending a filler token, and build an **attention mask**, an array of the same shape holding 1 for real tokens and 0 for padding.

```python
def pad_batch(examples):
    """Examples of different lengths -> one rectangular array, plus a mask (1 = real token)."""
    longest = max(len(e) for e in examples)
    ids = np.full((len(examples), longest), PAD)
    mask = np.zeros((len(examples), longest), dtype=int)
    for row, e in enumerate(examples):
        ids[row, :len(e)] = e
        mask[row, :len(e)] = 1
    return ids, mask
```

```text
Three examples of different lengths, padded into one batch:
   ids   1 20 30  2 26 48 46 42  0  0  0    mask 1 1 1 1 1 1 1 1 0 0 0
   ids  46 30 34 46 39  3 46 52  7 48 50    mask 1 1 1 1 1 1 1 1 1 1 1
   ids  46  4 45 46 16  3 12 46 38  0  0    mask 1 1 1 1 1 1 1 1 1 0 0
```

The mask is used in two places. Attention uses it so that no real token attends to padding. The loss uses it so that predictions at padded positions are not counted: `loss = (per_token_loss * mask).sum() / mask.sum()`. Forget the second and the model is rewarded for predicting filler, which is easy, and the loss looks better than it is.

Padding is computed and then thrown away, so it is pure waste, and with real length distributions the waste is large. A few long examples force everything batched with them to be padded to their length:

```text
3,200 examples, lengths from 4 to 384 tokens (median 32), batches of 16:
   random batches:        70% of all positions are padding
   bucketed by length:    9% of all positions are padding
```

**Bucketing** groups examples of similar length into the same batch. Our version sorts chunks of 800 examples by length and cuts each chunk into batches. Padding falls from 70% of all positions to 9%. Two cautions. Sort within chunks, not across the whole dataset, and shuffle the order of the finished batches, or training will proceed from the shortest examples to the longest. And a batch of short examples now holds far fewer tokens than a batch of long ones, so many loaders fill each batch up to a budget of tokens instead of a fixed number of examples.

## Shuffling what does not fit in memory

Gradient descent with small batches (Lesson 36) assumes each batch is a fair random sample of the data. Stored data is nothing like that: it sits in the order it was collected, one website after another, one source after another. Train on it in order and each stretch of steps pulls the model towards whatever it is reading now, away from what it read an hour ago.

With a small dataset the cure is one line: shuffle a list of indices. A large corpus does not fit in memory and is stored as **shards**: many files, each holding a slice of the data. There is then no cheap way to jump to a random example. The standard answer has two parts. Read the shards in a random order. And pass the examples through a **shuffle buffer**: hold a fixed number of examples in memory, emit one chosen at random, and put the next incoming example in its place.

```python
    buffer, out = [], []
    for example in incoming:
        if len(buffer) < buffer_size:
            buffer.append(example)                   # still filling
            continue
        slot = rng.integers(buffer_size)
        out.append(buffer[slot])                     # emit one at random...
        buffer[slot] = example                       # ...and put the newcomer in its place
    out.extend(rng.permutation(buffer))              # the input has ended: empty the buffer
```

The simulation has 10,000 examples in 20 shards of 500, each shard from a different source. To measure how mixed the output is, cut it into batches of 50 and count how many different shards each batch draws from:

```text
How well mixed is the stream? 10,000 examples in 20 shards, batches of 50:
   buffer size   distinct shards per batch   largest share of one shard
          1              1.0                      100%
         50              1.4                       93%
        500              4.6                       54%
       2000             10.8                       24%
      10000             18.6                       12%
```

A perfect shuffle would give about 18.5 distinct shards per batch (not 20, because 50 random draws usually miss one or two). A buffer of 50 does almost nothing: batches are still 93% one shard. A buffer the size of a whole shard gives under 5. Only a buffer the size of the entire dataset reaches the ideal, and that is the thing we could not afford. The example's figure shows the same result as a picture: with a small buffer the output follows the stored order in a thin band, and the band is as wide as the buffer.

The rule to take away is that **a shuffle buffer mixes only over a distance about equal to its own size**. So the real work is done earlier. Shuffle the whole corpus once, offline, when the shards are written, so that every shard is already a random sample of everything. That is a slow job on disk that happens once. After it, a random shard order and a modest buffer are enough. Loaders also read several shards at the same time and interleave them, which widens the mixing at no cost in memory.

## Streaming

A corpus of this size is often not on the training machine at all. **Streaming** means reading shards from remote storage as they are needed and discarding them afterwards, so that training can start at once and the disk never has to hold everything.

It changes what the loader can promise. There is no "example number 5,000,000" to jump to, only a sequence that arrives in order. The total length may not be known in advance. Shuffling is limited to what shard order and a buffer can do, which is another reason to shuffle at writing time. And picking up after an interruption needs care.

## Stopping and resuming

Long training runs are interrupted: machines fail, jobs are moved. Lesson 41 saved the model's weights at checkpoints. To continue as if nothing had happened, the checkpoint must also record where the data loader was. For our random-window loader that is the step number and the internal state of the random generator:

```python
checkpoint = {"step": 3, "rng_state": rng.bit_generator.state}   # saved next to the model's weights
# ... the machine crashes; a new process starts and loads the checkpoint ...
rng = np.random.default_rng()
rng.bit_generator.state = checkpoint["rng_state"]
```

```text
Six steps without a crash:       [[36, 15], [0, 3], [5, 46], [46, 11], [39, 46], [0, 46]]
Crash after 3, state restored:   [[36, 15], [0, 3], [5, 46], [46, 11], [39, 46], [0, 46]] -> identical: True
Crash after 3, seed reused:      [[36, 15], [0, 3], [5, 46], [36, 15], [0, 3], [5, 46]] -> identical: False
```

Each pair of numbers is the first token of the two windows in a batch. With the state restored, steps four to six are exactly what they would have been. The third line is the common mistake: starting the generator again from the original seed replays steps one to three. The model trains on the same data twice and never sees what should have come next, and nothing in the logs says so.

A real loader has more state: which shard it was reading, how far into it, and the contents of the shuffle buffer. Saving all of it is fiddly, so a good design makes the order a pure function of a seed and an epoch number. Then the whole state is "epoch 2, step 41,300", and the loader can rebuild its position from those. Some pipelines settle for an approximate resume, restarting at the next shard and accepting that a little data is skipped or repeated. That can be a reasonable decision. It should not be an accident.

## Throughput: the loader must not be the bottleneck

The speed of training is measured in **tokens per second**: `batch_size * context_length * steps_per_second`. The model, on its accelerator (a GPU or similar chip), can consume tokens at some rate. The loader, usually on ordinary processor cores, can supply them at some rate. Training runs at the lower of the two, so if the loader is slower, the most expensive hardware in the building sits partly idle: roughly `utilisation = loader_rate / model_rate`.

The remedies are all ways of doing less work per batch at training time:

*   **Tokenise ahead of time.** Running the tokeniser inside the training loop is the classic bottleneck. Store ids, not text.
*   **Store ids compactly**, as arrays of small integers that can be read in slices straight from disk.
*   **Use several loader processes** working in parallel, each with its own shards and its own random seed.
*   **Prefetch**: keep a short queue of finished batches ready, so that the model never waits for one to be built.

To find out whether the loader is the limit, time the loop with the model step removed. The loader alone should be several times faster than the full training step. If it is not, a faster model would not train faster.

## Common mistakes, and how to know it is working

*   **An off-by-one in the targets.** If `y` equals `x`, or is shifted the wrong way, the model learns to copy its input. The sign is a loss that falls to nearly zero almost at once.
*   **Counting the loss on padding.** The loss looks excellent and the model is not.
*   **Too little shuffling.** The training loss rises and falls in a pattern that lines up with shard boundaries.
*   **Several loader processes with the same seed or the same shards.** They deliver identical batches, and the model sees a fraction of the data several times over.
*   **Resuming with the original seed.** As shown above.

You know the loader is working when you decode a batch and read it: `y` is `x` moved one step, end-of-text sits between documents, padding is masked. Count that every example appears exactly once in an epoch. Check that the sources within each batch look like the mixture you chose in Lesson 61. Stop a run on purpose, resume it, and compare the next batches with an uninterrupted run. And measure the loader's speed alone.

Our toy differs from a production loader in scale and machinery, not in logic: there, the ids live in thousands of shard files, many processes read them in parallel, and the checks above are automated. When not to build any of this: if the dataset fits in memory, a shuffled list of indices is correct, simple and fast, and shards and buffers only add places for mistakes.

## Where this leads

The grain is tokenised, cleaned, sorted and arriving at the stones in a steady, well-mixed stream. This stage is complete. Lesson 63 turns to the stones themselves: the modern transformer block, and what has changed in it since the original design that Lesson 40 built.

---

*"A model can only learn from what reaches it, in the order it arrives."*

**End of Lesson 62**

---
