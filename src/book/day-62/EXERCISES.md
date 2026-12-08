These exercises practise reading a training run through its data loader: diagnosing a loss curve from the way data was shuffled, working out what a slow loader costs, and building an epoch loader that can stop and resume exactly.

## Exercise 1: The loss curve with a heartbeat

A team pretrains a model on a web corpus stored as 400 shard files of 128,000 examples each, written in the order the pages were crawled. The loader reads the shards in a random order through a shuffle buffer of 1,000 examples, with a batch size of 32. The training loss falls overall, but with a regular wave on top: it dips and jumps back up roughly every 4,000 steps. The validation loss is worse than the training loss suggests. Explain the wave, including its period, and give two fixes in order of preference.

<details>
<summary>Show answer</summary>

Start with the period. One shard holds 128,000 examples, and at 32 examples per step that is `128000 / 32 = 4000` steps. The wave has the length of one shard, which is the clue.

The shards were written in crawl order, so each one holds a narrow slice of the web: a few large sites, one topic, perhaps one language. The shuffle buffer holds 1,000 examples, less than 1% of a shard. The lesson's measurement showed that a buffer mixes only over a distance about equal to its own size, so this buffer reorders examples within a small neighbourhood and does nothing to mix one shard with another. For 4,000 steps the model sees only one slice. It adapts to that slice and the training loss dips. Then the next shard begins, with different content, and the loss jumps back up. Shuffling the shard order changes which slice comes next and nothing else.

The damage is more than cosmetic. Each batch is a biased sample, so the model is repeatedly pulled towards the current slice and partly forgets the previous ones. The training loss, measured on the slice it has just adapted to, flatters the model. The validation set is a fair mixture, so it shows the true and worse state.

Fixes, best first:

1.  **Shuffle once, when writing the shards.** Rewrite the corpus so that every example is assigned to a shard at random. Each shard is then a fair sample of the whole corpus, and a small buffer with a random shard order is enough. It is a one-off job on disk and removes the problem at its source.
2.  **Interleave many shards at read time.** Open, say, 50 shards at once and draw from them in turn, with the buffer after that. Every batch then mixes 50 slices. This needs no rewriting but more open files and more care when resuming.

Simply enlarging the buffer is the weakest option: to mix across shards it would have to hold several shards, hundreds of thousands of examples, in memory. Whichever fix is used, the check is the same as in the lesson: count the distinct shards (or sources) per batch, and watch the wave disappear.

</details>

## Exercise 2: The accelerator that waits

A training run should process 10 billion tokens. Timed on its own, the model's training step can process 250,000 tokens per second. In the real run, the measured speed is 90,000 tokens per second and the accelerator's utilisation hovers near 36%. The loader runs in a single process and, for each batch, reads raw text from disk and tokenises it. The team's proposal is to rent a faster accelerator. (a) What is limiting the run, and how do you confirm it? (b) How long will the run take as it is, and how long if the limit is removed? (c) What would you change, and what would the faster accelerator achieve?

<details>
<summary>Show answer</summary>

**(a)** The loader. Training runs at the lower of two rates: what the loader can supply and what the model can consume. The model can consume 250,000 tokens per second and is receiving 90,000, and `90000 / 250000 = 0.36` matches the measured utilisation: the accelerator is idle almost two thirds of the time, waiting for batches. To confirm, time the loader alone, with the model step removed. If it produces about 90,000 tokens per second by itself, it is the limit.

**(b)** As it is: `10,000,000,000 / 90,000` is about 111,000 seconds, or about 31 hours. With the loader out of the way, the model's own rate applies: `10,000,000,000 / 250,000 = 40,000` seconds, about 11 hours. The slow loader is costing 20 hours of rented accelerator time per run.

**(c)** Change the loader, in this order:

1.  **Tokenise once, ahead of time**, and store the token ids as compact integer arrays. Tokenising inside the training loop repeats the same work on every pass and is almost certainly the largest cost here.
2.  **Read ids in slices from disk** instead of parsing text.
3.  **Run several loader processes**, each with its own shards and its own random seed, and **prefetch** a few batches so the model never waits.

Then measure again. The target is a loader that is comfortably faster than the model, say twice as fast when timed alone, so that ordinary variation never starves the model.

A faster accelerator would achieve nothing. The model would be able to consume tokens even faster, the loader would still deliver 90,000 per second, and utilisation would fall further. Money would be spent to make the idle part more expensive. Find the bottleneck before buying anything.

</details>

## Exercise 3: An epoch loader

Open the "Run it" tab and pick `exercise_3_epoch_loader.py` from the file list. It has a stream of 401 token ids in which, to make checking easy, each token's id is its position. The checks at the bottom report three faults in the loader: its windows overlap, so some tokens are used eight times and most never; the order is the same in every epoch; and the targets equal the inputs. Complete the three TODOs. You are done when, for both epochs, every input token is used exactly once, `y` is `x` shifted by one everywhere, and the first batch of epoch 0 differs from the first batch of epoch 1.

<details>
<summary>Show answer</summary>

```python
import numpy as np

# A stream of 401 token ids. To make checking easy, each token's id is its position.
stream = np.arange(401)
BLOCK, BATCH = 8, 5                  # context length, and windows per batch
N_INPUTS = len(stream) - 1           # the last token can only ever be a target


def epoch_order(seed, epoch):
    """The start position of every window, in this epoch's shuffled order.

    A pure function of (seed, epoch): the same two numbers always give the same order.
    """
    starts = np.arange(0, N_INPUTS - BLOCK + 1, BLOCK)     # 0, 8, 16, ... non-overlapping
    rng = np.random.default_rng([seed, epoch])              # a generator for this epoch only
    return rng.permutation(starts)


def epoch_batches(seed, epoch):
    """Yield (x, y) batches that together cover the whole stream exactly once."""
    order = epoch_order(seed, epoch)
    for i in range(0, len(order), BATCH):
        starts = order[i:i + BATCH]
        x = np.stack([stream[s:s + BLOCK] for s in starts])
        y = np.stack([stream[s + 1:s + BLOCK + 1] for s in starts])
        yield x, y


# --- Checks ------------------------------------------------------------------------------------
for epoch in (0, 1):
    times_used = np.zeros(N_INPUTS, dtype=int)
    shifted, n_batches = True, 0
    for x, y in epoch_batches(seed=0, epoch=epoch):
        np.add.at(times_used, x.ravel(), 1)                 # ids are positions, so this counts uses
        shifted = shifted and bool((y == x + 1).all())      # the next token's id is this id + 1
        n_batches += 1
    first_starts = next(epoch_batches(seed=0, epoch=epoch))[0][:, 0]
    print(f"epoch {epoch}: {n_batches} batches of shape {x.shape}")
    print(f"   every input token used exactly once: {bool((times_used == 1).all())}"
          f"   (min {times_used.min()}, max {times_used.max()})")
    print(f"   y is x shifted by one everywhere:    {shifted}")
    print(f"   windows in the first batch start at: {first_starts.tolist()}")

same = np.array_equal(epoch_order(0, 1), epoch_order(0, 1))
different = not np.array_equal(epoch_order(0, 0), epoch_order(0, 1))
print(f"\nSame seed and epoch give the same order: {same}.  Different epochs give different orders: {different}.")
```

```text
epoch 0: 10 batches of shape (5, 8)
   every input token used exactly once: True   (min 1, max 1)
   y is x shifted by one everywhere:    True
   windows in the first batch start at: [144, 184, 288, 32, 16]
epoch 1: 10 batches of shape (5, 8)
   every input token used exactly once: True   (min 1, max 1)
   y is x shifted by one everywhere:    True
   windows in the first batch start at: [72, 168, 248, 208, 328]

Same seed and epoch give the same order: True.  Different epochs give different orders: True.
```

The 400 input tokens are cut into 50 windows of 8, so 10 batches of 5 windows cover everything exactly once. Because the ids are positions, the check `y == x + 1` confirms the shift directly, and counting how often each id appears in `x` confirms the coverage. On real data you would run the same two checks with a decoded batch and a counter.

The detail that matters most for what follows is `np.random.default_rng([seed, epoch])`. The generator is created fresh for each epoch from two numbers, so the order of epoch 7 can be rebuilt at any time, on any machine, without having run epochs 0 to 6 first. A single generator carried from epoch to epoch would give a shuffle just as good and would have to be saved and restored.

</details>

## Exercise 4: A loader that resumes exactly

Open the "Run it" tab and pick `exercise_4_resumable_loader.py` from the file list. It wraps exercise 3's loader in an endless generator, `batches_from(seed, epoch, step)`, and simulates a crash after 13 steps of a 25-step run. The checkpoint is correct, `{'epoch': 1, 'step': 3}`, but the placeholder ignores it and starts again from the beginning, so the comparisons print False. Complete the TODO so that the generator starts at the given epoch and step. You are done when the resumed run is identical to the uninterrupted one in both tests, including the crash that falls exactly on an epoch boundary.

<details>
<summary>Show answer</summary>

```python
import numpy as np

stream = np.arange(401)              # as in exercise 3: each token's id is its position
BLOCK, BATCH = 8, 5
N_INPUTS = len(stream) - 1


def epoch_order(seed, epoch):
    """Exercise 3's shuffled window starts: a pure function of (seed, epoch)."""
    starts = np.arange(0, N_INPUTS - BLOCK + 1, BLOCK)
    return np.random.default_rng([seed, epoch]).permutation(starts)


def batches_from(seed, epoch=0, step=0):
    """An endless stream of (epoch, step, x, y), starting at the given epoch and step."""
    while True:
        order = epoch_order(seed, epoch)                    # rebuilt from two numbers, no saved state
        for i in range(step, len(order) // BATCH):          # skip the batches already used
            starts = order[i * BATCH:(i + 1) * BATCH]
            x = np.stack([stream[s:s + BLOCK] for s in starts])
            y = np.stack([stream[s + 1:s + BLOCK + 1] for s in starts])
            yield epoch, i, x, y
        epoch, step = epoch + 1, 0                          # next epoch starts from its first batch


def train(loader, n_steps):
    """Stand-in for a training loop. Returns what it consumed and the checkpoint to save."""
    log = []
    for _ in range(n_steps):
        epoch, step, x, y = next(loader)
        log.append((epoch, step, int(x[0, 0])))             # where the first window started
    checkpoint = {"epoch": epoch, "step": step + 1}         # the NEXT batch to read
    return log, checkpoint


SEED = 0
uninterrupted, _ = train(batches_from(SEED), 25)            # 2.5 epochs of 10 batches

first_part, checkpoint = train(batches_from(SEED), 13)      # ... and then the machine crashes
print(f"Crashed after 13 steps. Checkpoint: {checkpoint}")
second_part, _ = train(batches_from(SEED, checkpoint["epoch"], checkpoint["step"]), 12)
resumed = first_part + second_part

print("Steps 12 to 16 without a crash:", uninterrupted[11:16])
print("Steps 12 to 16 with a resume:  ", resumed[11:16])
print(f"All 25 steps identical: {resumed == uninterrupted}")

# The awkward case: a crash exactly at the end of an epoch.
first_part, checkpoint = train(batches_from(SEED), 20)
second_part, _ = train(batches_from(SEED, checkpoint["epoch"], checkpoint["step"]), 5)
print(f"Crash at an epoch boundary, checkpoint {checkpoint}: identical: {first_part + second_part == uninterrupted}")
```

```text
Crashed after 13 steps. Checkpoint: {'epoch': 1, 'step': 3}
Steps 12 to 16 without a crash: [(1, 1, 40), (1, 2, 376), (1, 3, 120), (1, 4, 304), (1, 5, 24)]
Steps 12 to 16 with a resume:   [(1, 1, 40), (1, 2, 376), (1, 3, 120), (1, 4, 304), (1, 5, 24)]
All 25 steps identical: True
Crash at an epoch boundary, checkpoint {'epoch': 1, 'step': 10}: identical: True
```

The whole state of this loader is two integers. That is possible only because of the design choice in exercise 3: the order of an epoch is rebuilt from `(seed, epoch)`, so nothing about the random generator has to be saved, and skipping to batch number `step` is a slice of an array, not a replay of everything before it.

Two details are easy to get wrong. The checkpoint must record the next batch to read (`step + 1`), not the one just used, or the resumed run repeats a batch. And `step` applies only to the first epoch after the resume, which is why it is reset to 0 at the bottom of the loop. The second test covers the edge case: a checkpoint of `{'epoch': 1, 'step': 10}` points one past the last batch of epoch 1, the inner loop runs zero times, and the generator moves on to epoch 2 as it should.

A production loader has the same shape with more parts: the checkpoint holds the epoch, the shard, the position within the shard, and either the contents of the shuffle buffer or a design in which the buffer can be rebuilt. The test is also the same one: stop a run on purpose, resume it, and compare the batches with a run that was never stopped.

</details>
