"""
Lesson 62, Exercise 3: An epoch loader

The lesson's `get_batch` picks random windows, so some tokens are used several times
and some never. Here you write a loader that works in epochs: every token is used as
input exactly once per epoch, in a different shuffled order each epoch, and that
order depends only on two numbers, the seed and the epoch.

The script runs as it is and its checks report what is wrong: the windows overlap,
they are not shuffled, and the targets are not shifted.
"""
import numpy as np

# A stream of 401 token ids. To make checking easy, each token's id is its position.
stream = np.arange(401)
BLOCK, BATCH = 8, 5                  # context length, and windows per batch
N_INPUTS = len(stream) - 1           # the last token can only ever be a target


def epoch_order(seed, epoch):
    """The start position of every window, in this epoch's shuffled order.

    A pure function of (seed, epoch): the same two numbers always give the same order.
    """
    # TODO 1: make the windows non-overlapping. The starts should be 0, 8, 16, ... and the
    #         last window must still fit inside the first N_INPUTS tokens.
    starts = np.arange(0, 50)                               # placeholder: 50 overlapping windows
    # TODO 2: shuffle the starts with a generator made for this epoch only:
    #         np.random.default_rng([seed, epoch]) and its .permutation method.
    return starts


def epoch_batches(seed, epoch):
    """Yield (x, y) batches that together cover the whole stream exactly once."""
    order = epoch_order(seed, epoch)
    for i in range(0, len(order), BATCH):
        starts = order[i:i + BATCH]
        x = np.stack([stream[s:s + BLOCK] for s in starts])
        # TODO 3: y must be the same windows moved one token to the right.
        y = x.copy()                                        # placeholder: the targets equal the inputs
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
