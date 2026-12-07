"""
Lesson 62, Exercise 4: A loader that resumes exactly

Exercise 3 made the order of an epoch a pure function of (seed, epoch). That makes
resuming simple: the whole state of the loader is two numbers, the epoch and the
step inside it. Here you make `batches_from` honour them.

The script runs as it is, but a resumed run starts again from the beginning, so the
comparisons print False.
"""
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
    # TODO: this placeholder ignores `epoch` and `step` and always starts from the very
    #       beginning. Delete the next line, and make the inner loop start at batch
    #       number `step` instead of 0 (only in the first epoch it reads: look at how
    #       `step` is reset at the bottom of the while loop).
    epoch, step = 0, 0
    while True:
        order = epoch_order(seed, epoch)                    # rebuilt from two numbers, no saved state
        for i in range(0, len(order) // BATCH):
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
