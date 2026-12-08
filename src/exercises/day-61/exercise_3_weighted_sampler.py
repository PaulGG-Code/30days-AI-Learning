"""
Lesson 61, Exercise 3: A sampler that mixes sources by weight

Three sources of very different sizes feed one training run. Each draw first picks a
source at random, then takes that source's next document (starting again from the top
when the source runs out). The weights are proportional to size ** alpha:
alpha = 1 means "in proportion to size", alpha = 0 means "every source equally".

The script runs as it is, but `mixture_weights` ignores alpha and the sampler ignores
the weights, so every row of the table is the same.
"""
import numpy as np

# --- Three sources of very different sizes. A "document" here is just a label. -------------------
SOURCES = {
    "prose": [f"prose-{i}" for i in range(400)],
    "code": [f"code-{i}" for i in range(60)],
    "dialogue": [f"dialogue-{i}" for i in range(20)],
}
names = list(SOURCES)
sizes = np.array([len(SOURCES[n]) for n in names], dtype=float)
N_DRAWS = 960                      # the training run reads 960 documents: twice the collection


def mixture_weights(sizes, alpha):
    """Sampling probability of each source: proportional to size ** alpha."""
    # TODO 1: replace the line below. Raise the sizes to the power alpha, then divide
    #         by the total so that the weights add up to 1.
    return np.ones(len(sizes)) / len(sizes)


def run_mixture(alpha, seed=0):
    """Draw N_DRAWS documents. Returns (share of draws per source, passes over each source)."""
    rng = np.random.default_rng(seed)
    weights = mixture_weights(sizes, alpha)
    cursor = [0] * len(names)                       # how many documents taken from each source
    stream = []
    for _ in range(N_DRAWS):
        # TODO 2: pick the source with probability `weights` (rng.choice takes p=...).
        s = rng.choice(len(names))                  # placeholder: every source equally likely
        docs = SOURCES[names[s]]
        stream.append(docs[cursor[s] % len(docs)])  # 2. take its next document, wrapping around
        cursor[s] += 1
    taken = np.array(cursor, dtype=float)
    return taken / N_DRAWS, taken / sizes, stream


print(f"Sources: " + ", ".join(f"{n} {int(s)}" for n, s in zip(names, sizes)) + f". Training run: {N_DRAWS} draws.\n")
print("   alpha    share of the run (prose / code / dialogue)    passes (prose / code / dialogue)")
best = None
for alpha in (1.0, 0.75, 0.5, 0.25, 0.0):
    share, passes, stream = run_mixture(alpha)
    print(f"   {alpha:<5}       {share[0]:>5.1%} / {share[1]:>5.1%} / {share[2]:>5.1%}"
          f"                    {passes[0]:>4.1f} / {passes[1]:>4.1f} / {passes[2]:>4.1f}")
    if passes.max() <= 6:
        best = (alpha, share, passes)               # the last one that passes = the smallest alpha

if best is None:
    print("\nNo alpha keeps every source under 6 passes (expected until the TODOs are done).")
else:
    alpha, share, passes = best
    print(f"\nSmallest alpha that reads no source more than 6 times: {alpha}")
    print(f"   dialogue is {share[2]:.1%} of the run instead of {sizes[2] / sizes.sum():.1%}, and is read {passes[2]:.1f} times.")
    print("First 8 documents of that run:", run_mixture(alpha)[2][:8])
