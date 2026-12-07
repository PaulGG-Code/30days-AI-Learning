"""
Lesson 60, Exercise 4: Choosing the bands and rows

Exercise 3 used 30 bands of 4 rows and missed a few pairs. Here you work out why, and
choose better. With `rows` numbers per band, one band matches with probability
similarity ** rows. A pair is a candidate if at least one of the `bands` matches.

The script runs as it is, but `chance_of_candidate` returns 0 and only one setting
is measured.
"""
from collections import defaultdict
from itertools import combinations

import numpy as np

# --- A synthetic collection: 300 documents and 60 edited copies ---------------------------------
rng = np.random.default_rng(0)
VOCAB = 2000
pool = rng.integers(0, VOCAB, (150, 6))                 # 150 stock sentences of 6 word ids each
docs = [pool[rng.choice(150, 10, replace=False)].ravel() for _ in range(300)]   # 10 sentences each
for n_changed in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15] * 6:  # 60 copies, lightly to heavily edited
    copy = docs[rng.integers(0, 300)].copy()
    copy[rng.choice(len(copy), n_changed, replace=False)] = rng.integers(0, VOCAB, n_changed)
    docs.append(copy)
N = len(docs)


def shingles(doc):
    """Every run of 3 consecutive words, packed into one integer."""
    return {int(a) * VOCAB * VOCAB + int(b) * VOCAB + int(c) for a, b, c in zip(doc, doc[1:], doc[2:])}


sets = [shingles(d) for d in docs]

# --- MinHash signatures, as in the lesson ----------------------------------------------------------
N_HASHES, PRIME = 120, 2147483647
hash_a = rng.integers(1, PRIME, N_HASHES, dtype=np.int64)
hash_b = rng.integers(0, PRIME, N_HASHES, dtype=np.int64)


def minhash(shingle_set):
    x = np.array(sorted(shingle_set), dtype=np.int64) % PRIME
    return ((hash_a[:, None] * x[None, :] + hash_b[:, None]) % PRIME).min(axis=1)


signatures = np.array([minhash(s) for s in sets])

# --- The truth, by brute force: the Jaccard similarity of every pair ---------------------------------
all_pairs = list(combinations(range(N), 2))
true_sim = {(i, j): len(sets[i] & sets[j]) / len(sets[i] | sets[j]) for i, j in all_pairs}
GROUPS = [("below 0.2", 0.0, 0.2), ("0.2 to 0.5", 0.2, 0.5), ("0.5 to 0.8", 0.5, 0.8), ("0.8 and up", 0.8, 1.01)]
group_pairs = [[p for p in all_pairs if low <= true_sim[p] < high] for _, low, high in GROUPS]
print(f"{N} documents, {len(all_pairs)} pairs. Pairs by true similarity: "
      + ", ".join(f"{name}: {len(g)}" for (name, _, _), g in zip(GROUPS, group_pairs)))


def candidate_pairs(signatures, bands, rows):
    """All pairs of documents whose signatures agree on every row of at least one band."""
    candidates = set()
    for band in range(bands):
        buckets = defaultdict(list)
        for doc_id, signature in enumerate(signatures):
            buckets[tuple(signature[band * rows:(band + 1) * rows])].append(doc_id)
        for members in buckets.values():
            candidates.update(combinations(members, 2))
    return candidates


def chance_of_candidate(similarity, bands, rows):
    """Theory: the probability that a pair with this true similarity becomes a candidate."""
    # TODO 1: replace the line below.
    #   chance that ONE band matches on all its rows:  similarity ** rows
    #   chance that a band does NOT match:             1 - that
    #   chance that NONE of the bands match:           (that) ** bands
    #   chance that at least one matches:              1 - that
    return 0.0


print("\nTheory: chance that a pair becomes a candidate, by its true similarity")
print("   bands x rows    0.1     0.3     0.5     0.7     0.9")
# TODO 2: add the settings (60, 2), (40, 3), (20, 6), (12, 10) and (6, 20).
#         Every one uses all 120 hashes: bands * rows = 120.
SETTINGS = [(30, 4)]
for bands, rows in SETTINGS:
    row = "   ".join(f"{chance_of_candidate(s, bands, rows):5.3f}" for s in (0.1, 0.3, 0.5, 0.7, 0.9))
    print(f"   {bands:>4} x {rows:<4}   {row}")

print("\nMeasured: share of pairs in each group that became candidates")
print("   bands x rows   candidates   " + "   ".join(name for name, _, _ in GROUPS))
for bands, rows in SETTINGS:
    candidates = candidate_pairs(signatures, bands, rows)
    shares = [sum(p in candidates for p in g) / len(g) for g in group_pairs]
    print(f"   {bands:>4} x {rows:<4}    {len(candidates):>7}      " + "      ".join(f"{s:6.1%}" for s in shares))
