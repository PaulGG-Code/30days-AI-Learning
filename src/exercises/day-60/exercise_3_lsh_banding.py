"""
Lesson 60, Exercise 3: Locality-sensitive hashing (LSH), so that not every pair is compared

The lesson compared every MinHash signature with every other. With N documents that
is N * (N - 1) / 2 comparisons: fine for 22 documents, hopeless for a billion.

LSH banding: cut each signature into BANDS pieces of ROWS numbers. Two documents
become a "candidate pair" if they agree on EVERY number of at least one band.
Similar documents almost always do; unrelated documents almost never do.

The script runs as it is, but `candidate_pairs` is a placeholder that returns every
pair, so nothing is saved yet.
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

# --- The truth, by brute force (only possible because the collection is small) ------------------------
all_pairs = list(combinations(range(N), 2))
true_dups = {(i, j) for i, j in all_pairs if len(sets[i] & sets[j]) / len(sets[i] | sets[j]) >= 0.5}
print(f"{N} documents, {len(all_pairs)} possible pairs, {len(true_dups)} of them with true Jaccard >= 0.5")


# --- LSH banding -----------------------------------------------------------------------------------------
def candidate_pairs(signatures, bands, rows):
    """All pairs of documents whose signatures agree on every row of at least one band."""
    # TODO: replace the line below.
    #   For each band (band number 0, 1, ... bands - 1):
    #     - make an empty dict of buckets: defaultdict(list)
    #     - for every document, take its slice signature[band * rows:(band + 1) * rows],
    #       turn it into a tuple (so it can be a dict key) and append the document's
    #       number to that bucket
    #     - every pair of documents inside one bucket is a candidate:
    #       combinations(members, 2) gives the pairs, smaller number first
    #   Return the set of all candidate pairs.
    return set(combinations(range(len(signatures)), 2))


BANDS, ROWS = 30, 4                                                  # 30 * 4 = 120 hashes
candidates = candidate_pairs(signatures, BANDS, ROWS)
# Only the candidates are checked properly, with the full signature.
found = {(i, j) for i, j in candidates if (signatures[i] == signatures[j]).mean() >= 0.5}

print(f"Candidate pairs to check: {len(candidates)} ({100 * len(candidates) / len(all_pairs):.2f}% of all pairs)")
print(f"Pairs reported as near-duplicates: {len(found)}")
print(f"   true near-duplicates found:  {len(found & true_dups)} of {len(true_dups)}")
print(f"   reported but below 0.5:      {len(found - true_dups)}")
print(f"   missed:                      {len(true_dups - found)}")
