These exercises practise the judgement behind a data pipeline: in what order the steps must run, what questions to ask before collecting anything, and how duplicate detection is made fast enough for a very large collection.

## Exercise 1: The deduplication that found nothing

A team crawls two million pages from news sites. To remove duplicates they compute a SHA-256 hash of each downloaded page and drop repeats. The report says 0.3% of pages were duplicates, and the team is pleased with how clean the web turned out to be. A model trained on the result often continues a prompt with "Subscribe now for unlimited access" and reproduces one agency's election report almost word for word. What went wrong at each point, and in what order should the steps have run?

<details>
<summary>Show answer</summary>

The hash was computed on the raw download, which is the article plus everything around it. The same agency report published by fifty newspapers arrives inside fifty different pages: different menus, adverts, scripts, timestamps and tracking codes. A hash changes completely if a single byte differs, so those fifty copies have fifty unrelated hashes. The 0.3% that were caught are only pages downloaded twice byte for byte. The low figure measured the method's blindness, and a team that had read a sample of the output would have seen the repeats within minutes.

The two symptoms have separate causes:

*   **"Subscribe now for unlimited access"** is boilerplate. It sits on nearly every page of a site, so the model saw it hundreds of thousands of times and learned it better than any real sentence. Hashing cannot remove it, because it is part of pages, not a page. It needs text extraction and a boilerplate step, such as dropping lines that recur across many pages of the same site.
*   **The agency report reproduced word for word** is a duplicate problem. Even after extraction the copies will not be byte-identical: each paper changes the headline, adds a local paragraph, or cuts the ending. Exact hashing of clean text catches some; the rest need near-duplicate detection (shingles and MinHash).

The order that works: extract the text from the markup, normalise Unicode and whitespace, remove boilerplate, then hash the cleaned text for exact duplicates, then run near-duplicate detection on what remains. Each step makes the next one see more clearly. Finally, check the result the way the problem was found: read samples, and count the most frequent lines in the final corpus. If a sentence still appears ten thousand times, the pipeline is not finished.

</details>

## Exercise 2: Before the crawler starts

A small company wants to fine-tune a model to answer questions about home repairs. An engineer proposes crawling a large public do-it-yourself forum: 400,000 threads, written by its members over fifteen years. Before any code runs, list the questions the company should ask, say which of them a technical step can help with, and which cannot be solved by engineering at all. You are not expected to give legal answers, only to know what must be asked and of whom.

<details>
<summary>Show answer</summary>

**What the site says it wants.**

*   Does the forum's `robots.txt` allow crawling of thread pages, by this kind of crawler? This can be checked by a program, and should be checked on every visit.
*   Do the forum's terms of use allow copying the content, or using it to train models? Robots exclusion covers fetching pages. Terms of use are a separate document and need to be read by a person.
*   Is there a way to ask? A forum may be willing to license its archive, which removes most of the uncertainty and is often the simplest route.

**Whose work it is.** The posts were written by members, who generally hold the copyright in what they wrote, whatever licence they granted the forum. Whether training on them is permitted depends on the country and on law that is still being settled. This is a question for a lawyer, not an engineer, and the honest position for the engineer is "I do not know, and I should not guess".

**Personal data.** Fifteen years of threads contain usernames, signatures with e-mail addresses and phone numbers, photos of homes, town names, and stories that identify people ("my neighbour at number 14..."). Privacy law in many places applies even though the posts are public. Regular expressions can remove e-mail addresses and phone numbers. They cannot remove names, addresses in free text, or identifying stories, and the company must not describe the result as free of personal data.

**Expectation.** Members wrote to help each other fix a leaking tap. Some would be glad to see that knowledge reused and some would not. No pipeline step addresses this. It is a decision about what kind of company to be, and it is better made before collecting than defended afterwards.

**What engineering can do.** Obey robots exclusion and crawl politely (slowly, identifying the crawler honestly). Record provenance for every document: address, date, and the terms in force. Scrub the patterns that can be scrubbed. Build the means to delete a member's posts, or the whole source, on request. Keep the data only as long as it is needed.

**What it cannot do.** It cannot decide whether the use is lawful, whether it is fair to the authors, or whether to ask permission. Those are answered by people with the authority to answer them, and the engineer's job is to make sure they are asked before the crawler starts.

</details>

## Exercise 3: Finding candidates without comparing every pair

Open the "Run it" tab and pick `exercise_3_lsh_banding.py` from the file list. It builds 360 synthetic documents (300 originals and 60 edited copies), computes their MinHash signatures as the lesson did, and then compares all 64,620 pairs. Complete `candidate_pairs` so that it cuts each signature into 30 bands of 4 numbers and returns only the pairs of documents that land in the same bucket for at least one band. You are done when fewer than 1% of all pairs are checked and at least 38 of the 42 true near-duplicate pairs are still found.

<details>
<summary>Show answer</summary>

```python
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
    candidates = set()
    for band in range(bands):
        buckets = defaultdict(list)                                  # band contents -> documents
        for doc_id, signature in enumerate(signatures):
            key = tuple(signature[band * rows:(band + 1) * rows])
            buckets[key].append(doc_id)
        for members in buckets.values():                             # same bucket = candidates
            candidates.update(combinations(members, 2))
    return candidates


BANDS, ROWS = 30, 4                                                  # 30 * 4 = 120 hashes
candidates = candidate_pairs(signatures, BANDS, ROWS)
# Only the candidates are checked properly, with the full signature.
found = {(i, j) for i, j in candidates if (signatures[i] == signatures[j]).mean() >= 0.5}

print(f"Candidate pairs to check: {len(candidates)} ({100 * len(candidates) / len(all_pairs):.2f}% of all pairs)")
print(f"Pairs reported as near-duplicates: {len(found)}")
print(f"   true near-duplicates found:  {len(found & true_dups)} of {len(true_dups)}")
print(f"   reported but below 0.5:      {len(found - true_dups)}")
print(f"   missed:                      {len(true_dups - found)}")
```

```text
360 documents, 64620 possible pairs, 42 of them with true Jaccard >= 0.5
Candidate pairs to check: 75 (0.12% of all pairs)
Pairs reported as near-duplicates: 41
   true near-duplicates found:  40 of 42
   reported but below 0.5:      1
   missed:                      2
```

Only 75 pairs out of 64,620 were compared in full, and 40 of the 42 true near-duplicates were found. The method works because agreeing on four signature entries in a row is very unlikely for unrelated documents and likely for similar ones, and a similar pair gets 30 separate chances to do it.

Two pairs were missed. One of them is missed even when every pair is compared (the starter file reports 41 of 42): its true similarity is 0.59 and its MinHash estimate came out at 0.48, an unlucky case of the estimation noise the lesson described. The other, with a true similarity of 0.57, was lost by the banding: a pair with similarity not far above 0.5 does not always share a band. Exercise 4 puts numbers on that. The cost of building the buckets grows in proportion to the number of documents, not the number of pairs, which is the whole point: at a billion documents, comparing all pairs is impossible and filling buckets is routine.

</details>

## Exercise 4: Choosing the bands and rows

Open the "Run it" tab and pick `exercise_4_bands_and_rows.py` from the file list. It extends exercise 3 by sorting all pairs into four groups by their true similarity. Complete `chance_of_candidate`, the formula for the probability that a pair with a given similarity becomes a candidate, and add the five other settings to `SETTINGS` (each uses all 120 hashes). You are done when the theory table has no zeros in its first row and the measured table shows six settings. Then answer: for a threshold of 0.5, which setting would you choose, and what does it cost compared with 30 bands of 4?

<details>
<summary>Show answer</summary>

```python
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
    """Theory: one band matches with probability similarity ** rows; we need at least one of `bands`."""
    return 1 - (1 - similarity ** rows) ** bands


print("\nTheory: chance that a pair becomes a candidate, by its true similarity")
print("   bands x rows    0.1     0.3     0.5     0.7     0.9")
SETTINGS = [(60, 2), (40, 3), (30, 4), (20, 6), (12, 10), (6, 20)]
for bands, rows in SETTINGS:
    row = "   ".join(f"{chance_of_candidate(s, bands, rows):5.3f}" for s in (0.1, 0.3, 0.5, 0.7, 0.9))
    print(f"   {bands:>4} x {rows:<4}   {row}")

print("\nMeasured: share of pairs in each group that became candidates")
print("   bands x rows   candidates   " + "   ".join(name for name, _, _ in GROUPS))
for bands, rows in SETTINGS:
    candidates = candidate_pairs(signatures, bands, rows)
    shares = [sum(p in candidates for p in g) / len(g) for g in group_pairs]
    print(f"   {bands:>4} x {rows:<4}    {len(candidates):>7}      " + "      ".join(f"{s:6.1%}" for s in shares))
```

```text
360 documents, 64620 pairs. Pairs by true similarity: below 0.2: 64545, 0.2 to 0.5: 33, 0.5 to 0.8: 30, 0.8 and up: 12

Theory: chance that a pair becomes a candidate, by its true similarity
   bands x rows    0.1     0.3     0.5     0.7     0.9
     60 x 2      0.453   0.997   1.000   1.000   1.000
     40 x 3      0.039   0.665   0.995   1.000   1.000
     30 x 4      0.003   0.217   0.856   1.000   1.000
     20 x 6      0.000   0.014   0.270   0.918   1.000
     12 x 10     0.000   0.000   0.012   0.291   0.994
      6 x 20     0.000   0.000   0.000   0.005   0.541

Measured: share of pairs in each group that became candidates
   bands x rows   candidates   below 0.2   0.2 to 0.5   0.5 to 0.8   0.8 and up
     60 x 2          4790        7.3%       97.0%      100.0%      100.0%
     40 x 3           270        0.3%       72.7%      100.0%      100.0%
     30 x 4            75        0.0%       42.4%       96.7%      100.0%
     20 x 6            34        0.0%        3.0%       70.0%      100.0%
     12 x 10           19        0.0%        0.0%       23.3%      100.0%
      6 x 20            5        0.0%        0.0%        0.0%       41.7%
```

For one band to match, all its rows must agree, and each row agrees with probability equal to the similarity, so the chance is `similarity ** rows`. The pair escapes only if every band fails. Read down a column of the theory table: more rows per band make a match rarer, so the curve moves to the right. Read along a row: the chance climbs steeply from near 0 to near 1 over a narrow range of similarity. Choosing bands and rows is choosing where that step sits.

The measured table follows the theory. With 30 bands of 4 the step sits at about 0.5, so a pair at exactly 0.5 is caught only 86% of the time, and exercise 3 lost one pair that way. With 40 bands of 3 the step sits lower: every pair above 0.5 is caught, at the price of 270 candidates to check instead of 75, most of them pairs between 0.2 and 0.5 that the full comparison then rejects. That is still under half a percent of all pairs, so for a threshold of 0.5 it is the better choice. Going further, to 60 bands of 2, catches nothing more and makes 7% of the unrelated pairs into candidates: 4,790 checks, most of them wasted. At a billion documents, 7% of all pairs is far too many to check.

The general rule: put the step somewhat below your threshold. Missing a duplicate (a false negative) cannot be repaired later, while an unnecessary candidate costs only one extra comparison.

</details>
