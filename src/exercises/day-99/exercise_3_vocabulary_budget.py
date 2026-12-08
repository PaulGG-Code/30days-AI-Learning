"""
Lesson 99, Exercise 3: Halve the tokeniser's vocabulary and measure what happens downstream

The lesson chose 64 merges. Here the logbook, the tokeniser and a bigram model are
ready. Your job: for several vocabulary sizes, measure the held-out loss PER TOKEN
and PER CHARACTER, and decide which of the two can be compared across tokenisers.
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
size, losses = bigram_losses(64)
print(f"64 merges: vocabulary {size}, {len(losses)} held-out tokens, loss per token {losses.mean():.2f}")

# TODO 1: before running anything, write down your prediction: with 32 merges instead of 64,
#         does the loss per token go up, go down, or stay about the same? And the number of tokens?
# TODO 2: for n_merges in (0, 16, 32, 64, 128) print the vocabulary size, the number of held-out
#         tokens, the loss per token, and the loss per CHARACTER:
#         (sum of all the token losses) / held_characters.
# TODO 3: which column says the same thing whatever the tokeniser? Which one would mislead you?
print("TODO: the table for 0, 16, 32, 64 and 128 merges")
