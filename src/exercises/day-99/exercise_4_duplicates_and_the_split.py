"""
Lesson 99, Exercise 4: Remove deduplication and measure what the held-out loss tells you

The same logbook as exercise 3, but a third of the raw lines are reposts of three
entries. Tokens here are whole words, to keep the file short. The starter splits the
RAW lines into training and held-out text and reports a bigram model's held-out loss.
That number is flattering. Your job is to show by how much, and why.
"""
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
raw = entries + [entries[rng.integers(3)] for _ in range(200)]      # 200 reposts of three entries
raw = [raw[i] for i in rng.permutation(len(raw))]

words = sorted({w for d in raw for w in d.split()}) + ["<|endoftext|>"]
word_id = {w: i for i, w in enumerate(words)}
V = len(words)


def stream(documents):
    return np.array([word_id[w] for d in documents for w in d.split() + ["<|endoftext|>"]])


def bigram_loss(train_documents, test_documents):
    """Fit bigram counts on one list of documents, return the mean loss on another."""
    train, test = stream(train_documents), stream(test_documents)
    counts = np.ones((V, V))
    np.add.at(counts, (train[:-1], train[1:]), 1)
    probs = counts / counts.sum(axis=1, keepdims=True)
    return -np.log(probs[test[:-1], test[1:]]).mean()


# --- The careless pipeline: split the raw lines, no deduplication -------------------
n_held = len(raw) // 10
raw_train, raw_held = raw[:-n_held], raw[-n_held:]     # the last tenth is held out
print(f"A. no deduplication: {len(raw_train)} training documents, {len(raw_held)} held out, "
      f"held-out loss {bigram_loss(raw_train, raw_held):.2f}")

# TODO 1: predict first: will the held-out loss be higher or lower once duplicates are removed?
# TODO 2: count how many documents in raw_held also occur in raw_train (exact copies).
# TODO 3: the careful pipeline: deduplicate raw (keep the first copy of each, keep the order),
#         THEN hold out the last tenth. Report its held-out loss as line B.
# TODO 4: line C: train on the careless training set, but leave out every document that is in the
#         clean held-out set, and test on the clean held-out set. Did training on duplicates make
#         the model better, or did it only make the test easier?
print("TODO: lines B and C, and the count of leaked documents")
