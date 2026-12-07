These exercises practise reading text the way a model receives it: as token ids. Two are about predicting what a tokeniser will do to a real task, and two extend the lesson's tokeniser towards what production libraries do.

## Exercise 1: The serial-number checker

A warehouse team wants a language model to compare pairs of 14-digit serial numbers typed by staff (for example `40071200358211` and `40071200385211`), say whether the two are identical, and count how many zeros each contains. In testing it is right most of the time and wrong often enough to matter. Using what you know about tokens, explain why this task is harder for the model than it looks, and say what you would build instead.

<details>
<summary>Show answer</summary>

The model never receives fourteen digits. It receives a handful of token ids, and where the cuts fall depends on which digit groups were frequent in the tokeniser's training text. The lesson's toy tokeniser cut `1200` as `12|00` and `1201` as `12|0|1`. A real tokeniser does the same kind of thing at a larger scale: one serial number might arrive as five tokens and its near-twin as six, cut at different places.

That makes both sub-tasks awkward:

*   **Comparing.** Two numbers that differ by swapping two digits can produce token sequences that differ in several positions, or in length. The model cannot compare position by position, because position 3 in one sequence does not cover the same digits as position 3 in the other.
*   **Counting zeros.** A token such as `00` or `0071` is a single id. Nothing in the id says how many zeros are inside. The model has to have learned the digit content of each number-token indirectly, and then add up across tokens.

A capable model often gets this right anyway, but "often" is the wrong standard for a warehouse. The task is exact, cheap and well defined, so it belongs in ordinary code: `a == b` and `a.count("0")` are correct every time. If a language model is part of the system at all (say, to read a messy free-text note and find the serial numbers in it), let it extract the strings and hand the comparison to code, as the tool-calling lessons described. If you must ask the model directly, writing the digits with separators (`4 0 0 7 1 ...`) usually makes each digit its own token, which helps, at the cost of more tokens. Test that on your own data before relying on it.

</details>

## Exercise 2: The budget that only worked in English

A team builds a document assistant on an existing model with a fixed context window. They tested on English reports and adopted the rule "1,000 words is about 1,300 tokens". After launch, three kinds of document are regularly cut off before the end: reports in Finnish, files of source code, and tables of measurements. (a) Why does the rule fail for each? (b) What should they measure instead? (c) A colleague suggests retraining the tokeniser on the team's own documents so that they compress better. What is wrong with that plan?

<details>
<summary>Show answer</summary>

**(a)** A BPE vocabulary is a frequency table of its own training text. Pieces that were common there became single tokens; everything else is spelled out from smaller pieces.

*   **Finnish** builds long words by adding endings, so a text has many distinct, long word forms, and a tokeniser trained mostly on other languages will know few of them whole. Each word costs several tokens. Any language that was scarce in the tokeniser's training text suffers the same way, and non-Latin scripts start from two or three bytes per character before any merges apply.
*   **Source code** is full of identifiers (`getUserAccountById`), symbols, and indentation. "Words" as a human counts them are a poor unit, and each identifier may take many tokens.
*   **Tables of measurements** are mostly digits and separators. Numbers are cut into short, irregular groups, so a "word" like `1,284.75` can be four or five tokens.

The rule of thumb is an average over English prose, and none of these is English prose.

**(b)** Count tokens with the model's own tokeniser, on real samples of every kind of document they handle, and budget from the measured distribution (including the worst cases, not only the average). The useful figure is tokens per document, or bytes per token for each document type. Then decide what to do with documents that do not fit: split them, summarise sections, or retrieve only the relevant parts (Lesson 43).

**(c)** The model and its tokeniser cannot be separated. The model's embedding table has one row per token id, trained to mean what that id meant during training. A retrained tokeniser assigns the ids to different pieces of text, so the model would receive valid numbers with the wrong meanings and produce nonsense. A new tokeniser needs a new model trained from scratch on it. The most that can be done to an existing model is to append a few new tokens with new embedding rows and then fine-tune so those rows learn a meaning, which is a training project, not a configuration change.

</details>

## Exercise 3: Pre-splitting on word boundaries

Open the "Run it" tab and pick `exercise_3_presplit_words.py` from the file list. It trains the lesson's stream tokeniser and reports that 115 of its 250 learned tokens cross a word boundary. A second report, for the pre-split version, shows the same numbers, because `train_chunks` and `encode_chunks` are placeholders. Complete the two TODOs so that pairs are counted and merged only inside a chunk (a word with the one space in front of it; `split_chunks` is written for you). You are done when the second report shows 0 tokens crossing a word boundary and its bytes per token on the held-out text is higher than the stream version's 2.17. Before you run it, predict which version will compress the training corpus better.

<details>
<summary>Show answer</summary>

```python
import re
from collections import Counter

CORPUS = """
The explorer reached the river at dawn and unfolded the map. The map showed the river,
the bridge and the mountain, but the map did not show the weather. The explorer crossed
the bridge and followed the river towards the mountain. By noon the explorer was climbing.
The path was steep and the explorer was tired, but the mountain was patient.
At 1200 metres the explorer stopped and looked at the map again. The map said 1200 metres
to the pass. At 1800 metres the path turned north, and the explorer followed the path.
The apprentice was waiting at the pass. The apprentice had the lantern and the bread.
"You are late," said the apprentice. "The mountain is patient," said the explorer.
The explorer and the apprentice shared the bread and looked at the river far below.
In the morning the explorer and the apprentice followed the path down the mountain.
The apprentice was counting the steps. The explorer was reading the map.
"The map is not the mountain," said the explorer. "The steps are not the path,"
said the apprentice. The river was shining and the bridge was waiting.
A trader was resting by the bridge with a mule and a basket of salt.
"Where are you going?" asked the trader. "To the village in the valley," said the explorer.
"The village is 12 miles from the bridge," said the trader. "Follow the river."
The apprentice thanked the trader and the trader shared the salt.
The explorer and the apprentice walked 12 miles and reached the village at night.
The village was quiet. A lantern was shining in the window of the inn.
The innkeeper opened the door and asked no questions. The innkeeper had soup and bread.
"Travellers are always hungry," said the innkeeper. The apprentice was already eating.
In the morning the explorer was drawing a new map of the valley for the innkeeper.
The apprentice was learning the names of the mountains: the patient mountain,
the sleeping mountain and the mountain with no name. "Every mountain has a name,"
said the innkeeper. "Some names are older than the village."
The explorer wrote the names on the map and the apprentice was counting the mountains.
At noon the weather turned. Rain was falling on the valley and the river was rising.
The trader reached the inn with the mule and the basket. "The bridge is closed," said the trader.
"Then the explorer will wait," said the explorer. "The mountain is patient and the river is not."
The innkeeper was laughing. The apprentice was reading the map by the lantern.
In three days the rain stopped, the river was falling and the bridge was open again.
The explorer and the apprentice thanked the innkeeper and followed the river to the bridge.
The apprentice crossed the bridge and the explorer followed the apprentice.
At dawn the explorer unfolded the map again and the apprentice was reading the weather.
"""
HELD_OUT = ("The explorer asked the innkeeper about the glacier beyond the valley. Nobody in the "
            "village had measured it, so the apprentice packed rope, a compass and 30 metres of string.")
N_MERGES = 250


def count_pairs(ids):
    return Counter(zip(ids, ids[1:]))


def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


# --- The lesson's version: one long stream of bytes -----------------------------------------
def train_stream(text, n_merges):
    ids = list(text.encode("utf-8"))
    vocab = {i: bytes([i]) for i in range(256)}
    merges = {}
    for step in range(n_merges):
        counts = count_pairs(ids)
        pair = max(counts, key=counts.get)
        if counts[pair] < 2:
            break
        ids = merge(ids, pair, 256 + step)
        merges[pair] = 256 + step
        vocab[256 + step] = vocab[pair[0]] + vocab[pair[1]]
    return merges, vocab


def encode_stream(text, merges):
    ids = list(text.encode("utf-8"))
    for pair, new_id in merges.items():
        ids = merge(ids, pair, new_id)
    return ids


# --- Pre-splitting: cut the text into chunks first ---------------------------------------------
def split_chunks(text):
    """'the map. The' -> ['the', ' map.', ' The']: a word with the ONE space before it."""
    chunks = re.findall(r"\s?\S+|\s", text)
    assert "".join(chunks) == text               # nothing lost
    return chunks


def train_chunks(text, n_merges):
    """BPE where a merge may never join the end of one chunk to the start of the next."""
    chunks = [list(c.encode("utf-8")) for c in split_chunks(text)]
    vocab = {i: bytes([i]) for i in range(256)}
    merges = {}
    for step in range(n_merges):
        counts = Counter()
        for ids in chunks:                       # pairs are counted INSIDE each chunk only
            counts.update(zip(ids, ids[1:]))
        pair = max(counts, key=counts.get)
        if counts[pair] < 2:
            break
        chunks = [merge(ids, pair, 256 + step) for ids in chunks]
        merges[pair] = 256 + step
        vocab[256 + step] = vocab[pair[0]] + vocab[pair[1]]
    return merges, vocab


def encode_chunks(text, merges):
    """Split first, encode every chunk on its own, then join the results."""
    out = []
    for chunk in split_chunks(text):
        out.extend(encode_stream(chunk, merges))
    return out


def report(name, merges, vocab, encode):
    def piece(i):
        return vocab[i].decode("utf-8", errors="replace")
    learned = [piece(i) for i in range(256, 256 + len(merges))]
    crossing = [t for t in learned if re.search(r"\S\s|\s\s", t)]   # whitespace after the start
    print(f"{name}: {len(merges)} merges")
    print(f"   tokens that cross a word boundary: {len(crossing)}")
    print(f"   longest tokens: {sorted(learned, key=len)[-5:]}")
    for label, text in [("training corpus", CORPUS), ("held-out text", HELD_OUT)]:
        ids = encode(text, merges)
        assert b"".join(vocab[i] for i in ids).decode("utf-8") == text
        print(f"   bytes per token, {label}: {len(text.encode('utf-8')) / len(ids):.2f}")
    sentence = "The apprentice was counting the bridges at noon."
    print("   pieces: " + "|".join(piece(i) for i in encode(sentence, merges)))


merges_a, vocab_a = train_stream(CORPUS, N_MERGES)
report("Stream BPE (the lesson)", merges_a, vocab_a, encode_stream)
print()
merges_b, vocab_b = train_chunks(CORPUS, N_MERGES)
report("Pre-split BPE", merges_b, vocab_b, encode_chunks)
```

```text
Stream BPE (the lesson): 250 merges
   tokens that cross a word boundary: 115
   longest tokens: ['followed the river to', '.\nIn the morning the ', '. "The mountain is patient', 'explorer and the apprentice ', '.\nThe explorer and the apprentice ']
   bytes per token, training corpus: 4.93
   bytes per token, held-out text: 2.17
   pieces: The |apprentice was |count|ing the |brid|ge|s| a|t |noon|.

Pre-split BPE: 246 merges
   tokens that cross a word boundary: 0
   longest tokens: [' mountain,', ' mountain.', ' apprentice', ' innkeeper.', ' apprentice.']
   bytes per token, training corpus: 4.29
   bytes per token, held-out text: 2.38
   pieces: The| apprentice| was| counting| the| bridge|s| at| noon|.
```

The pre-split version compresses its own training corpus less (4.29 bytes per token against 4.93) and new text more (2.38 against 2.17). The stream version was winning on the training corpus by memorising phrases such as `explorer and the apprentice `, which is of no use on other text. With pre-splitting, the learned tokens are words and word pieces, and the sentence is cut where a reader would cut it. Training also stopped early, at 246 merges: inside words, this small corpus runs out of repeated pairs.

Look at the longest tokens, though: ` mountain,` and ` mountain.` are separate entries, because our simple splitter leaves punctuation attached to the word. Production pre-splitters also separate letters, digits and punctuation, so that one token for ` mountain` serves in every position.

</details>

## Exercise 4: Train from a table of word counts

Open the "Run it" tab and pick `exercise_4_word_count_table.py` from the file list. It contains exercise 3's trainer with a counter added: the number of tokens it has to scan during training. The chunk ` the` occurs 94 times in the corpus, and the trainer scans all 94 copies at every merge. Complete `train_table` so that it keeps each distinct chunk once together with its count, and adds that count, instead of 1, when counting pairs. You are done when the two trainers report identical merges in the same order and `train_table` scans about half as many tokens.

<details>
<summary>Show answer</summary>

```python
import re
from collections import Counter

CORPUS = """
The explorer reached the river at dawn and unfolded the map. The map showed the river,
the bridge and the mountain, but the map did not show the weather. The explorer crossed
the bridge and followed the river towards the mountain. By noon the explorer was climbing.
The path was steep and the explorer was tired, but the mountain was patient.
At 1200 metres the explorer stopped and looked at the map again. The map said 1200 metres
to the pass. At 1800 metres the path turned north, and the explorer followed the path.
The apprentice was waiting at the pass. The apprentice had the lantern and the bread.
"You are late," said the apprentice. "The mountain is patient," said the explorer.
The explorer and the apprentice shared the bread and looked at the river far below.
In the morning the explorer and the apprentice followed the path down the mountain.
The apprentice was counting the steps. The explorer was reading the map.
"The map is not the mountain," said the explorer. "The steps are not the path,"
said the apprentice. The river was shining and the bridge was waiting.
A trader was resting by the bridge with a mule and a basket of salt.
"Where are you going?" asked the trader. "To the village in the valley," said the explorer.
"The village is 12 miles from the bridge," said the trader. "Follow the river."
The apprentice thanked the trader and the trader shared the salt.
The explorer and the apprentice walked 12 miles and reached the village at night.
The village was quiet. A lantern was shining in the window of the inn.
The innkeeper opened the door and asked no questions. The innkeeper had soup and bread.
"Travellers are always hungry," said the innkeeper. The apprentice was already eating.
In the morning the explorer was drawing a new map of the valley for the innkeeper.
The apprentice was learning the names of the mountains: the patient mountain,
the sleeping mountain and the mountain with no name. "Every mountain has a name,"
said the innkeeper. "Some names are older than the village."
The explorer wrote the names on the map and the apprentice was counting the mountains.
At noon the weather turned. Rain was falling on the valley and the river was rising.
The trader reached the inn with the mule and the basket. "The bridge is closed," said the trader.
"Then the explorer will wait," said the explorer. "The mountain is patient and the river is not."
The innkeeper was laughing. The apprentice was reading the map by the lantern.
In three days the rain stopped, the river was falling and the bridge was open again.
The explorer and the apprentice thanked the innkeeper and followed the river to the bridge.
The apprentice crossed the bridge and the explorer followed the apprentice.
At dawn the explorer unfolded the map again and the apprentice was reading the weather.
"""
N_MERGES = 240


def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def split_chunks(text):
    """'the map. The' -> ['the', ' map.', ' The']: a word with the ONE space before it."""
    return re.findall(r"\s?\S+|\s", text)


# --- Exercise 3's trainer: every chunk of the corpus is scanned at every merge ------------------
def train_chunks(text, n_merges):
    chunks = [list(c.encode("utf-8")) for c in split_chunks(text)]
    merges, scanned = {}, 0
    for step in range(n_merges):
        counts = Counter()
        for ids in chunks:
            counts.update(zip(ids, ids[1:]))
            scanned += len(ids)                  # how much work: tokens looked at
        pair = max(counts, key=counts.get)
        if counts[pair] < 2:
            break
        chunks = [merge(ids, pair, 256 + step) for ids in chunks]
        merges[pair] = 256 + step
    return merges, scanned


# --- The faster trainer: each DISTINCT chunk once, with its count ---------------------------------
def train_table(text, n_merges):
    table = Counter(split_chunks(text))          # chunk -> how often it occurs (first-seen order)
    words = [list(w.encode("utf-8")) for w in table]
    freqs = list(table.values())
    merges, scanned = {}, 0
    for step in range(n_merges):
        counts = Counter()
        for ids, freq in zip(words, freqs):
            for pair in zip(ids, ids[1:]):
                counts[pair] += freq             # a pair in a word seen 40 times counts 40 times
            scanned += len(ids)
        pair = max(counts, key=counts.get)
        if counts[pair] < 2:
            break
        words = [merge(ids, pair, 256 + step) for ids in words]
        merges[pair] = 256 + step
    return merges, scanned


chunks = split_chunks(CORPUS)
table = Counter(chunks)
print(f"The corpus has {len(chunks)} chunks but only {len(table)} distinct ones.")
print("Most frequent:", table.most_common(6))

slow_merges, slow_scanned = train_chunks(CORPUS, N_MERGES)
fast_merges, fast_scanned = train_table(CORPUS, N_MERGES)
print(f"\ntrain_chunks: {len(slow_merges)} merges, {slow_scanned:>7} tokens scanned")
print(f"train_table:  {len(fast_merges)} merges, {fast_scanned:>7} tokens scanned")
print(f"identical merges, in the same order: {list(slow_merges.items()) == list(fast_merges.items())}")
print(f"work saved: {slow_scanned / fast_scanned:.1f} times less scanning")
```

```text
The corpus has 490 chunks but only 166 distinct ones.
Most frequent: [(' the', 94), (' and', 27), (' was', 23), (' explorer', 16), ('\nThe', 15), (' apprentice', 14)]

train_chunks: 240 merges,  269879 tokens scanned
train_table:  240 merges,  137860 tokens scanned
identical merges, in the same order: True
work saved: 2.0 times less scanning
```

The merges are identical because the pair counts are identical: a pair inside a chunk that occurs 94 times is counted 94 times either way. Only the amount of scanning changes. Here the saving is a factor of two, because a 2,800-character corpus has 490 chunks and 166 distinct ones. The saving grows with the corpus: a very large collection of text contains billions of words but only a few million distinct ones, so the table is thousands of times smaller than the text, and the tokeniser can be trained from the table without holding the text in memory at all. Production trainers go one step further and update only the counts that a merge changed, instead of recounting every pair at every step.

</details>
