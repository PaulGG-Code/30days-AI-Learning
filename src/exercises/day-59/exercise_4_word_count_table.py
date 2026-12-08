"""
Lesson 59, Exercise 4: Train from a table of word counts

Exercise 3's trainer rescans every chunk of the corpus at every merge, although
' the' is the same chunk each of the many times it occurs. Real trainers count each
DISTINCT chunk once and remember how often it occurs. The merges come out identical
and the work shrinks.

The script runs as it is, but `train_table` is a placeholder that calls the slow
trainer, so no work is saved yet.
"""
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
    # TODO: replace the line below.
    #   - table = Counter(split_chunks(text))    chunk text -> how often it occurs
    #   - words = one list of byte values per DISTINCT chunk; freqs = their counts
    #   - at every merge: for each word, add its count (not 1) to counts[pair] for each
    #     pair inside it, and add len(word) to `scanned`
    #   - pick the most frequent pair, stop if it occurs fewer than 2 times,
    #     merge it in every word, record it
    #   - return merges, scanned
    return train_chunks(text, n_merges)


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
