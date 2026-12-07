"""
Lesson 59, Exercise 3: Pre-splitting, so that no token crosses a word boundary

The lesson's tokeniser treats the corpus as one long stream of bytes, so it learns
tokens such as 'd the ' and whole memorised phrases. Production tokenisers first cut
the text into chunks (a word together with the single space in front of it) and only
merge INSIDE a chunk.

The script runs as it is, but `train_chunks` and `encode_chunks` are placeholders that
fall back to the stream version, so the second report is the same as the first.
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
    # TODO 1: replace the line below.
    #   - chunks = one list of byte values per chunk from split_chunks(text)
    #   - repeat n_merges times: count pairs INSIDE each chunk and add the counts up
    #     (a Counter has an .update method), pick the most frequent pair, stop if it
    #     occurs fewer than 2 times, merge it in EVERY chunk, record it in merges and vocab
    #   - return merges, vocab   (same shapes as train_stream returns)
    return train_stream(text, n_merges)


def encode_chunks(text, merges):
    """Split first, encode every chunk on its own, then join the results."""
    # TODO 2: replace the line below. Use split_chunks, then encode_stream on each chunk.
    return encode_stream(text, merges)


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
