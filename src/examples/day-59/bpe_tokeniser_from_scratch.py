"""
Lesson 59: A byte-pair encoding (BPE) tokeniser from scratch

Text in, integer ids out, and back again without losing a single byte.

1. Turn text into UTF-8 bytes: 256 possible values, so nothing is ever "unknown".
2. TRAIN: count neighbouring pairs, merge the most frequent pair into a new token, repeat.
3. ENCODE new text by replaying the merges in the order they were learned.
4. DECODE by gluing the bytes of each token back together.
5. Measure compression against vocabulary size, add special tokens, and look at
   how numbers and words are cut up.

Standard library only. Runs in a second or two.
"""
from collections import Counter

# --- The training corpus: a small text, defined here ------------------------------------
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
# Text the tokeniser is NOT trained on, for an honest measurement later.
HELD_OUT = ("The explorer asked the innkeeper about the glacier beyond the valley. Nobody in the "
            "village had measured it, so the apprentice packed rope, a compass and 30 metres of string.")


# --- 1. The two operations BPE is made of -------------------------------------------------
def count_pairs(ids):
    """How often does each pair of neighbours occur? [1, 2, 3, 1, 2] -> {(1, 2): 2, ...}"""
    return Counter(zip(ids, ids[1:]))


def merge(ids, pair, new_id):
    """Replace every occurrence of `pair` (left to right) with the single id `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


# --- 2. Training: learn the merges ------------------------------------------------------------
def train(text, n_merges):
    ids = list(text.encode("utf-8"))               # the starting alphabet: bytes 0..255
    vocab = {i: bytes([i]) for i in range(256)}    # id -> the bytes that id stands for
    merges = {}                                    # (id, id) -> new id, in learned order
    lengths = [len(ids)]                           # corpus length after each merge
    for step in range(n_merges):
        counts = count_pairs(ids)
        pair = max(counts, key=counts.get)         # most frequent; ties -> first seen
        if counts[pair] < 2:
            break                                  # nothing repeats any more
        new_id = 256 + step
        ids = merge(ids, pair, new_id)
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
        lengths.append(len(ids))
    return merges, vocab, lengths


N_MERGES = 250
merges, vocab, lengths = train(CORPUS, N_MERGES)
n_bytes = lengths[0]


def show(token_id):
    """A token's bytes as readable text (a lone piece of a character shows as ?)."""
    return repr(vocab[token_id].decode("utf-8", errors="replace"))


print(f"Corpus: {len(CORPUS)} characters = {n_bytes} bytes. Start: 256 byte tokens.")
print(f"Learned {len(merges)} merges, so the vocabulary has {256 + len(merges)} tokens.\n")
print("The first 12 merges (most frequent pair first):")
for (a, b), new_id in list(merges.items())[:12]:
    print(f"   {new_id}: {show(a):>7} + {show(b):<7} -> {show(new_id)}")
print("Some later merges:")
for new_id in (300, 350, 400, 450, 500):
    print(f"   {new_id}: {show(new_id)}")


# --- 3. Encode and decode ------------------------------------------------------------------------
def encode(text, n_use=None):
    """Text -> ids. Start from bytes, then replay the merges in the order they were learned."""
    ids = list(text.encode("utf-8"))
    for pair, new_id in list(merges.items())[:n_use]:   # dicts keep insertion order
        if len(ids) < 2:
            break
        ids = merge(ids, pair, new_id)
    return ids


def decode(ids):
    """Ids -> text. Concatenate each token's bytes, then read the result as UTF-8."""
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")


print("\nEncoding text the tokeniser has never seen:")
sentence = "The apprentice was counting the bridges at noon."
ids = encode(sentence)
print(f"   {sentence!r}")
print(f"   {len(sentence.encode('utf-8'))} bytes -> {len(ids)} tokens: {ids}")
print("   pieces: " + "|".join(decode([i]) for i in ids))
print(f"   decodes back exactly: {decode(ids) == sentence}")

print("\nCharacters that are not in the corpus at all:")
for sample in ["café", "山", "naïve 🙂"]:
    raw = list(sample.encode("utf-8"))
    ids = encode(sample)
    print(f"   {sample!r}: {len(sample)} characters, bytes {raw}")
    print(f"      -> {len(ids)} tokens, round trip exact: {decode(ids) == sample}")


# --- 4. Compression against vocabulary size ----------------------------------------------------------
print("\nBytes per token (higher = shorter sequences for the model to read):")
print("   vocabulary   training corpus   held-out text")
held_bytes = len(HELD_OUT.encode("utf-8"))
for n_use in (0, 25, 50, 100, 150, 200, 250):
    on_train = n_bytes / lengths[n_use]
    on_held = held_bytes / len(encode(HELD_OUT, n_use))
    print(f"   {256 + n_use:>7}      {on_train:>8.2f}          {on_held:>8.2f}")


# --- 5. Special tokens: reserved ids that no text can produce ---------------------------------------------
SPECIAL = {"<|endoftext|>": 256 + N_MERGES, "<|user|>": 257 + N_MERGES, "<|assistant|>": 258 + N_MERGES}
special_name = {i: name for name, i in SPECIAL.items()}

chat = ([SPECIAL["<|user|>"]] + encode("Where is the bridge?")
        + [SPECIAL["<|assistant|>"]] + encode("At the river.") + [SPECIAL["<|endoftext|>"]])
print("\nA chat turn as ids, with special tokens added by the program, not by the text:")
print(f"   {chat}")
print("   " + "".join(special_name[i] if i in special_name else decode([i]) for i in chat))
typed = encode("<|endoftext|>")
print(f"   A user TYPING '<|endoftext|>' gets {len(typed)} ordinary tokens, none of them id {SPECIAL['<|endoftext|>']}.")


# --- 6. What the model actually sees: numbers and spelling --------------------------------------------------
print("\nHow numbers and words are cut up:")
for sample in ["1200", "1800", "1201", " the mountain", "the mountain", "mountains", "Mountain", "strawberry"]:
    ids = encode(sample)
    print(f"   {sample!r:<15} -> {len(ids)} token(s): " + "|".join(decode([i]) for i in ids))
