"""
Lesson 59 (heavy file): the same corpus through a production tokeniser library

This file needs the `tokenizers` package (pip install tokenizers), so it does not run
in the browser. Copy it into Colab or run it on your own machine. No download is
needed: we TRAIN a new byte-level BPE tokeniser on the lesson's small corpus and
compare it with what the from-scratch version learned.

Three differences from the lesson's version to look for in the output:
  1. The library pre-splits text into words before counting pairs, so no token ever
     crosses a word boundary (ours learned tokens such as 'd the ').
  2. The space is attached to the FRONT of the following word. The library prints
     that leading space as the character 'Ġ'.
  3. It is written in a compiled language and stays fast on gigabytes of text.
"""
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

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

VOCAB_SIZE = 506      # the same size as the lesson: 256 bytes + 250 merges

# A BPE model with nothing learned yet.
tokenizer = Tokenizer(models.BPE())
# Byte-level pre-tokenisation: split into words, keep the space with the next word,
# and work on UTF-8 bytes so that any text can be encoded.
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE + 1,                               # +1 for the special token
    special_tokens=["<|endoftext|>"],                        # gets id 0, reserved
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),    # all 256 byte values
    show_progress=False,
)
tokenizer.train_from_iterator([CORPUS], trainer)

vocab = tokenizer.get_vocab()                                # token text -> id
by_id = sorted(vocab, key=vocab.get)
print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
print("id 0:", by_id[0])
print("First 12 learned tokens (ids 257 onwards, in merge order):")
print("  ", by_id[257:269])
print("Longest tokens:", sorted(by_id[257:], key=len)[-6:])

sentence = "The apprentice was counting the bridges at noon."
enc = tokenizer.encode(sentence)
print(f"\n{sentence!r}")
print(f"   {len(sentence.encode('utf-8'))} bytes -> {len(enc.ids)} tokens")
print("   pieces:", "|".join(enc.tokens))
print("   decodes back exactly:", tokenizer.decode(enc.ids) == sentence)

for sample in ["café", "the mountain", " the mountain", "1200", "1201", "strawberry"]:
    enc = tokenizer.encode(sample)
    print(f"   {sample!r:<16} -> {len(enc.ids)} token(s): " + "|".join(enc.tokens))

# Compression on the training corpus and on text the tokeniser was not trained on.
HELD_OUT = ("The explorer asked the innkeeper about the glacier beyond the valley. Nobody in the "
            "village had measured it, so the apprentice packed rope, a compass and 30 metres of string.")
print()
for name, text in [("training corpus", CORPUS), ("held-out text", HELD_OUT)]:
    n_bytes, n_tokens = len(text.encode("utf-8")), len(tokenizer.encode(text).ids)
    print(f"{name}: {n_bytes} bytes -> {n_tokens} tokens ({n_bytes / n_tokens:.2f} bytes per token)")
