
# Lesson 59: Build a tokeniser: byte-pair encoding from scratch

## The interpreter at the border

Before our explorer can trade with the people of a new valley, an interpreter has to turn every sentence into something the other side can work with, and turn the reply back again. Nobody remembers the interpreter afterwards, but every word passed through their hands, and every habit they have shapes what is heard.

A language model has such an interpreter. A model works on numbers, so before it sees a single sentence, a separate program turns the text into a list of integers, and after the model has produced integers, the same program turns them back into text. That program is the **tokeniser**. The pieces it cuts text into are **tokens**, each token has an integer **id**, and the list of all tokens is the **vocabulary**. Lesson 10 described the idea and Lesson 15 explained why everything about a large language model is counted in tokens. Lessons 39 and 41 avoided the question by using one character per token. This lesson builds the real thing, the method called **byte-pair encoding** (BPE), in about sixty lines of plain Python, and then looks at what it does to the text a model reads.

It opens a stage of four lessons about everything that happens to text before a model sees it: tokens here, then collecting and cleaning a corpus, then judging its quality, then feeding it to the model in batches.

## Why not characters, and why not words

There are two obvious ways to cut text up, and both fail for a large model.

**One token per character** gives a tiny vocabulary and nothing is ever unknown. The cost is length. A page of English is a few thousand characters, and the model must spend one position of its context window (Lesson 15) on each. Attention compares every position with every other (Lesson 40), so long sequences are expensive, and the model has to use its capacity learning that `t`, `h`, `e` often travel together before it can learn anything about meaning.

**One token per word** gives short sequences, and three problems. The vocabulary never stops growing: names, typos, numbers, code and every other language keep adding entries. Whatever is missing has to be replaced with a single "unknown" token, which destroys the information. And related words such as "walk", "walked" and "walking" become unrelated ids, so the model has to learn each one separately.

**Subword** tokens sit between the two. Frequent words become one token, rare words are assembled from a few pieces, and the vocabulary has a fixed size chosen in advance. The open question is which pieces. BPE answers it by counting.

## Bytes: an alphabet that covers everything

A subword vocabulary still needs a starting alphabet, and "all characters" is not a good one: Unicode, the standard that lists the world's characters, has well over a hundred thousand, and any training text will be missing some.

The way out is one level lower. Computers store text using **UTF-8**, an encoding that writes every character as one to four **bytes**, where a byte is a number from 0 to 255. Plain English letters, digits and punctuation take one byte each. An accented letter takes two, most Chinese characters take three, and most emoji take four. So any text at all, in any language, is already a sequence of numbers below 256.

That gives a starting vocabulary of exactly 256 tokens, with a property no word list can have: **there is no unknown token, ever**. Whatever a user types can be encoded, even if it is a character invented after the tokeniser was built.

```text
   'café': 4 characters, bytes [99, 97, 102, 195, 169]
      -> 5 tokens, round trip exact: True
   '山': 1 characters, bytes [229, 177, 177]
      -> 3 tokens, round trip exact: True
```

Neither of these characters occurs anywhere in our training text, and both survive the trip into ids and back. The `é` is two bytes (195, 169), the Chinese character for "mountain" is three. The example file does the same with an emoji, which is four.

Bytes alone would be the character problem again, only worse. The rest of the algorithm is about making the sequences shorter.

## Training: count pairs, merge the commonest, repeat

BPE began as a data compression method in the 1990s and was adapted for neural machine translation in the mid-2010s. The training procedure is short enough to say in one breath: look at every pair of neighbouring tokens in the training text, find the pair that occurs most often, replace every occurrence with one new token, and repeat until the vocabulary is as large as you want.

Our worked example for the whole lesson is a text of 2,809 characters about an explorer, an apprentice, a river and a mountain, defined in the example file. The algorithm needs two small functions:

```python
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
```

and a loop around them:

```python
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
```

`ids` starts as the bytes of the text. `merges` records each rule, in the order it was learned. `vocab` maps every id to the bytes it stands for: a new token's bytes are its two parts joined together. Training produces these two tables and nothing else. There are no gradients and no neural network.

```text
The first 12 merges (most frequent pair first):
   256:     'e' + ' '     -> 'e '
   257:     'h' + 'e '    -> 'he '
   258:     ' ' + 't'     -> ' t'
   259:    ' t' + 'he '   -> ' the '
   260:     'r' + 'e'     -> 're'
   261:     'i' + 'n'     -> 'in'
   262:     'd' + ' the ' -> 'd the '
   263:     ' ' + 'a'     -> ' a'
   264:     'n' + 't'     -> 'nt'
   265:     'e' + 'r'     -> 'er'
   266:     's' + ' '     -> 's '
   267:     'T' + 'he '   -> 'The '
Some later merges:
   300: ' was '
   350: 'ie'
   400: '00 m'
   450: 'cro'
   500: ' and the bridge '
```

Read the list from the top. The commonest pair in English prose is a letter followed by a space, here `e` and space. By the fourth merge the tokeniser has assembled ` the `, spaces included, out of merges it made earlier: new tokens are built from old ones, which is how long tokens arise from a rule that only ever joins two things. Common letter pairs (`re`, `in`, `er`) follow, and later whole words. Nobody told the algorithm what a word is. Frequency did all the work.

Two of these tokens should look wrong: `d the ` and ` and the bridge `. They run across word boundaries, and the second is a memorised phrase from a very small corpus. We return to both.

## Encoding and decoding

Training is done once. **Encoding** is what happens every time text goes to the model: turn the text into bytes, then replay the merges in the order they were learned. The order matters, because later merges are built on the results of earlier ones. **Decoding** needs no rules at all: look up each id's bytes, join them, and read the result as UTF-8.

```python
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
```

```text
   'The apprentice was counting the bridges at noon.'
   48 bytes -> 11 tokens: [267, 337, 488, 354, 314, 430, 115, 263, 332, 456, 46]
   pieces: The |apprentice was |count|ing the |brid|ge|s| a|t |noon|.
   decodes back exactly: True
```

This sentence is not in the training text. Familiar stretches became single tokens. "bridges" never appeared (only "bridge"), so it is assembled from `brid`, `ge` and `s`, where the id 115 is simply the byte for the letter `s`. The list of eleven integers on the second line is everything the model would receive.

The `errors="replace"` in `decode` matters more than it looks. A single token may hold only part of a multi-byte character, so decoding tokens one at a time can produce broken output. Programs that display a model's answer as it is generated hold bytes back until a character is complete.

## Vocabulary size and compression

How many merges? The useful measure is **bytes per token**: how many bytes of text one token covers on average. Higher means shorter sequences, so more text fits in the same context window.

```text
Bytes per token (higher = shorter sequences for the model to read):
   vocabulary   training corpus   held-out text
       256          1.00              1.00
       281          1.66              1.43
       306          2.11              1.71
       356          2.86              1.96
       406          3.52              2.12
       456          4.19              2.15
       506          4.93              2.17
```

The first 25 merges buy the most. On the training corpus the ratio keeps climbing, but look at the right-hand column, measured on two sentences the tokeniser was not trained on: it levels off just above 2. The later merges are memorising phrases of this particular text, like ` and the bridge `, and those phrases do not occur elsewhere. Always measure a tokeniser on text it was not trained on, the same rule as for models (Lesson 5).

A larger vocabulary is not free either. Each token needs its own row in the model's embedding table (Lesson 39) and its own output score, and a token that occurs rarely in the training data gets a poorly trained row. Published tokenisers for large models are trained on a very large and varied sample of text and settle on vocabularies from tens of thousands to a few hundred thousand tokens. For ordinary English, they average around four characters per token, which is where the rule of thumb in Lesson 10 comes from.

## Special tokens

Some things a model must be told are not text: "this document has ended", "the user's message starts here". These get **special tokens**: ids reserved in the vocabulary that no sequence of bytes can ever produce. They are inserted by the program that prepares the input, never by encoding a string.

```python
SPECIAL = {"<|endoftext|>": 256 + N_MERGES, "<|user|>": 257 + N_MERGES, "<|assistant|>": 258 + N_MERGES}
special_name = {i: name for name, i in SPECIAL.items()}

chat = ([SPECIAL["<|user|>"]] + encode("Where is the bridge?")
        + [SPECIAL["<|assistant|>"]] + encode("At the river.") + [SPECIAL["<|endoftext|>"]])
```

```text
   [507, 87, 367, 256, 105, 115, 259, 314, 430, 63, 508, 65, 116, 418, 46, 506]
   <|user|>Where is the bridge?<|assistant|>At the river.<|endoftext|>
   A user TYPING '<|endoftext|>' gets 10 ordinary tokens, none of them id 506.
```

The names in angle brackets are only labels for printing. What matters is the last line: when a user types the characters `<|endoftext|>`, they must be encoded as ordinary text. If user text could produce id 506, anyone could forge the end of a document or the start of an assistant turn. Tokeniser libraries let the caller choose whether special names inside text are honoured; for text from outside, the answer is no. The exact markers and the way a chat is laid out differ from model to model, and Lesson 62 uses the end-of-text token when packing documents.

## What the model sees: numbers, spelling and counting letters

The tokeniser explains several well-known weaknesses of language models.

```text
How numbers and words are cut up:
   '1200'          -> 2 token(s): 12|00
   '1800'          -> 3 token(s): 1|8|00
   '1201'          -> 3 token(s): 12|0|1
   ' the mountain' -> 1 token(s):  the mountain
   'the mountain'  -> 3 token(s): t|he |mountain
   'mountains'     -> 2 token(s): mountain|s
   'Mountain'      -> 2 token(s): M|ountain
   'strawberry'    -> 8 token(s): st|r|a|w|b|er|r|y
```

**Arithmetic.** The numbers 1200, 1800 and 1201 are cut in three different ways, depending on which digit groups happened to be frequent. School arithmetic works by lining up units, tens and hundreds. A model that receives `12|00` and `1|8|00` has no columns to line up.

**Spelling and counting letters.** A model that receives one id for ` the mountain` is never shown the letters inside it. Asked how many times "n" occurs, it has to have learned the spelling of that token from other evidence. Our toy cuts "strawberry" into small pieces only because it has never met the word; a production vocabulary would cover it with one or two tokens and hide its letters just as thoroughly.

**Sensitivity to surface details.** ` the mountain` with a space in front is one token; without the space it is three different ones. A capital letter changes the ids again. To the model, these are different inputs that it must learn to treat as related.

Modern models handle these tasks far better than this suggests, through scale and training. The explanation still holds for the errors that remain.

## Fixed forever

Once a model has been trained with a tokeniser, the two cannot be separated. The model's embedding table has one row per id, and training gave each row its meaning. Retrain the tokeniser on different text and id 337 stands for some other piece of text, while the model still treats it as `apprentice was `. So a tokeniser's merges are frozen for the life of the model, and the tokeniser files are published together with the weights. The one safe change is to *add* tokens at the end, with new embedding rows, which then need training before they mean anything.

## What production tokenisers add

The sixty lines above are the real algorithm. Production tokenisers add:

*   **Pre-splitting.** Text is first cut into words, numbers and punctuation, and merges are only allowed inside a chunk. No token can cross a word boundary, so `d the ` cannot happen.
*   **The leading-space convention.** The space is attached to the front of the following word, so " mountain" is one token and a word in the middle of a sentence always looks the same.
*   **Speed.** Training counts pairs over a table of distinct words and their frequencies and updates the counts after each merge instead of recounting. Encoding is written in a compiled language.
*   **Variants.** Some tokenisers normalise Unicode first, and there are other ways of choosing the pieces (WordPiece and unigram tokenisers are the best known). The idea of a fixed vocabulary of frequent pieces is common to all.

The second example file trains a production library's byte-level BPE on the same corpus to the same vocabulary size. It does not run in the browser. Its results:

| | Ours (no pre-splitting) | Library (pre-split words) |
|---|---|---|
| First learned tokens | `e `, `he `, ` t`, ` the ` | `he`, ` t`, ` the`, ` a` |
| Longest tokens | phrases such as ` and the bridge ` | whole words such as ` apprentice` |
| Bytes per token, training corpus | 4.93 | 3.98 |
| Bytes per token, held-out text | 2.17 | 2.49 |

Our version compresses its own training text better, because it is free to memorise phrases, and compresses new text worse. Pre-splitting gives up the first to gain the second.

## Common mistakes, and how to know it is working

*   **Using a tokeniser other than the model's own.** The ids will be valid numbers and the output will be nonsense. Always load the tokeniser that was published with the model.
*   **Budgeting in words or characters.** Limits and costs are in tokens, and the ratio changes with the material: code, numbers, rare names and languages that were scarce in the tokeniser's training text all take more tokens per word than English prose. Count with the real tokeniser.
*   **Letting outside text create special tokens.** Encode user text as plain text, always.
*   **Judging compression on the training text.** As the table showed, it flatters.

You know a tokeniser is working when decoding the encoding gives back exactly the original for any input you can find, including accents, emoji, tabs and blank lines; when bytes per token on held-out text from every language and format you care about is acceptable; and when common words are single tokens.

When not to build one: when you fine-tune or run an existing model you must use its tokeniser, with no exceptions. Training your own is for training a model from scratch. For small experiments, the character tokens of Lesson 39 remain a perfectly good choice.

## Where this leads

Our explorer now has an interpreter, and knows its habits. An interpreter needs something to interpret. Lesson 60 goes to find the text itself: where a training corpus comes from, how it is cleaned, and how duplicates are found and removed.

---

*"Before the model reads a word, someone has already decided where every word is cut."*

**End of Lesson 59**

---
