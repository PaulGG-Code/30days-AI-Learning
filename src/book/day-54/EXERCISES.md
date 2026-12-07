These exercises practise reading losses as information: converting between nats, bits and perplexity, pricing a model that has gone stale, measuring what extra context is worth, and building a real code from a model's probabilities.

## Exercise 1: Reading a training log

A team is training a language model with a vocabulary of 32,000 tokens. Their log shows a loss of 10.37 at step 0 and a held-out loss of 3.20 near the end. Their tokeniser produces tokens that average 4.0 characters. All losses are in nats per token.

(a) Is the first number what you would expect, and why?

(b) Express the final held-out loss as a perplexity, in bits per token, and in bits per character.

(c) A second team reports "perplexity 12, so our model is twice as good". Their tokeniser produces tokens that average 2.5 characters. Who has the better model?

(d) In another run, the loss at step 0 is 11.9. What does that suggest?

<details>
<summary>Show answer</summary>

**(a)** Yes. An untrained model should give every token about the same probability, `1 / 32000`, and the surprise of that is `log(32000) = 10.37` nats. It is the cross-entropy of the uniform model, the "knows nothing" row of the lesson's table. Seeing it at step 0 is a quick check that the loss is computed correctly and that the model starts out unbiased.

**(b)** Perplexity: `exp(3.20) = 24.5`. On average the model is as unsure as if it were choosing among about 25 equally likely tokens, out of 32,000. Bits per token: `3.20 / log(2) = 4.62`. Bits per character: `4.62 / 4.0 = 1.15`.

**(c)** A perplexity of 12 is `log2(12) = 3.58` bits per token. Those tokens are shorter, so per character the second model costs `3.58 / 2.5 = 1.43` bits, against 1.15 for the first. The first team's model is the better predictor of text, by about a fifth, although its perplexity is twice as high. Perplexity counts choices *per token*, and a model with shorter tokens faces more, easier choices to cover the same text. Put the first model on the second team's scale and the gap is plain: 1.15 bits per character over 2.5 characters is 2.89 bits per token, a perplexity of 7.4. Before comparing any two losses, check that the tokens are the same, or convert both to bits per character (or per byte), and make sure both were measured on the same held-out text.

**(d)** A loss above `log(vocabulary size)` means the untrained model is doing *worse than knowing nothing*, which only happens when it is confidently wrong: the lesson's overconfident model had a higher cross-entropy (3.344 bits) than the uniform one (2.000). At step 0 that points to initial logits that are too large, so that the softmax is sharply peaked on arbitrary tokens. The usual cause is the scale of the initial weights in or before the last layer. Training will probably recover, after wasting its first steps unlearning random confidence, but it is a sign that the initialisation needs attention.

</details>

## Exercise 2: The status code that stopped being boring

A monitoring system records one of four status codes every second. In normal operation the distribution is OK 97%, WARN 1%, ERROR 1%, RETRY 1%. The records are stored with a fixed 2-bit code.

(a) What is the entropy of the source in normal operation, and what does it say about the 2-bit code?

(b) An engineer switches to the best possible code with one word per status, such as `OK = 0`, `WARN = 10`, `ERROR = 110`, `RETRY = 111`. The average is still far above the entropy. Why, and what kind of code would do better?

(c) During an incident, the distribution becomes OK 50%, ERROR 50%. Using a code ideally matched to *normal* operation (each status costing `-log2` of its normal probability), what is the cost per record now? What would a code matched to the incident cost? Name the gap, and say what the same effect looks like for a language model.

<details>
<summary>Show answer</summary>

**(a)** `-(0.97 * log2(0.97) + 3 * 0.01 * log2(0.01)) = 0.97 * 0.044 + 0.03 * 6.644 = 0.242` bits per record. The source is highly predictable, so each record carries very little information. The 2-bit code spends more than eight times what is needed: about 88% of the storage holds no information.

**(b)** With that code the average is `0.97 * 1 + 0.01 * 2 + 0.02 * 3 = 1.05` bits, more than four times the entropy. The obstacle is that a code word cannot be shorter than one bit, while the ideal cost of an OK is `-log2(0.97) = 0.044` bits. A code that gives each record its own word can never average below 1 bit, whatever the distribution.

To do better, stop coding one record at a time. Code long blocks or runs ("the next 300 records are OK"), or use arithmetic coding, which encodes a whole sequence as a single number and can in effect spend a fraction of a bit on each record. Either way the average can approach 0.242 bits. This is why the lesson said that arithmetic coding, not a per-symbol code, is what reaches the ideal total.

**(c)** With the code matched to normal operation, an OK costs 0.044 bits and an ERROR costs `-log2(0.01) = 6.644` bits. During the incident each occurs half the time: `0.5 * 0.044 + 0.5 * 6.644 = 3.344` bits per record. That number is the cross-entropy between the incident distribution `p` and the normal-operation model `q`. A code matched to the incident would cost its entropy, exactly 1 bit. The gap, 2.344 bits per record, is the KL divergence `KL(p || q)`: the price of a model that has gone stale. Storage that was planned at a quarter of a bit per record is suddenly taking fourteen times as much, at exactly the moment when the system is busiest.

For a language model, `q` is what it learned from its training text and `p` is the text it now meets. When the two differ (a new domain, a different language, events after the training data ends), the loss on the new text rises by the KL divergence between them. A jump in held-out loss on new data is therefore a measure of how far the data has moved from what the model knows. It is the reason a model is evaluated on text like the text it will actually meet, and one reason for the fine-tuning of Lesson 42.

</details>

## Exercise 3: How much context is a bit worth?

Open the "Run it" tab and pick `exercise_3_context_in_bits.py` from the file list. The lesson scored a model that sees no previous characters and one that sees one. Complete the TODOs: write a single function `bits_per_character(order, sequence)` that builds a counting model from the training text using `order` previous characters as context (with a pseudo-count of 0.01) and returns the average surprise in bits on any sequence; print a table for contexts of 0 to 5 characters on both the training text and the held-out text; and report the best context length for held-out text. You are done when the training column falls all the way down and the held-out column falls and then rises. Before running, predict where the turn will come.

<details>
<summary>Show answer</summary>

```python
import numpy as np

text = ("the explorer left the hut at dawn and followed the river north. the path was steep and the stones were wet. "
        "at the first bend the river ran fast and the explorer rested on a flat stone. the map showed a bridge near "
        "the old mill. the bridge was there but the mill was not. the explorer crossed the bridge and the path "
        "turned east into the trees. the trees were tall and the light was thin. near the top of the hill the trees "
        "ended and the wind was strong. the explorer sat on the hill and studied the map. the next hut was in the "
        "far valley. the path to the valley ran down the other side of the hill and then along a stream. the stream "
        "was small and the water was clear. the explorer filled the bottle at the stream and went on. the sun was "
        "low when the path reached the valley floor. there was a hut at the end of the path and there was smoke "
        "from the hut. the keeper of the hut had seen the explorer on the hill. there was hot soup and a seat near "
        "the fire. the explorer showed the keeper the map and the keeper marked the path to the north pass. the "
        "pass was high and the snow was near. the explorer thanked the keeper and went to rest. at dawn the wind "
        "had ended and the sun was on the snow. the explorer left the hut and followed the marked path to the pass.")
chars = sorted(set(text))
V = len(chars)
ids = [chars.index(c) for c in text]
split = int(0.8 * len(ids))
train, val = ids[:split], ids[split:]              # build the model from `train`, score it on `val`
print(f"{len(train)} training characters, {len(val)} held-out characters, {V} distinct characters")
print(f"knowing nothing: log2({V}) = {np.log2(V):.3f} bits per character")

# TODO 1: one function for any context length
def bits_per_character(order, sequence, pseudo_count=0.01):
    counts = {}
    for i in range(order, len(train)):                    # a) count in the training text only
        context = tuple(train[i - order:i])
        if context not in counts:
            counts[context] = np.zeros(V)
        counts[context][train[i]] += 1
    surprises = []
    for i in range(order, len(sequence)):                 # b) score the sequence
        seen = counts.get(tuple(sequence[i - order:i]), np.zeros(V)) + pseudo_count
        surprises.append(-np.log2(seen[sequence[i]] / seen.sum()))
    return np.mean(surprises), len(counts)                # c) average surprise (and the table size)

# TODO 2: the table
print("\ncharacters of context   bits/char on training text   bits/char on held-out text   distinct contexts")
held_out = {}
for order in range(6):
    train_bits, n_contexts = bits_per_character(order, train)
    held_out[order], _ = bits_per_character(order, val)
    print(f"{order:>21}   {train_bits:>26.3f}   {held_out[order]:>26.3f}   {n_contexts:>17}")

# TODO 3: the best context length for text the model has not seen
best = min(held_out, key=held_out.get)
total = held_out[best] * (len(val) - best)
print(f"\nbest on held-out text: {best} characters of context, {held_out[best]:.3f} bits per character")
print(f"the {len(val) - best} characters it predicts would take {total:.0f} bits, against {8 * (len(val) - best)} at 8 bits each")
```

```text
1010 training characters, 253 held-out characters, 25 distinct characters
knowing nothing: log2(25) = 4.644 bits per character

characters of context   bits/char on training text   bits/char on held-out text   distinct contexts
                    0                        3.855                        3.875                   1
                    1                        2.476                        2.758                  25
                    2                        1.329                        2.416                 169
                    3                        0.755                        2.208                 373
                    4                        0.611                        2.383                 514
                    5                        0.582                        2.716                 609

best on held-out text: 3 characters of context, 2.208 bits per character
the 250 characters it predicts would take 552 bits, against 2000 at 8 bits each
```

On the training text, more context always helps: from 3.86 bits per character with none to 0.58 with five. If that column were the whole story, we would conclude that the text has almost no uncertainty left in it.

The held-out column tells the truth. It improves up to three characters of context (2.21 bits) and then gets worse. The last column shows why. With five characters of context there are 609 distinct contexts in a training text of 1,010 characters, so most contexts were seen once or twice. The model has memorised what followed each one. In new text it meets contexts it has never seen, where it knows nothing, and familiar contexts followed by a different character, where its near-certainty is punished at a rate of several bits each. A training loss far below the held-out loss is the model compressing its own training data, which is memory, not prediction.

So the answer to "how much is context worth?" depends on how much data there is to learn from. With a thousand characters, three characters of context is all that can be used. A counting model needs a separate table row for every context, and the number of possible contexts multiplies by 25 with each extra character. Lesson 39 met this wall, and the neural models that followed are, in these terms, ways to use long contexts without needing to have seen each one exactly. (The pseudo-count matters too: it is the model's stated belief about unseen events. The lesson used 0.1, which gives 2.726 bits with one character of context where 0.01 gives 2.758.)

</details>

## Exercise 4: Build the code

Open the "Run it" tab and pick `exercise_4_build_the_code.py` from the file list. It builds the unigram character model from the lesson's text and encodes the held-out text with a fixed 5-bit code. Complete the TODOs: write Huffman's algorithm, which repeatedly merges the two least probable entries; print the code words of the most and least common characters next to their surprises; encode and decode the held-out text with it; and compare the expected word length with the entropy of the model. You are done when the round trip prints `True`, the Huffman code is far below 5 bits per character, and the expected length lies between the entropy and the entropy plus one.

<details>
<summary>Show answer</summary>

```python
import heapq
import numpy as np

text = ("the explorer left the hut at dawn and followed the river north. the path was steep and the stones were wet. "
        "at the first bend the river ran fast and the explorer rested on a flat stone. the map showed a bridge near "
        "the old mill. the bridge was there but the mill was not. the explorer crossed the bridge and the path "
        "turned east into the trees. the trees were tall and the light was thin. near the top of the hill the trees "
        "ended and the wind was strong. the explorer sat on the hill and studied the map. the next hut was in the "
        "far valley. the path to the valley ran down the other side of the hill and then along a stream. the stream "
        "was small and the water was clear. the explorer filled the bottle at the stream and went on. the sun was "
        "low when the path reached the valley floor. there was a hut at the end of the path and there was smoke "
        "from the hut. the keeper of the hut had seen the explorer on the hill. there was hot soup and a seat near "
        "the fire. the explorer showed the keeper the map and the keeper marked the path to the north pass. the "
        "pass was high and the snow was near. the explorer thanked the keeper and went to rest. at dawn the wind "
        "had ended and the sun was on the snow. the explorer left the hut and followed the marked path to the pass.")
chars = sorted(set(text))
V = len(chars)
split = int(0.8 * len(text))
train, val = text[:split], text[split:]            # the code is built from `train` and used on `val`

counts = {c: train.count(c) + 0.1 for c in chars}  # unigram model with a pseudo-count, as in the lesson
total = sum(counts.values())
prob = {c: counts[c] / total for c in chars}

def encode(message, codebook):
    return "".join(codebook[c] for c in message)

def decode(bits, codebook):
    words, out, current = {v: k for k, v in codebook.items()}, [], ""
    for bit in bits:
        current += bit
        if current in words:
            out.append(words[current])
            current = ""
    return "".join(out)

# --- The code to beat: every character gets the same number of bits ------------------
width = int(np.ceil(np.log2(V)))                   # 25 characters need 5 bits
fixed = {c: format(i, f"0{width}b") for i, c in enumerate(chars)}
print(f"fixed code: {width} bits per character, {len(encode(val, fixed)):,} bits for the {len(val)} held-out characters")
print(f"   round trip works: {decode(encode(val, fixed), fixed) == val}")
ideal = sum(-np.log2(prob[c]) for c in val)        # the sum of surprises under the unigram model
print(f"ideal under the unigram model: {ideal:,.0f} bits = {ideal / len(val):.3f} per character (not a whole number of bits each)")

# TODO 1: Huffman's algorithm
def huffman(prob):
    heap = [(p, i, {c: ""}) for i, (c, p) in enumerate(prob.items())]
    heapq.heapify(heap)
    tie_breaker = len(heap)
    while len(heap) > 1:
        p0, _, words0 = heapq.heappop(heap)               # the two least probable groups
        p1, _, words1 = heapq.heappop(heap)
        merged = {c: "0" + w for c, w in words0.items()}
        merged.update({c: "1" + w for c, w in words1.items()})
        heapq.heappush(heap, (p0 + p1, tie_breaker, merged))
        tie_breaker += 1
    return heap[0][2]

code = huffman(prob)

# TODO 2: common characters get short words
by_prob = sorted(chars, key=lambda c: -prob[c])
print("\ncharacter   probability   surprise (bits)   code word")
for c in by_prob[:3] + by_prob[-3:]:
    print(f"{c!r:>9}   {prob[c]:>11.4f}   {-np.log2(prob[c]):>15.2f}   {code[c]}")

# TODO 3: use it on the held-out text
bits = encode(val, code)
print(f"\nHuffman code: {len(bits):,} bits = {len(bits) / len(val):.3f} per character")
print(f"   round trip works: {decode(bits, code) == val}")
print(f"   fixed code {width}.000   Huffman {len(bits) / len(val):.3f}   ideal {ideal / len(val):.3f}")

# TODO 4: expected length against entropy
expected_length = sum(prob[c] * len(code[c]) for c in chars)
entropy = -sum(prob[c] * np.log2(prob[c]) for c in chars)
print(f"\nunder the model itself: entropy {entropy:.3f}  <=  expected Huffman word length {expected_length:.3f}"
      f"  <  entropy + 1 = {entropy + 1:.3f}")
```

```text
fixed code: 5 bits per character, 1,265 bits for the 253 held-out characters
   round trip works: True
ideal under the unigram model: 980 bits = 3.875 per character (not a whole number of bits each)

character   probability   surprise (bits)   code word
      ' '        0.2036              2.30   00
      'e'        0.1394              2.84   101
      't'        0.1058              3.24   011
      'k'        0.0040              7.95   11000100
      'c'        0.0031              8.35   10000100
      'y'        0.0031              8.35   10000101

Huffman code: 991 bits = 3.917 per character
   round trip works: True
   fixed code 5.000   Huffman 3.917   ideal 3.875

under the model itself: entropy 3.860  <=  expected Huffman word length 3.888  <  entropy + 1 = 4.860
```

Each word's length is close to its character's surprise: the space, at 2.30 bits, gets a 2-bit word; "e" and "t", at about 3 bits, get 3-bit words; the rarest letters, at about 8 bits, get 8-bit words. The algorithm never computes a logarithm. It only keeps merging the two least probable groups, and each merge adds one bit to every word in them, so a rare character, merged early and often, ends up with a long word. The rule "cost equals `-log2(p)`" comes out of it, rounded to whole bits.

On the held-out text the Huffman code needs 991 bits, against 1,265 for the fixed code and an ideal of 980 for this model. The decoder recovers the text exactly, with no separators between words, because no word is the start of another.

The last line is the guarantee: under the model's own distribution, the expected word length (3.888 bits) is at least the entropy (3.860) and less than the entropy plus one. Here the rounding to whole bits costs under 0.03 bits per character. It costs most when one outcome is very likely, as exercise 2 showed, and that is what arithmetic coding fixes.

Two limits are worth stating. The code is only as good as the model behind it: this one knows how common each character is and nothing else, so it cannot reach the 2.2 bits of exercise 3, let alone the roughly one bit per character that English allows. A better compressor is a better predictor, in this case one that uses context and so needs a different code after every context. And a real compressor must also get the code table, or the model, to the receiver; for 25 characters that is negligible, but it is the reason a large neural network makes an impractical general-purpose compressor in spite of its excellent predictions.

</details>
