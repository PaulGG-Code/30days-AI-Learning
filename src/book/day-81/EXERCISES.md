These exercises practise telling a valid output from a correct one, designing a schema that does not force a model to guess, and building the mask yourself.

## Exercise 1: The invoices that were all in dollars

A company extracts data from scanned invoices with constrained decoding. The schema is: `vendor` (text), `total` (number), `currency` (one of `"USD"`, `"EUR"`, `"GBP"`). Since the constraint was added, parse failures have been zero and the team has removed its old validation code. An audit then finds invoices issued in Japanese yen recorded as `"USD"` with the yen amount as the total: 150,000 yen booked as 150,000 dollars. Explain how a system with no parse failures produced this, and give three changes you would make.

<details>
<summary>Show answer</summary>

Constrained decoding guarantees form. At the `currency` step the grammar allowed three tokens, and the mask set every other token's logit to minus infinity. On a yen invoice the model's probability was mostly on "JPY", which was removed. The softmax then spread everything over the three legal values in whatever small proportions the model had given them, and one was chosen. The result is a perfectly valid record that the model did not believe. This is the lesson's "windy" case: before the constraint, such an invoice would have failed validation and been looked at by someone; after it, the failure became silent. The `total` field compounds it: the number was copied faithfully, so nothing looks odd until the currency is applied.

Changes:

1.  **Give the schema an honest way out.** Add `"OTHER"` to the enum, or better, make `currency` free text limited to a three-letter code and add a nullable field for anything unclear. The model must be able to say "none of these" without inventing an answer.
2.  **Put validation back.** The grammar cannot know business rules: is this a currency we accept, is the total plausible for this vendor, does it match the sum of the line items. Parse success is not validation.
3.  **Watch the mask.** Log, for each constrained step, how much probability the mask removed. The yen invoices would have stood out as records where the `currency` step lost nearly all of it. Send those to a person.
4.  **Measure accuracy, not validity.** Keep a labelled set of invoices, including unusual ones (other currencies, credit notes, handwritten totals), and score the extracted fields against it (lesson 44). "Zero parse failures" was the wrong number to celebrate.

</details>

## Exercise 2: The tutor that stopped showing its work

A maths tutoring app asks a model to solve word problems. It used to accept free text and pick the final number out of it with fragile code. To make parsing reliable, the team now constrains the output to `{"answer": <number>, "explanation": "<text>"}`. Parsing never fails any more, but accuracy on a set of 300 problems has fallen noticeably, and the explanations sometimes argue for a different number from the one in `answer`. What is going on, and how would you get reliable parsing without the loss?

<details>
<summary>Show answer</summary>

Generation runs left to right, and each field is written with only the earlier text in view. The schema puts `answer` first, so the model must commit to a number as its very first act, before it has written a single step of working. For a multi-step word problem that is a guess. The `explanation` then comes after the answer and cannot change it. Sometimes the model works the problem properly in the explanation and arrives somewhere else, which is why the two disagree. Under free text the model had reasoned first and stated the number last, and the old code, fragile as it was, read the number that the reasoning had produced.

Fixes, either of which keeps the parsing guarantee:

1.  **Reorder the schema.** Put the free-text field first and the answer last: `{"working": "<text>", "answer": <number>}`. Now the constrained output still lets the model think before it commits. Field order is part of the design.
2.  **Two steps.** Let the model solve the problem in unconstrained text. Then make a second, constrained call whose only job is to extract the final number from that text into the schema. This costs a second call and keeps the solving step completely free of the format.

Also check two things. Give the output enough room: if `working` is cut off by the length limit, the record is incomplete and the answer never appears. And measure: run the 300 problems under the old free-text setup, the answer-first schema and the fixed version, and compare accuracy (lesson 44). The size of this effect varies from model to model, so the measurement, not the argument, should decide.

</details>

## Exercise 3: Mask the logits yourself

Open the "Run it" tab and pick `exercise_3_mask_the_logits.py` from the file list. It contains the lesson's toy model and state machine, and a `sample_constrained` that is a placeholder: it samples freely, so both lines of output report about half of the records valid. Complete the two TODOs so that each step samples only among the tokens that are legal in the current state, and records the largest share of probability the mask removed. You are done when constrained sampling gives 1000 of 1000 valid.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 81, Exercise 3: Mask the logits yourself

The lesson's toy model and state machine are below. Free sampling gives a
valid record about half the time. Write the constrained sampler: at each step
keep only the tokens that are legal in the current state, sample among them,
and move the machine to its next state.
"""
import numpy as np

VOCAB = ["<start>", "<end>", "{", "}", ":", ",", '"camp"', '"weather"', "0", "1", "2", "3", "4", "5", "6",
         "7", "8", "9", '"clear"', '"snow"', '"storm"', '"windy"', "Sure", "!"]
V = len(VOCAB)
ID = {token: i for i, token in enumerate(VOCAB)}

# --- The lesson's toy model: a trigram table counted from 600 sloppy log entries ------------
def write_entry(rng):
    camp = str(rng.integers(1, 31))
    weather = rng.choice(['"clear"', '"snow"', '"storm"', '"windy"'], p=[0.30, 0.25, 0.15, 0.30])
    tokens = ["{", '"camp"', ":"] + list(camp) + [",", '"weather"', ":", weather, "}"]
    if rng.random() < 0.10:
        tokens = ["Sure", ":"] + tokens
    if rng.random() < 0.06:
        tokens.remove(",")
    if weather == '"storm"' and rng.random() < 0.5:
        tokens.append("!")
    return ["<start>", "<start>"] + tokens + ["<end>"]

rng = np.random.default_rng(0)
counts = np.zeros((V, V, V))
for _ in range(600):
    ids = [ID[t] for t in write_entry(rng)]
    for a, b, c in zip(ids, ids[1:], ids[2:]):
        counts[a, b, c] += 1
table = (counts + 0.02) / (counts + 0.02).sum(axis=-1, keepdims=True)

def model_logits(tokens):
    return np.log(table[tokens[-2], tokens[-1]])

def softmax(logits):
    e = np.exp(logits - logits.max())
    return e / e.sum()

def draw(probs, rng):
    return min(int(probs.cumsum().searchsorted(rng.random())), V - 1)

# --- The lesson's state machine -----------------------------------------------------------------
DIGITS = "0123456789"
MACHINE = {
    "start":        {"{": "key 1"},
    "key 1":        {'"camp"': "colon 1"},
    "colon 1":      {":": "first digit"},
    "first digit":  {d: "after digit" for d in DIGITS[1:]},
    "after digit":  {**{d: "comma" for d in DIGITS}, ",": "key 2"},
    "comma":        {",": "key 2"},
    "key 2":        {'"weather"': "colon 2"},
    "colon 2":      {":": "value"},
    "value":        {w: "close" for w in ('"clear"', '"snow"', '"storm"')},
    "close":        {"}": "end"},
    "end":          {"<end>": "done"},
}

def is_valid(tokens):
    state = "start"
    for token in tokens:
        if state == "done" or VOCAB[token] not in MACHINE[state]:
            return False
        state = MACHINE[state][VOCAB[token]]
    return state == "done"

def sample_free(rng, max_tokens=20):
    tokens = [ID["<start>"], ID["<start>"]]
    while len(tokens) < max_tokens + 2 and tokens[-1] != ID["<end>"]:
        tokens.append(draw(softmax(model_logits(tokens)), rng))
    return tokens[2:]

def sample_constrained(rng):
    """Returns (tokens, the largest share of probability the mask removed at any step)."""
    tokens, state, worst = [ID["<start>"], ID["<start>"]], "start", 0.0
    while state != "done":
        logits = model_logits(tokens)
        legal = np.array([VOCAB[i] in MACHINE[state] for i in range(V)])   # True where allowed
        worst = max(worst, 1.0 - softmax(logits)[legal].sum())            # what the model wanted elsewhere
        logits = np.where(legal, logits, -np.inf)                          # mask
        token = draw(softmax(logits), rng)                                 # sample as usual
        tokens.append(token)
        state = MACHINE[state][VOCAB[token]]                               # advance the machine
    return tokens[2:], worst

N = 1000
rng = np.random.default_rng(1)
free = [sample_free(rng) for _ in range(N)]
print(f"free sampling:        {sum(is_valid(t) for t in free)} of {N} valid")
constrained = [sample_constrained(rng) for _ in range(N)]
print(f"constrained sampling: {sum(is_valid(t) for t, _ in constrained)} of {N} valid")
for tokens, worst in constrained[:4]:
    print(f"   {''.join(VOCAB[t] for t in tokens[:-1]):<32} largest share removed at one step: {worst:.1%}")
forced = np.mean([worst > 0.5 for _, worst in constrained])
print(f"records in which some step lost more than half the model's probability: {forced:.1%}")
```

```text
free sampling:        507 of 1000 valid
constrained sampling: 1000 of 1000 valid
   {"camp":28,"weather":"clear"}    largest share removed at one step: 29.2%
   {"camp":10,"weather":"snow"}     largest share removed at one step: 29.2%
   {"camp":13,"weather":"snow"}     largest share removed at one step: 29.2%
   {"camp":7,"weather":"clear"}     largest share removed at one step: 29.2%
records in which some step lost more than half the model's probability: 21.4%
```

The mask is three lines: find the legal tokens, set the rest to minus infinity, sample. The machine must then be advanced with the token that was actually chosen, or the next step's mask will be for the wrong state.

The last number is the one to think about. Every record loses 29.2% at the value step, where the model wanted "windy". About a fifth of the records also had a step where the mask removed more than half of the model's probability. Those are the storm entries: after `"storm"}` the model wanted an exclamation mark more often than not, and was made to stop. A record like that is valid, and it is also a record the model was pushed into. In a real system, steps like these are the ones to log.

</details>

## Exercise 4: When tokens are longer than one character

Open the "Run it" tab and pick `exercise_4_multi_character_tokens.py` from the file list. Here the grammar is defined over characters (as a trie, a tree of prefixes, built from all 297 valid records) and the vocabulary contains fragments such as `{"`, `":`, `sn` and `25`, as a real tokeniser's does. The "model" has random logits. As it stands, `walk` only understands single-character tokens, so records are spelled out one character at a time, at about 30 tokens each. Complete the TODO so that a token of any length is fed through the machine character by character. You are done when all 500 records are still valid, the average falls below 20 tokens, and the first line of output shows that both `{` and `{"` are legal at the start.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 81, Exercise 4: When tokens are longer than one character

In the lesson every token was exactly one piece of the grammar. Real tokens
are fragments of text whose boundaries ignore the grammar: one token can be
'{"' or '":' or half a word. So the grammar is defined over CHARACTERS, and a
token is legal if feeding its characters through the machine one at a time
never gets stuck.

Here the character-level machine is a trie (a tree of prefixes) built from all
297 valid records. The "model" knows nothing at all: its logits are random.
Constrained decoding still produces a valid record every time.
"""
import numpy as np

# --- Every valid record, and a character-level machine built from them ---------------------
RECORDS = ['{"camp":%d,"weather":"%s"}' % (n, w) for n in range(1, 100) for w in ("clear", "snow", "storm")]
ROOT = {}                                   # a state is a dict: {next character: next state}
for record in RECORDS:
    node = ROOT
    for ch in record:
        node = node.setdefault(ch, {})
    node["<end>"] = {}                      # a complete record may be followed by the end token

# --- A vocabulary of fragments, the way a real tokeniser has them: whole words, pieces of
# --- words, pieces that cross from one part of the record into the next, single characters ---
VOCAB = ["<end>", "{", "}", '"', ":", ",", '{"', '":', ',"', '":"', '"}', "camp", "ca", "mp", "weather",
         "wea", "ther", "clear", "cl", "ear", "snow", "sn", "ow", "storm", "st", "orm", "windy", "Sure",
         "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12", "20", "25"] + list("acehlmnoprstw")
V = len(VOCAB)

def walk(node, token):
    """Feed one token through the machine. Returns the state reached, or None if it is illegal here."""
    if token == "<end>":
        return node.get("<end>")
    for ch in token:                        # one character at a time
        node = node.get(ch)
        if node is None:                    # stuck: this token is not legal here
            return None
    return node

def legal_mask(node):
    return np.array([walk(node, token) is not None for token in VOCAB])

def generate(rng):
    """Constrained decoding with a model that knows nothing. Returns (text, number of tokens)."""
    node, text, n_tokens = ROOT, "", 0
    while True:
        logits = rng.normal(0, 2, V)                         # a "model" with random opinions
        logits = np.where(legal_mask(node), logits, -np.inf)
        probs = np.exp(logits - logits.max())
        token = VOCAB[min(int((probs / probs.sum()).cumsum().searchsorted(rng.random())), V - 1)]
        n_tokens += 1
        if token == "<end>":
            return text, n_tokens
        node, text = walk(node, token), text + token

# --- Which tokens are legal after a few prefixes? ------------------------------------------------
print("Legal next tokens after some prefixes:")
for prefix in ["", '{"camp":', '{"camp":1', '{"camp":12', '{"camp":7,"weather":"s', '{"camp":7,"weather":"snow']:
    node = ROOT
    for ch in prefix:
        node = node[ch]
    legal = [VOCAB[i] for i in np.flatnonzero(legal_mask(node))]
    print(f"   {prefix!r:<32} {' '.join(legal)}")

rng = np.random.default_rng(0)
results = [generate(rng) for _ in range(500)]
print(f"\n{sum(text in RECORDS for text, _ in results)} of {len(results)} records valid, "
      f"{np.mean([n for _, n in results]):.1f} tokens per record on average")
for text, n in results[:4]:
    print(f"   {text:<32} ({n} tokens)")
```

```text
Legal next tokens after some prefixes:
   ''                               { {"
   '{"camp":'                       1 2 3 4 5 6 7 8 9 10 12 20 25
   '{"camp":1'                      , ," 0 1 2 3 4 5 6 7 8 9
   '{"camp":12'                     , ,"
   '{"camp":7,"weather":"s'         n t
   '{"camp":7,"weather":"snow'      " "}

500 of 500 records valid, 18.5 tokens per record on average
   {"camp":25,"weather":"clear"}    (22 tokens)
   {"camp":82,"weather":"clear"}    (18 tokens)
   {"camp":25,"weather":"snow"}     (18 tokens)
   {"camp":25,"weather":"clear"}    (18 tokens)
```

Three things to notice. A token can cross a boundary of the grammar: `{"` covers the opening brace and the start of the first key, `,"` ends the number and opens the next key, and `"}` closes the value and the record. A token-by-token machine like the lesson's could not have expressed those. After `{"camp":1` the tokens `10`, `12`, `20` and `25` are not legal, although each is made of legal digits: they would make a three-digit number. Only the walk, character by character, finds that out. And the legal set depends on the exact prefix: after `"s` only `n` and `t` remain.

The model here knows nothing, and every record is still valid. That is the guarantee, and also its limit: the camp numbers and the weather are random. The grammar supplied the form and the model was supposed to supply the content.

This `walk` is called for every vocabulary token at every step. With 55 tokens that is nothing; with a real vocabulary it would be slow, which is why published implementations work out the legal tokens for each state once, in advance.

</details>
