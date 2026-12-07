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

The script runs as it is, but walk() only understands single-character tokens,
so every record is spelled out one character at a time. Complete the TODO.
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
    # TODO: feed the token's characters through the machine ONE AT A TIME:
    #         node = node.get(ch) for each character ch of the token.
    #       If any step gives None, the token is illegal here: return None.
    #       Otherwise return the state reached after the last character.
    #       The placeholder below only understands single-character tokens.
    return node.get(token) if len(token) == 1 else None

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
