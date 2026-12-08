"""
Lesson 54 Example: Entropy, cross-entropy and compression, in numpy

  1. surprise: -log(p), in bits and in nats
  2. entropy: the average surprise of a source
  3. a code whose word lengths ARE the surprises: prediction as compression
  4. cross-entropy and KL divergence: the price of a wrong model
  5. a language model's loss is a cross-entropy: perplexity, bits per character
  6. temperature and entropy

Sections 1 to 4 use one tiny source of four tokens. Section 5 uses a small
text and two character models (the counting models of Lesson 39).
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# --- 1. Surprise ----------------------------------------------------------------------
print("1. Surprise = -log(probability)")
print("   probability    bits (log base 2)    nats (natural log)")
for prob in (1.0, 0.5, 0.25, 0.1, 0.01, 0.001):
    print(f"   {prob:>11}    {-np.log2(prob) + 0.0:>17.3f}    {-np.log(prob) + 0.0:>18.3f}")
print(f"   two independent events add: -log2(0.5 * 0.25) = {-np.log2(0.5 * 0.25):.0f} = 1 + 2 bits.   1 nat = {1 / np.log(2):.4f} bits")

# --- 2. Entropy: the average surprise ---------------------------------------------------
def entropy(p):
    """Average surprise, in bits, of a source that emits outcome i with probability p[i]."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]                                   # an outcome that never happens adds nothing
    return -(p * np.log2(p)).sum()

print("\n2. Entropy, in bits")
print(f"   fair coin {entropy([0.5, 0.5]):.3f}   coin that lands heads 90% {entropy([0.9, 0.1]):.3f}"
      f"   coin that always lands heads {entropy([1.0, 0.0]) + 0.0:.3f}   fair 8-sided die {entropy(np.full(8, 1 / 8)):.3f}")
tokens = ["the", "a", "map", "river"]
p = np.array([0.5, 0.25, 0.125, 0.125])            # the true source for sections 1 to 4
message = rng.choice(4, size=10_000, p=p)          # 10,000 tokens drawn from it
print(f"   source {dict(zip(tokens, p.tolist()))}")
print(f"   surprise of each token: {-np.log2(p)} bits   entropy = {entropy(p):.3f} bits per token")
print(f"   average surprise of 10,000 sampled tokens: {np.mean(-np.log2(p[message])):.3f} bits")

# --- 3. A code built from the surprises ---------------------------------------------------
print("\n3. A code: give each token a word of length -log2(p) bits")
code = {"the": "0", "a": "10", "map": "110", "river": "111"}           # no word starts another word
fixed = {"the": "00", "a": "01", "map": "10", "river": "11"}            # the obvious 2-bit code

def encode(indices, codebook):
    return "".join(codebook[tokens[i]] for i in indices)

def decode(bits, codebook):
    words, out, current = {v: k for k, v in codebook.items()}, [], ""
    for bit in bits:
        current += bit
        if current in words:                       # a complete word: emit it and start again
            out.append(words[current])
            current = ""
    return out

first = message[:16]
print(f"   message: {' '.join(tokens[i] for i in first)}")
print(f"   encoded: {encode(first, code)}   ({len(encode(first, code))} bits; the 2-bit code needs {len(encode(first, fixed))})")
print(f"   decodes back to the same message: {decode(encode(first, code), code) == [tokens[i] for i in first]}")
bits_used = len(encode(message, code))
print(f"   all 10,000 tokens: {bits_used:,} bits = {bits_used / 10_000:.3f} per token   (2-bit code: {len(encode(message, fixed)):,};"
      f" entropy says no code can average below {entropy(p):.3f})")

# --- 4. Cross-entropy and KL divergence ------------------------------------------------------
def cross_entropy(p, q):
    """Average surprise, in bits, when outcomes come from p but we predict with q."""
    return -(p * np.log2(q)).sum()

def kl(p, q):
    """Extra bits per outcome paid for using q when the truth is p. Never negative."""
    return (p * np.log2(p / q)).sum()

print("\n4. The same source, predicted with the wrong model q")
print("   model q                                 cross-entropy H(p, q)   = entropy H(p)   + KL(p || q)")
models = {"q = p, the truth":           p,
          "uniform, knows nothing":     np.full(4, 0.25),
          "reversed, has it backwards": p[::-1],
          "overconfident in 'the'":     np.array([0.97, 0.01, 0.01, 0.01])}
for name, q in models.items():
    print(f"   {name:<28} {str(q.tolist()):<28} {cross_entropy(p, q):>6.3f}   {entropy(p):>14.3f}   {kl(p, q) + 0.0:>12.3f}")
backwards = {"the": "111", "a": "110", "map": "10", "river": "0"}      # the code that suits the reversed model
print(f"   measured: the code built for the reversed model costs {len(encode(message, backwards)) / 10_000:.3f} bits per token on our message")
q = models["overconfident in 'the'"]
print(f"   KL is not symmetric: KL(p || q) = {kl(p, q):.3f} bits, KL(q || p) = {kl(q, p):.3f} bits")

# --- 5. A language model's loss is a cross-entropy -----------------------------------------------
print("\n5. Two character models, scored on text they were not built from")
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
ids = np.array([chars.index(c) for c in text])
split = int(0.8 * len(ids))
train, val = ids[:split], ids[split:]              # the model is built from `train` and scored on `val`

unigram = np.bincount(train, minlength=V) + 0.1    # how often each character occurs (plus a pseudo-count)
unigram = unigram / unigram.sum()
counts = np.full((V, V), 0.1)                      # counts[a, b]: how often b follows a (Lesson 39)
np.add.at(counts, (train[:-1], train[1:]), 1)
bigram = counts / counts.sum(axis=1, keepdims=True)

n = len(val) - 1                                   # characters predicted: every one after the first
losses = {"uniform over the characters": np.full(n, np.log(V)),
          "unigram (how common it is)":  -np.log(unigram[val[1:]]),
          "bigram (given the last one)": -np.log(bigram[val[:-1], val[1:]])}
print(f"   {len(train)} characters to build the models, {n} held-out characters to predict, {V} distinct characters")
print("   model                          loss (nats)   perplexity   bits per character   bits for the held-out text")
print(f"   {'no model: 8 bits a character':<30} {'':>11}   {'':>10}   {8.0:>18.3f}   {8 * n:>26,}")
for name, surprises in losses.items():
    loss = surprises.mean()                        # the cross-entropy loss, exactly as in training
    print(f"   {name:<30} {loss:>11.3f}   {np.exp(loss):>10.2f}   {loss / np.log(2):>18.3f}   {surprises.sum() / np.log(2):>26,.0f}")
own_entropy = np.mean([entropy(bigram[c]) for c in val[:-1]])         # how unsure the model SAYS it is
print(f"   the bigram model's own average entropy on that text: {own_entropy:.3f} bits (its loss was"
      f" {losses['bigram (given the last one)'].mean() / np.log(2):.3f}); on the text it was built from:"
      f" loss {np.mean(-np.log2(bigram[train[:-1], train[1:]])):.3f}")
print(f"   a loss of 2.3 nats: perplexity {np.exp(2.3):.1f}, {2.3 / np.log(2):.2f} bits per token")

# --- 6. Temperature and entropy --------------------------------------------------------------------
print("\n6. Temperature: the bigram model's distribution for the character after 'e'")
logits = np.log(bigram[chars.index("e")])
temperatures = np.array([0.1, 0.5, 1.0, 2.0, 5.0, 100.0])
entropies = []
for T in temperatures:
    scaled = np.exp(logits / T - (logits / T).max())
    dist = scaled / scaled.sum()                   # softmax(logits / T)
    entropies.append(entropy(dist))
    print(f"   T = {T:>5}: entropy {entropies[-1]:.3f} bits   most likely character {chars[dist.argmax()]!r} with probability {dist.max():.3f}")
print(f"   the ceiling is log2({V}) = {np.log2(V):.3f} bits: every character equally likely")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
heads = np.linspace(0.001, 0.999, 200)
axes[0].plot(heads, [entropy([h, 1 - h]) for h in heads])
axes[0].set_xlabel("probability of heads")
axes[0].set_ylabel("entropy (bits)")
axes[0].set_title("Entropy of a coin")
axes[1].semilogx(temperatures, entropies, marker="o")
axes[1].axhline(np.log2(V), linestyle="--", color="gray")
axes[1].set_xlabel("temperature")
axes[1].set_ylabel("entropy (bits)")
axes[1].set_title("Entropy of the next-character distribution")
plt.tight_layout()
plt.show()
