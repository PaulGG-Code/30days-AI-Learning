"""
Lesson 79, Exercise 3: Greedy speculative decoding

With greedy decoding (always take the most likely token) the accept/reject rule
becomes very simple: a drafted token is accepted if it is exactly the token the
target would have chosen. The output must then be IDENTICAL to plain greedy
decoding with the target, token for token, using fewer target passes.

Target = trigram model, draft = bigram model, both counted from the sentences
below (the same toy models as the lesson).

The script runs as it is, but speculative_greedy is a placeholder that calls
plain greedy decoding, so it saves nothing. Complete the TODOs.
"""
import numpy as np

CORPUS = """
the explorer crossed the old bridge . the apprentice followed the river .
the explorer found the map . the apprentice carried the lantern .
the explorer followed the old path and found the river .
the apprentice crossed the river and found the old map .
the explorer carried the map and the lantern . the old bridge crossed the river .
the apprentice found the path . the explorer followed the apprentice .
the old path followed the river . the explorer crossed the river and followed the path .
the apprentice carried the old lantern and followed the explorer .
the explorer found the old bridge and crossed the river .
the apprentice found the lantern . the explorer carried the old map .
the path crossed the old bridge . the apprentice followed the old path .
""".split()
vocab = sorted(set(CORPUS))
V = len(vocab)
word_id = {w: i for i, w in enumerate(vocab)}
ids = [word_id[w] for w in CORPUS]

def ngram_model(order, strength=0.5):
    """A model that looks at the previous `order` tokens. Returns context -> probabilities."""
    table = np.full(V, 1.0 / V)
    for k in range(order + 1):
        counts = np.zeros((V,) * (k + 1))
        for i in range(k, len(ids)):
            counts[tuple(ids[i - k:i + 1])] += 1
        table = (counts + strength * table) / (counts.sum(axis=-1, keepdims=True) + strength)
    return lambda context: table[tuple(context[len(context) - order:])]

target, draft = ngram_model(2), ngram_model(1)

def plain_greedy(prompt, n_tokens):
    """One target pass per token. Returns (tokens, target passes)."""
    context = list(prompt)
    for _ in range(n_tokens):
        context.append(int(np.argmax(target(context))))
    return context[len(prompt):], n_tokens

def speculative_greedy(prompt, n_tokens, gamma=4):
    """Draft gamma tokens greedily, check them with one target pass. Returns (tokens, target passes)."""
    # TODO 1: start from context = list(prompt) and passes = 0, and repeat until
    #         n_tokens new tokens exist:
    #           a) let the DRAFT write gamma tokens greedily, each one conditioned on
    #              the context plus the tokens drafted so far:
    #                  int(np.argmax(draft(context + drafted)))
    #           b) one target pass: build the list `wanted` of the TARGET's greedy
    #              choice at each of the gamma drafted positions and one position
    #              more (gamma + 1 entries). wanted[i] is conditioned on
    #              context + drafted[:i]. Add 1 to passes.
    #           c) count how many drafted tokens, from the start, equal wanted.
    #              Stop counting at the first mismatch.
    #           d) append the accepted drafts and then ONE token from the target:
    #              wanted[number accepted].
    # TODO 2: return the first n_tokens new tokens and the number of target passes.
    return plain_greedy(prompt, n_tokens)                        # placeholder: no speculation

N_TOKENS = 12
prompts = [("the", "explorer"), ("the", "apprentice"), ("the", "old"), ("crossed", "the"), ("and", "found")]
same, plain_total, spec_total = True, 0, 0
for words in prompts:
    prompt = [word_id[w] for w in words]
    a, passes_a = plain_greedy(prompt, N_TOKENS)
    b, passes_b = speculative_greedy(prompt, N_TOKENS)
    same = same and a == b
    plain_total += passes_a
    spec_total += passes_b
    print(f"{' '.join(words):<15} | plain:       {' '.join(vocab[t] for t in a)}")
    print(f"{'':<15} | speculative: {' '.join(vocab[t] for t in b)}   ({passes_b} target passes)")
print(f"\nidentical output for every prompt: {same}")
print(f"target passes: plain {plain_total}, speculative {spec_total} "
      f"({plain_total / spec_total:.1f} times fewer)")
