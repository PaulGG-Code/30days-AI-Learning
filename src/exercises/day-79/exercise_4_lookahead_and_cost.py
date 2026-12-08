"""
Lesson 79, Exercise 4: How far ahead should the draft look?

The lesson's table tried three lookahead lengths (gamma). Here you measure the
whole curve for the bigram draft, compare it with a simple formula, and find
the best gamma for a cheap, a medium and an expensive draft model.

The formula: if every checked token were accepted independently with the same
probability a, one target pass would yield on average
    1 + a + a**2 + ... + a**gamma   tokens
(the first token always arrives, accepted or corrected; the second needs the
first draft to be accepted; the third needs the first two; and so on).

The script runs as it is and already measures the acceptance rate and the
tokens per pass. The formula column, the time columns and the best gamma are
placeholders. Complete the three TODOs.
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
    table = np.full(V, 1.0 / V)
    for k in range(order + 1):
        counts = np.zeros((V,) * (k + 1))
        for i in range(k, len(ids)):
            counts[tuple(ids[i - k:i + 1])] += 1
        table = (counts + strength * table) / (counts.sum(axis=-1, keepdims=True) + strength)
    return lambda context: table[tuple(context[len(context) - order:])]

target, draft = ngram_model(2), ngram_model(1)
prompt = [word_id["crossed"], word_id["the"]]

def sample(probs, rng):
    return min(int(probs.cumsum().searchsorted(rng.random())), V - 1)

def speculative_round(context, gamma, rng):
    """The lesson's round. Returns (new tokens, number of drafted tokens accepted)."""
    drafted, q = [], []
    for _ in range(gamma):
        q.append(draft(context + drafted))
        drafted.append(sample(q[-1], rng))
    p = [target(context + drafted[:i]) for i in range(gamma + 1)]
    out = []
    for i in range(gamma):
        x = drafted[i]
        if rng.random() < min(1.0, p[i][x] / q[i][x]):
            out.append(x)
        else:
            residual = np.maximum(p[i] - q[i], 0.0)
            out.append(sample(residual / residual.sum(), rng))
            return out, i
    out.append(sample(p[gamma], rng))
    return out, gamma

def measure(gamma, n_tokens=1500):
    """Generate n_tokens. Returns (acceptance rate of checked tokens, tokens per target pass)."""
    rng = np.random.default_rng(3)
    context, passes, accepted, checked = list(prompt), 0, 0, 0
    while len(context) < len(prompt) + n_tokens:
        new, n_ok = speculative_round(context, gamma, rng)
        context += new
        passes += 1
        accepted += n_ok
        checked += min(n_ok + 1, gamma)
    return accepted / checked, (len(context) - len(prompt)) / passes

GAMMAS = list(range(1, 11))
DRAFT_COSTS = [0.02, 0.1, 0.3]                 # cost of one draft step, in target passes
print("                                              time per token when a draft step costs")
print("gamma   accepted   tokens per pass   formula   " + "   ".join(f"{c:<5}" for c in DRAFT_COSTS))
times = np.ones((len(GAMMAS), len(DRAFT_COSTS)))
for row, gamma in enumerate(GAMMAS):
    a, per_pass = measure(gamma)
    # TODO 1: the formula's prediction of tokens per pass: 1 + a + a**2 + ... + a**gamma.
    formula = 0.0                                # placeholder
    # TODO 2: fill times[row] with the time per token for each draft cost c.
    #         One round costs one target pass (1) plus gamma draft steps (gamma * c),
    #         and yields per_pass tokens. (The placeholder 1.00 is plain sampling.)
    print(f"{gamma:5d}   {a:8.1%}   {per_pass:15.2f}   {formula:7.2f}   " +
          "   ".join(f"{t:<5.2f}" for t in times[row]))
print("(plain sampling costs 1.00 per token)\n")
for col, c in enumerate(DRAFT_COSTS):
    # TODO 3: find the row with the smallest time in this column (np.argmin).
    best = 0                                     # placeholder
    print(f"draft step costs {c:<4}: best gamma = {GAMMAS[best]:2d}, time per token {times[best, col]:.2f}")
