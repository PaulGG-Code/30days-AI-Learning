"""
Lesson 79 Example: Speculative decoding on toy next-token models

A large "target" model is slow. A small "draft" model is fast but less good.
Speculative decoding lets the draft guess several tokens ahead, has the target
check all of them in ONE pass, and uses an accept/reject rule that makes the
final text follow exactly the target's distribution, as if the draft had never
been there.

Here both models are n-gram tables counted from a few sentences:
  target = trigram model (looks at the previous TWO tokens)
  drafts = uniform guessing, unigram (no context), bigram (ONE previous token),
           and, as the best possible draft, a copy of the target itself.
Real systems use two neural networks; the rule is the same.

We check three things:
  1. one token:  the rule reproduces the target distribution (a shortcut does not)
  2. whole runs: speculative text has the same distribution as plain sampling
  3. the saving: tokens per target pass as the draft gets better or worse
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

# --- 1. Toy language models: tables of next-token probabilities --------------------------
def ngram_model(order, strength=0.5):
    """A model that looks at the previous `order` tokens. Returns context -> probabilities."""
    table = np.full(V, 1.0 / V)                          # start from a uniform guess
    for k in range(order + 1):                           # build order 0, then 1, ... up to `order`
        counts = np.zeros((V,) * (k + 1))
        for i in range(k, len(ids)):
            counts[tuple(ids[i - k:i + 1])] += 1
        # What was counted, plus a little of the model one order lower, so that nothing
        # has probability 0 and an unseen context falls back on a shorter one.
        table = (counts + strength * table) / (counts.sum(axis=-1, keepdims=True) + strength)
    return lambda context: table[tuple(context[len(context) - order:])]

target = ngram_model(2)                                  # the model whose output we want
drafts = {
    "uniform guess": lambda context: np.full(V, 1.0 / V),
    "unigram": ngram_model(0),
    "bigram": ngram_model(1),
    "copy of target": target,
}

def sample(probs, rng):
    return min(int(probs.cumsum().searchsorted(rng.random())), V - 1)

# --- 2. The accept/reject rule for ONE token ----------------------------------------------
def accept_or_resample(x, p, q, rng, shortcut=False):
    """x was drawn from the draft's distribution q. p is the target's distribution.
    Returns (token to emit, was the draft's token accepted?)."""
    if rng.random() < min(1.0, p[x] / q[x]):             # keep it with probability min(1, p/q)
        return x, True
    if shortcut:                                         # WRONG: resample from p itself
        return sample(p, rng), False
    residual = np.maximum(p - q, 0.0)                    # where the target wants MORE than the draft gave
    return sample(residual / residual.sum(), rng), False

prompt = [word_id["crossed"], word_id["the"]]
p, q = target(prompt), drafts["bigram"](prompt)
print(f"1. The next token after 'crossed the' ({V} words in the vocabulary)")
print("   word        target p   draft q (bigram)")
for i in np.argsort(-p, kind="stable")[:5]:
    print(f"   {vocab[i]:<10}  {p[i]:8.3f}   {q[i]:7.3f}")
print(f"   overlap = sum of min(p, q) over all words = {np.minimum(p, q).sum():.3f}")

rng = np.random.default_rng(0)
N = 20000
for name, shortcut in [("correct rule (resample from the residual)", False),
                       ("shortcut (resample from p itself)", True)]:
    counts, accepted = np.zeros(V), 0
    for _ in range(N):
        token, ok = accept_or_resample(sample(q, rng), p, q, rng, shortcut)
        counts[token] += 1
        accepted += ok
    gap = np.abs(counts / N - p).max()
    print(f"   {name:<42} accepted {accepted / N:.3f}, largest gap from target p: {gap:.4f}")

# --- 3. A full speculative round: draft gamma tokens, check them in one target pass ------
def speculative_round(context, draft, gamma, rng):
    drafted, q = [], []
    for _ in range(gamma):                               # gamma cheap steps of the draft model
        q.append(draft(context + drafted))
        drafted.append(sample(q[-1], rng))
    # ONE pass of the target over the drafted tokens gives its distribution at every
    # drafted position, plus the position after the last one (a transformer outputs a
    # prediction at every position, lesson 40).
    p = [target(context + drafted[:i]) for i in range(gamma + 1)]
    out = []
    for i in range(gamma):
        token, ok = accept_or_resample(drafted[i], p[i], q[i], rng)
        out.append(token)
        if not ok:                                       # first rejection: the corrected token
            return out, i                                # is kept, later drafts are thrown away
    out.append(sample(p[gamma], rng))                    # all accepted: one more token for free
    return out, gamma

def generate(n_tokens, draft, gamma, rng):
    """Returns the tokens and the number of target passes used."""
    context, passes = list(prompt), 0
    while len(context) < len(prompt) + n_tokens:
        new, _ = speculative_round(context, draft, gamma, rng)
        context += new
        passes += 1
    return context[len(prompt):len(prompt) + n_tokens], passes

# --- 4. Do whole continuations follow the target's distribution? --------------------------
# Exact probability of every possible 2-token continuation of the prompt, from the target.
exact = np.array([[target(prompt)[a] * target(prompt + [a])[b] for b in range(V)] for a in range(V)])

def empirical(make_two_tokens, n, rng):
    counts = np.zeros((V, V))
    for _ in range(n):
        a, b = make_two_tokens(rng)
        counts[a, b] += 1
    return counts / n

def plain(rng):                                          # ordinary sampling: one target pass per token
    a = sample(target(prompt), rng)
    return a, sample(target(prompt + [a]), rng)

def draft_alone(rng):                                    # what you get by trusting the draft
    a = sample(drafts["bigram"](prompt), rng)
    return a, sample(drafts["bigram"](prompt + [a]), rng)

N = 20000
rng = np.random.default_rng(1)
freq_plain = empirical(plain, N, rng)
freq_spec = empirical(lambda r: generate(2, drafts["bigram"], 3, r)[0], N, rng)
freq_draft = empirical(draft_alone, N, rng)
print(f"\n2. The first two tokens after 'crossed the', {N} runs each")
print("   continuation          exact    plain sampling   speculative   draft alone")
for flat in np.argsort(-exact, axis=None, kind="stable")[:5]:
    a, b = divmod(int(flat), V)
    print(f"   {vocab[a] + ' ' + vocab[b]:<18}  {exact[a, b]:7.3f}   {freq_plain[a, b]:12.3f}   "
          f"{freq_spec[a, b]:11.3f}   {freq_draft[a, b]:11.3f}")
tv = lambda freq: 0.5 * np.abs(freq - exact).sum()       # total variation distance, 0 = identical
print(f"   distance from exact:          {tv(freq_plain):12.3f}   {tv(freq_spec):11.3f}   {tv(freq_draft):11.3f}")
print("   (plain sampling's distance is pure sampling noise; speculative matches it)")

# --- 5. How much does it save? -------------------------------------------------------------
# Cost model: one target pass = 1 unit, one draft step = 0.1 unit. Plain sampling costs
# 1 unit per token. We ASSUME a target pass over gamma + 1 positions takes as long as a
# pass over one, which is roughly true only while the hardware has spare parallel capacity.
DRAFT_COST, N_TOKENS = 0.1, 2000
print(f"\n3. Generating {N_TOKENS} tokens (draft step costs {DRAFT_COST} of a target pass)")
print("   draft model      gamma   accepted   tokens per target pass   time vs plain sampling")
for name, draft in drafts.items():
    for gamma in (2, 4, 8):
        rng = np.random.default_rng(2)
        context, passes, accepted, checked = list(prompt), 0, 0, 0
        while len(context) < len(prompt) + N_TOKENS:
            new, n_ok = speculative_round(context, draft, gamma, rng)
            context += new
            passes += 1
            accepted += n_ok
            checked += min(n_ok + 1, gamma)              # drafts after a rejection are never checked
        tokens = len(context) - len(prompt)
        cost = passes * (1 + gamma * DRAFT_COST) / tokens          # units per token; plain = 1.0
        print(f"   {name:<15}  {gamma:5d}   {accepted / checked:7.1%}   {tokens / passes:22.2f}   "
              f"{cost:10.2f}x  {'(slower!)' if cost > 1 else ''}")
print("   'accepted' = share of the checked draft tokens that were kept.")
print("   A good draft with a long lookahead wins; a poor draft wastes its own time AND the target's.")
