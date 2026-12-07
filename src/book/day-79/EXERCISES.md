These exercises practise reasoning about where generation time goes, when guessing ahead pays for itself, and how to test that a speed-up has not changed the answer.

## Exercise 1: The prompt that never repeats

A support assistant builds every prompt like this: one line saying "Current time: (date and time to the second). You are helping (customer name).", then about 2,000 tokens of company policy that are the same for everyone, then the customer's question of about 40 tokens. The serving system can store and reuse the key-value cache of a prompt prefix. The team switched that on and the time to first token did not move. Explain why, say how you would rebuild the prompt, and say which of the two speed numbers (time to first token, tokens per second) the fix can and cannot improve.

<details>
<summary>Show answer</summary>

A stored cache can be reused only for a prefix that is identical token for token, starting at the first token. Here the first line contains the time to the second and the customer's name, so no two requests share even their first few tokens. Because of the causal mask, every later position's keys and values depend on everything before it, so the 2,000 policy tokens that follow a different first line have different keys and values in every request. Nothing can be reused, and each request reads all 2,040 or so tokens from scratch.

The fix is to reorder: put what never changes first and what varies last.

1.  The 2,000 policy tokens, exactly the same for everyone.
2.  Then the customer's name and the time (does the model need the time to the second? The date, or nothing, may do).
3.  Then the question.

Now every request shares a 2,000-token prefix. Its cache is computed once and reused, and each request has only about 60 new tokens to read: roughly 34 times fewer prompt tokens pushed through the model.

This improves the time to first token, because that is where reading the prompt is paid for. It does not improve tokens per second: each generated token still attends to all 2,060 or so positions of context, cached or not. If the answers are long, total time is dominated by the writing phase and the fix will be barely noticeable there. Two practical checks: confirm from the server's own counters that the prefix is being reused (not just that the feature is enabled), and remember that the stored cache is kept for a limited time, so a rarely used assistant may find it gone.

</details>

## Exercise 2: Is the draft model earning its keep?

A team adds a small draft model for speculative decoding. They measure: 35% of checked draft tokens are accepted, the lookahead is `gamma = 8`, and one draft step takes 0.2 of the time of one target pass. Assume each checked token is accepted independently, so that a target pass yields on average `1 + a + a**2 + ... + a**gamma` tokens, where `a` is the acceptance rate. (a) Is generation faster or slower than plain sampling, and by how much? (b) What is the best they can do with this draft by changing only `gamma`? (c) A colleague suggests accepting any drafted token to which the target gives probability above 0.1, "to get the acceptance rate up". What would that cost?

<details>
<summary>Show answer</summary>

**(a)** Tokens per target pass: `1 + 0.35 + 0.35**2 + ...` up to the eighth power is about 1.54 (the terms shrink so fast that everything after the third hardly matters). One round costs one target pass plus eight draft steps: `1 + 8 * 0.2 = 2.6` units. Time per token is `2.6 / 1.54 = 1.69` units, against 1.00 for plain sampling. They have made generation 69% slower. Almost every round is rejected within its first two tokens, and the other six or seven drafted tokens were computed for nothing.

**(b)** With `gamma = 2`: tokens per pass `1 + 0.35 + 0.1225 = 1.47`, cost `1.4`, time per token `0.95`. With `gamma = 1`: tokens per pass `1.35`, cost `1.2`, time per token `0.89`. So the best this draft can do is about 11% faster, at a lookahead of one, and that small gain could vanish once the assumption that a target pass over two positions costs the same as a pass over one is tested on real hardware. The real problem is the draft. A draft with 80% acceptance at `gamma = 4` would give `3.36` tokens per pass at a cost of `1.8`: time per token `0.54`. They need a draft that agrees with the target far more often (one trained on, or distilled from, the target's own output is the usual route) or a cheaper one.

**(c)** It would cost the guarantee. The rule "accept with probability `min(1, p/q)`, otherwise resample from the residual" is what makes the output follow the target's distribution exactly. Accepting anything above a threshold lets the draft decide among all the tokens the target finds merely acceptable, so the text drifts towards the draft model's choices. It might still read well, but it is no longer the target model's output. It is a new, untested system, and every evaluation of the target model's quality would have to be repeated on it.

</details>

## Exercise 3: Greedy speculative decoding

Open the "Run it" tab and pick `exercise_3_greedy_speculative.py` from the file list. With greedy decoding the accept/reject rule becomes "accept a drafted token if it is exactly the token the target would have chosen". The file has the lesson's trigram target and bigram draft, and a working `plain_greedy`. `speculative_greedy` is a placeholder that calls plain greedy decoding, so it reports 60 target passes for 60 tokens. Complete the TODOs. You are done when the output is still identical for every prompt and the number of target passes has fallen to about a third.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 79, Exercise 3: Greedy speculative decoding

With greedy decoding (always take the most likely token) the accept/reject rule
becomes very simple: a drafted token is accepted if it is exactly the token the
target would have chosen. The output must then be IDENTICAL to plain greedy
decoding with the target, token for token, using fewer target passes.

Target = trigram model, draft = bigram model, both counted from the sentences
below (the same toy models as the lesson).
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
    context, passes = list(prompt), 0
    while len(context) < len(prompt) + n_tokens:
        drafted = []
        for _ in range(gamma):                                   # the draft's greedy guesses
            drafted.append(int(np.argmax(draft(context + drafted))))
        # One target pass: the target's own greedy choice at each drafted position and one more.
        wanted = [int(np.argmax(target(context + drafted[:i]))) for i in range(gamma + 1)]
        passes += 1
        n_ok = 0
        while n_ok < gamma and drafted[n_ok] == wanted[n_ok]:    # accept while the draft was right
            n_ok += 1
        # The accepted drafts, then one token from the target: its correction of the first
        # wrong draft, or (if all were right) its choice for the position after the last draft.
        context += drafted[:n_ok] + [wanted[n_ok]]
    return context[len(prompt):len(prompt) + n_tokens], passes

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
```

```text
the explorer    | plain:       followed the old bridge . the explorer followed the old bridge .
                | speculative: followed the old bridge . the explorer followed the old bridge .   (3 target passes)
the apprentice  | plain:       followed the old bridge . the explorer followed the old bridge .
                | speculative: followed the old bridge . the explorer followed the old bridge .   (3 target passes)
the old         | plain:       bridge . the explorer followed the old bridge . the explorer followed
                | speculative: bridge . the explorer followed the old bridge . the explorer followed   (4 target passes)
crossed the     | plain:       river . the explorer followed the old bridge . the explorer followed
                | speculative: river . the explorer followed the old bridge . the explorer followed   (5 target passes)
and found       | plain:       the old bridge . the explorer followed the old bridge . the
                | speculative: the old bridge . the explorer followed the old bridge . the   (4 target passes)

identical output for every prompt: True
target passes: plain 60, speculative 19 (3.2 times fewer)
```

The speculative text is the same, token for token, and needs 19 target passes instead of 60. Two details carry the correctness. `wanted[i]` must be computed from the context plus the drafts before position `i`, which is only meaningful while those drafts were accepted; that is why checking stops at the first mismatch. And after the accepted drafts the target always contributes one token of its own, `wanted[n_ok]`: the correction if a draft was wrong, the bonus token if none was. The text itself loops, as greedy decoding does (lesson 41), and a looping text is easy for a draft to predict; do not read the saving here as typical.

</details>

## Exercise 4: How far ahead should the draft look?

Open the "Run it" tab and pick `exercise_4_lookahead_and_cost.py` from the file list. It runs the lesson's sampling version of speculative decoding with the bigram draft for every lookahead from 1 to 10 and prints the measured acceptance rate and tokens per target pass. Three things are placeholders: the formula's prediction of tokens per pass, the time per token for three draft costs, and the best lookahead for each cost. Complete the TODOs. You are done when the formula column tracks the measured column, and you can say how the best lookahead changes as the draft gets more expensive, and why.

<details>
<summary>Show answer</summary>

```python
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
    formula = sum(a ** k for k in range(gamma + 1))
    # One round costs one target pass plus gamma draft steps, and yields per_pass tokens.
    times[row] = [(1 + gamma * c) / per_pass for c in DRAFT_COSTS]
    print(f"{gamma:5d}   {a:8.1%}   {per_pass:15.2f}   {formula:7.2f}   " +
          "   ".join(f"{t:<5.2f}" for t in times[row]))
print("(plain sampling costs 1.00 per token)\n")
for col, c in enumerate(DRAFT_COSTS):
    best = int(np.argmin(times[:, col]))
    print(f"draft step costs {c:<4}: best gamma = {GAMMAS[best]:2d}, time per token {times[best, col]:.2f}")
```

```text
                                              time per token when a draft step costs
gamma   accepted   tokens per pass   formula   0.02    0.1     0.3
    1      79.6%              1.80      1.80   0.57    0.61    0.72
    2      81.7%              2.50      2.48   0.42    0.48    0.64
    3      82.3%              3.11      3.06   0.34    0.42    0.61
    4      80.5%              3.40      3.39   0.32    0.41    0.65
    5      80.9%              3.79      3.77   0.29    0.40    0.66
    6      80.6%              4.05      4.01   0.28    0.40    0.69
    7      78.8%              4.13      4.02   0.28    0.41    0.75
    8      81.2%              4.54      4.51   0.26    0.40    0.75
    9      80.8%              4.57      4.58   0.26    0.42    0.81
   10      80.3%              4.70      4.61   0.26    0.43    0.85
(plain sampling costs 1.00 per token)

draft step costs 0.02: best gamma =  8, time per token 0.26
draft step costs 0.1 : best gamma =  6, time per token 0.40
draft step costs 0.3 : best gamma =  3, time per token 0.61
```

The formula follows the measurement closely, so on this toy it is a fair planning tool: measure one number, the acceptance rate, and predict the rest. (On real text, easy and hard stretches come in runs, so acceptances are not independent and the formula is only a first estimate. Measure.)

Tokens per pass keep rising with the lookahead but flatten, because a run of ten correct guesses at 80% each is rare. The cost of a round rises steadily. So there is a best lookahead, and it depends on what a draft step costs: 8 for a nearly free draft, 6 at a cost of 0.1 (where everything from 5 to 8 is within a hundredth or two), and only 3 for a draft that costs 0.3 of a target pass. An expensive draft should look only a short way ahead. Even at its best, the expensive draft saves 39% where the cheap one saves 74%: the quality of the draft sets the acceptance rate, and its price decides how much of that turns into saved time.

</details>
