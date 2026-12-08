These exercises practise the decisions that shape a corpus after it is clean: what a filter really removes, whether a benchmark score can be believed, how sources are mixed, and what a model loses when it learns from its own writing.

## Exercise 1: The health assistant that cannot say the words

A team trains a model for a health information service. Their pipeline applies two filters to a web crawl: a list of offensive and sexual words (any page containing one is dropped), and a perplexity filter whose scoring model was trained on newspaper articles (the most surprising 30% of pages are dropped). The finished model writes fluent general prose. It is noticeably weak on sexual and reproductive health, gives stiff answers to questions phrased the way patients phrase them, and knows little about dosage tables. Connect each weakness to a filter, and say what you would change.

<details>
<summary>Show answer</summary>

Each weakness is the filter doing exactly what it was built to do.

*   **Sexual and reproductive health.** A word list cannot tell a clinic's page about contraception from pornography: both contain the listed words. Dropping every page with a listed word removed most of the accurate material on precisely the subjects where a health service is most needed. This is the side effect the lesson described: blunt filters remove the text of the people and topics the words are associated with.
*   **Patient phrasing.** The perplexity model learned what newspaper prose looks like. Forum posts by patients are informal, misspelt, full of abbreviations and personal detail, so they are "surprising" and fall in the rejected 30%. The model was left with text written by journalists and institutions, and never saw how real questions are asked.
*   **Dosage tables.** Tables are mostly digits, units and separators. To a prose model they look like noise, and they are the first thing a high-perplexity cut removes. The same would have happened under a symbol-ratio rule.

What to change:

1.  Replace the word list with a classifier that scores categories and severity, and treat medical and educational context as a reason to keep a page. Where the list is kept at all, use it to route pages for a closer check, not to delete them.
2.  Do not use one scoring model for everything. Score forum text against forum text and reference text against reference text, or train the quality classifier on examples of good and bad pages from each kind of source. Set thresholds per source.
3.  Handle tables and structured data as their own kind of document with their own checks.
4.  Before training, read samples of what each filter removed, sorted by topic. A hundred rejected pages would have shown all three problems in an afternoon.
5.  Write the filters, thresholds and removal rates into the datasheet, so the next team knows what the corpus lacks.

The general lesson: a filter's definition of "bad" is "unlike what I was built from". For a specialised model, the text most unlike general prose is often the text you most need.

</details>

## Exercise 2: A score too good to be true

A small team announces that its model solves 94% of a well-known public set of 500 programming problems, well ahead of much larger models. The problem set was published four years ago, and worked solutions are posted on many websites. The team's training data includes a broad crawl of public code and programming forums. You are asked whether the score can be trusted. Describe four checks you would run, what each result would tell you, and what none of them can prove.

<details>
<summary>Show answer</summary>

The worry is contamination: the problems and their solutions are almost certainly in the crawl, so the model may be reciting, not solving. Four checks, from cheapest to most convincing:

1.  **Search the training data.** For each problem statement and each reference solution, compute the share of its word n-grams (long ones, to avoid matching common phrases) that occur in the training corpus, after normalising case and whitespace. If hundreds of the 500 problems are found verbatim, the score is at least partly memory. If the benchmark files carry a marker string, search for that too. A clean result here is weaker evidence than it sounds, because rewritten or translated copies are not found.
2.  **Ask the model to continue the problem.** Give it the first half of a problem statement and see whether it completes the second half word for word. A model that can recite test items has seen them. Failing to recite proves nothing: a model can have learned the solution without memorising the wording.
3.  **Change the problems.** Rewrite a sample so that the logic is the same and the surface is different: rename everything, change the numbers, reword the story. A model that understands should score about the same. A large drop on the rewritten versions means the original score depended on recognition.
4.  **Use problems that cannot have leaked.** Write new problems of similar difficulty, or take ones published after the training data was collected, and compare. This is the most convincing check, because it does not depend on finding the leak. If the model scores 94% on the old set and 60% on the new one while other models score about the same on both, the gap is the contamination.

What none of them proves: that the model is uncontaminated. The checks can show that a leak exists, and they can show that performance holds up on fresh material, which is what actually matters. A fair report states the score on the public set, the result of the overlap search, and the score on fresh problems side by side, and lets the reader weigh them.

</details>

## Exercise 3: A sampler that mixes sources by weight

Open the "Run it" tab and pick `exercise_3_weighted_sampler.py` from the file list. Three sources hold 400, 60 and 20 documents, and a training run draws 960 documents. As it stands, every row of the table is the same, because `mixture_weights` ignores `alpha` and the sampler ignores the weights. Complete the two TODOs so that each source is drawn with probability proportional to `size ** alpha`. You are done when the row for alpha 1.0 shows about two passes over every source, the row for alpha 0.0 shows about a third of the run for each source, and the script names the smallest alpha that reads no source more than six times.

<details>
<summary>Show answer</summary>

```python
import numpy as np

# --- Three sources of very different sizes. A "document" here is just a label. -------------------
SOURCES = {
    "prose": [f"prose-{i}" for i in range(400)],
    "code": [f"code-{i}" for i in range(60)],
    "dialogue": [f"dialogue-{i}" for i in range(20)],
}
names = list(SOURCES)
sizes = np.array([len(SOURCES[n]) for n in names], dtype=float)
N_DRAWS = 960                      # the training run reads 960 documents: twice the collection


def mixture_weights(sizes, alpha):
    """Sampling probability of each source: proportional to size ** alpha."""
    weights = sizes ** alpha
    return weights / weights.sum()


def run_mixture(alpha, seed=0):
    """Draw N_DRAWS documents. Returns (share of draws per source, passes over each source)."""
    rng = np.random.default_rng(seed)
    weights = mixture_weights(sizes, alpha)
    cursor = [0] * len(names)                       # how many documents taken from each source
    stream = []
    for _ in range(N_DRAWS):
        s = rng.choice(len(names), p=weights)       # 1. pick a source by weight
        docs = SOURCES[names[s]]
        stream.append(docs[cursor[s] % len(docs)])  # 2. take its next document, wrapping around
        cursor[s] += 1
    taken = np.array(cursor, dtype=float)
    return taken / N_DRAWS, taken / sizes, stream


print(f"Sources: " + ", ".join(f"{n} {int(s)}" for n, s in zip(names, sizes)) + f". Training run: {N_DRAWS} draws.\n")
print("   alpha    share of the run (prose / code / dialogue)    passes (prose / code / dialogue)")
best = None
for alpha in (1.0, 0.75, 0.5, 0.25, 0.0):
    share, passes, stream = run_mixture(alpha)
    print(f"   {alpha:<5}       {share[0]:>5.1%} / {share[1]:>5.1%} / {share[2]:>5.1%}"
          f"                    {passes[0]:>4.1f} / {passes[1]:>4.1f} / {passes[2]:>4.1f}")
    if passes.max() <= 6:
        best = (alpha, share, passes)               # the last one that passes = the smallest alpha

if best is None:
    print("\nNo alpha keeps every source under 6 passes (expected until the TODOs are done).")
else:
    alpha, share, passes = best
    print(f"\nSmallest alpha that reads no source more than 6 times: {alpha}")
    print(f"   dialogue is {share[2]:.1%} of the run instead of {sizes[2] / sizes.sum():.1%}, and is read {passes[2]:.1f} times.")
    print("First 8 documents of that run:", run_mixture(alpha)[2][:8])
```

```text
Sources: prose 400, code 60, dialogue 20. Training run: 960 draws.

   alpha    share of the run (prose / code / dialogue)    passes (prose / code / dialogue)
   1.0         82.8% / 12.6% /  4.6%                     2.0 /  2.0 /  2.2
   0.75        72.5% / 19.5% /  8.0%                     1.7 /  3.1 /  3.9
   0.5         60.3% / 25.8% / 13.9%                     1.4 /  4.1 /  6.7
   0.25        45.4% / 31.0% / 23.5%                     1.1 /  5.0 / 11.3
   0.0         30.4% / 34.0% / 35.6%                     0.7 /  5.4 / 17.1

Smallest alpha that reads no source more than 6 times: 0.75
   dialogue is 8.0% of the run instead of 4.2%, and is read 3.9 times.
First 8 documents of that run: ['prose-0', 'prose-1', 'prose-2', 'prose-3', 'code-0', 'code-1', 'prose-4', 'prose-5']
```

With alpha 1.0 the sources are sampled in proportion to their size, so each is read about twice and dialogue is under 5% of the run. With alpha 0.0 each source supplies a third of the run, which means the 20 dialogue documents are read 17 times each while almost a third of the prose is never seen at all (0.7 of a pass). Alpha is a single dial between those two extremes.

The rule in the script ("no source more than six times") picks 0.75: dialogue's share almost doubles, from 4.2% to 8.0%, at the price of reading it about four times. The number six is an invented budget for this exercise; a real team would find the tolerable number of passes by experiment. The last line shows what the stream looks like: documents from different sources interleaved at random, each source read in its own order. Lesson 62 builds on exactly this.

</details>

## Exercise 4: Who is forgotten first?

Open the "Run it" tab and pick `exercise_4_who_is_forgotten.py` from the file list. It repeats the lesson's experiment: a bigram model retrained on its own output for twelve generations. Complete `survival_by_band` so that it reports, for words the human text used once, two or three times, and four times or more, how many are still being used by generation 12. Then complete the second TODO so that the "accumulate" regime trains each model on all the data so far instead of only the newest text. You are done when the three bands show clearly different survival rates under "replace", and "accumulate" ends with about three times as many distinct words.

<details>
<summary>Show answer</summary>

```python
import re
from collections import Counter, defaultdict

import numpy as np

HUMAN = """
The harbour town wakes before the sun. The bakers are first, then the fishermen, then the
gulls. By the time the ferry horn sounds, the market square is full of crates, barrels and
arguments. A woman sells smoked eel from a cart. A boy sells yesterday's newspaper to people
who cannot read. The priest buys an onion and pretends it is for someone else.
Nobody in the town agrees about the weather. The fishermen say the wind will turn by noon.
The farmers say it will rain before evening. The lighthouse keeper says nothing, because he
has been wrong before and remembers it. The ferry captain trusts only her barometer, a brass
instrument that her grandfather carried across two oceans and dropped in neither.
At the inn, the cook is making a soup that has no name. It contains whatever the morning
brought: a few mussels, a leek, half a loaf, some cream if the cow was generous. Travellers
ask for the recipe and the cook laughs, because there is no recipe, only the morning.
The schoolteacher walks to the point every afternoon to count the ships. She writes the
numbers in a green notebook and has never told anyone why. Some say she is waiting for a
particular ship. Others say she simply likes counting. Her pupils believe she is a spy,
and she has decided not to correct them.
In the evening the wind does turn, though later than the fishermen promised. The rain
arrives too, though lighter than the farmers feared. Everyone claims to have been right.
The lighthouse keeper lights the lamp, the ferry captain taps her barometer, and the
gulls settle on the roof of the customs house, where nobody has collected a tax in years.
A stranger who arrived on the last ferry asks where he can find a bed. The innkeeper
looks at his boots, his coat and his hands, decides he is a clockmaker, and gives him
the room above the kitchen, which is warm and smells of soup. He is in fact a piano tuner,
but the town has no piano, so the difference will never matter to anyone.
"""


def tokens(text):
    return re.findall(r"[a-z']+|[.,:]", text.lower())


def fit_bigram(words):
    """For each word, the list of words that followed it (repeats kept, so sampling is by frequency)."""
    followers = defaultdict(list)
    for a, b in zip(words, words[1:]):
        followers[a].append(b)
    return followers


def sample(followers, n_words, rng):
    """Generate n_words by repeatedly picking a random follower of the current word."""
    word, out = ".", []
    while len(out) < n_words:
        options = followers.get(word) or followers["."]       # dead end: start a new sentence
        word = options[rng.integers(len(options))]
        out.append(word)
    return out


real = tokens(HUMAN)
original_counts = Counter(real)
N_GENERATIONS = 12
BANDS = [("once", 1, 1), ("2 or 3 times", 2, 3), ("4 times or more", 4, 10**9)]


def run(regime, seed=0):
    """Returns the text written by the last generation's model."""
    rng = np.random.default_rng(seed)
    data = real
    for generation in range(N_GENERATIONS):
        written = sample(fit_bigram(data), len(real), rng)
        if regime == "replace":
            data = written                      # the next model sees only the newest synthetic text
        else:
            data = data + written               # "accumulate": nothing is ever thrown away
    return written


def survival_by_band(final_text):
    """For each frequency band of the ORIGINAL text: (words in the band, how many are still used)."""
    alive = set(final_text)
    result = []
    for name, low, high in BANDS:
        band = [w for w, c in original_counts.items() if low <= c <= high]
        result.append((name, len(band), sum(w in alive for w in band)))
    return result


print(f"Human text: {len(real)} tokens, {len(original_counts)} distinct words.\n")
for regime in ("replace", "accumulate"):
    final = run(regime)
    print(f"Regime '{regime}': generation {N_GENERATIONS} wrote {len(set(final))} distinct words.")
    for name, n_band, n_alive in survival_by_band(final):
        print(f"   words the human text used {name:<16}: {n_alive:>3} of {n_band:>3} survive ({n_alive / n_band:.0%})")
```

```text
Human text: 409 tokens, 203 distinct words.

Regime 'replace': generation 12 wrote 40 distinct words.
   words the human text used once            :  17 of 148 survive (11%)
   words the human text used 2 or 3 times    :  12 of  40 survive (30%)
   words the human text used 4 times or more :  11 of  15 survive (73%)
Regime 'accumulate': generation 12 wrote 126 distinct words.
   words the human text used once            :  76 of 148 survive (51%)
   words the human text used 2 or 3 times    :  36 of  40 survive (90%)
   words the human text used 4 times or more :  14 of  15 survive (93%)
```

Under "replace", 73% of the frequent words are still in use after twelve generations and 11% of the words the human text used once. Collapse is not an even loss of quality. It removes the rare first: unusual words, and in a real corpus unusual topics, styles and the people who write in them. The text that remains looks normal, which is what makes the loss hard to notice without measuring it.

Under "accumulate" nothing is thrown away, so the original text is always part of the training data and every word keeps a non-zero probability. The twelfth model writes 126 distinct words in a 409-token text, about what the very first model wrote (134 in the lesson's table): a single short text can never show the whole vocabulary. Published studies of larger models report the same direction: replacing real data with synthetic data degrades the model generation after generation, while adding synthetic data to real data that is kept does far less harm. The practical rule is to know which of your data is synthetic and never let it push the real data out.

</details>
