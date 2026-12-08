"""
Lesson 61 (part 1): Scoring documents for quality, and mixing sources by weight

1. Three cheap rule-based filters: length, symbol ratio, repetition.
2. A character n-gram language model, trained on a little clean prose, used as a
   quality score: text the model finds very surprising (high perplexity) is suspect.
3. What each filter gets wrong, by checking against labels we wrote by hand.
4. The data mixture: sampling from sources of very different sizes by weight.

Standard library and numpy only. Every document is invented.
"""
import math
import re
from collections import Counter

import numpy as np

# --- Clean reference prose: what "good" looks like to the scoring model ---------------------
REFERENCE = """
The road to the coast follows the river for most of a day. In the morning the water is
grey and quiet, and the only people on the road are farmers taking milk to the town.
By noon the valley opens and you can see the first houses, the church and the harbour
behind them. Most travellers stop here to eat, to rest and to ask about the weather,
because the last part of the road is steep and there is no shelter until the lighthouse.
The people of the town are used to strangers. They will tell you where to find a room,
what the fishing has been like this year, and why the old bridge was never repaired.
If you have time, stay for the market. It is held in the square every week, and it is
the best place to hear the news, to buy bread and cheese, and to find someone who is
going your way. When you leave, take water with you and start before the sun is high.
There is a story that the first keeper of the lighthouse walked this road every week
for thirty years, and that he knew every stone of it. Whether or not that is true,
the road is still the only way to reach the point, and it has not changed very much.
"""

# --- The documents to judge: (what a careful reader would say, text) ---------------------------
DOCS = [
    ("good", "The ferry leaves at seven and takes about an hour to cross. In winter it does not run when the wind is strong, so ask at the harbour before you set out."),
    ("good", "Bread made with a little rye keeps longer than bread made with wheat alone. The bakers of the town have known this for a long time and say nothing about it."),
    ("good", "She had never seen the sea before, and for a while she said nothing at all. Then she asked whether it was always this loud, and the others laughed."),
    ("good", "A good map shows not only where the roads are but which of them can be used in the rain. The second kind of knowledge is harder to find and worth more."),
    ("good", "Recipe: mix 500 g flour, 10 g salt and 350 ml water. Rest 30 min. Fold 4 times. Bake at 230 C for 40 min, lid on for the first 25."),
    ("good", "def mean(values):\n    total = 0\n    for v in values:\n        total += v\n    return total / len(values)"),
    ("good", "Och aye, the wee burn runs doon tae the loch, an ye cannae cross it whan the snaw melts. Ma faither kent a better road ower the brae."),
    ("good", "Stop. Look. Listen."),
    ("bad", "best boots cheap boots buy boots best boots cheap boots buy boots online best boots cheap boots buy boots best price boots cheap boots"),
    ("bad", "the best place to stay the best place to stay the best place to stay the best place to stay the best place to stay the best place to stay"),
    ("bad", ">>> $$$ WIN!!! *** click >>> www.x.example/?id=83&ref=zz&k=1 <<< *** FREE!!! $$$ ### 100% ### >>>"),
    ("bad", "xkq zvw pljh qqrt mnbv wzx kjhg ptyx vvbn qwrz lkmn xcvb hjkq zzxw plmk nbvq trwx yzpl kkjh"),
    ("bad", "cafÃ© crÃ¨me brÃ»lÃ©e â€“ dÃ©jÃ  vu â€“ naÃ¯ve faÃ§ade â€“ Ã  la carte â€“ rÃ©sumÃ©"),
    ("bad", "0.31 0.87 0.12 0.55 0.90 0.04 0.66 0.71 0.23 0.48 0.19 0.95 0.37 0.62 0.08 0.74 0.51 0.29"),
    ("bad", "Home Login Register Cart Help Contact Sitemap Terms Privacy Cookies Careers Press Blog Shop"),
    ("bad", "ok thx"),
]


# --- 1. Rule-based filters ------------------------------------------------------------------------
def rule_flags(text):
    """Return the names of the cheap rules this text breaks (an empty list means it passes)."""
    words = text.lower().split()
    flags = []
    if len(words) < 5:
        flags.append("short")
    symbols = sum(not (c.isalpha() or c.isspace()) for c in text) / len(text)
    if symbols > 0.25:                              # more than a quarter digits and punctuation
        flags.append("symbols")
    if len(words) >= 5 and len(set(words)) / len(words) < 0.5:   # each word used twice or more
        flags.append("repeats")
    return flags


# --- 2. A character trigram model as a quality score --------------------------------------------------
def grams(text, n=3):
    text = "  " + re.sub(r"\s+", " ", text.strip())
    return [text[i:i + n] for i in range(len(text) - n + 1)]


tri_counts = Counter(grams(REFERENCE))                       # how often each 3 characters occur
ctx_counts = Counter(g[:2] for g in grams(REFERENCE))        # how often each 2-character context occurs
ALPHABET, PSEUDO = 100, 0.1                                   # smoothing: no trigram gets probability 0


def perplexity(text):
    """exp(average surprise per character). Low = looks like the reference prose."""
    logp = [math.log((tri_counts[g] + PSEUDO) / (ctx_counts[g[:2]] + PSEUDO * ALPHABET)) for g in grams(text)]
    return math.exp(-sum(logp) / len(logp))


scored = sorted(((perplexity(text), label, rule_flags(text), text) for label, text in DOCS),
                key=lambda row: row[0])
print(f"Reference prose: {len(REFERENCE)} characters, {len(tri_counts)} distinct trigrams.")
print("\nDocuments ranked by perplexity under the character model (low = most like clean prose):")
print("   perplexity  reader  rules broken      start of the text")
for ppl, label, flags, text in scored:
    start = text[:44].replace("\n", " ")
    print(f"   {ppl:>8.1f}    {label:<5}   {','.join(flags) or '-':<15}   {start}")

# --- 3. How often is each filter right? ---------------------------------------------------------------
THRESHOLD = 30.0
print(f"\nThree filters against the reader's labels (perplexity filter rejects above {THRESHOLD:.0f}):")
print("   filter                      bad docs removed   good docs removed")
choices = {"rules only": lambda p, f: bool(f), "perplexity only": lambda p, f: p > THRESHOLD,
           "rules or perplexity": lambda p, f: bool(f) or p > THRESHOLD}
n_bad = sum(label == "bad" for _, label, _, _ in scored)
for name, rejects in choices.items():
    bad_out = sum(rejects(p, f) for p, label, f, _ in scored if label == "bad")
    good_out = sum(rejects(p, f) for p, label, f, _ in scored if label == "good")
    print(f"   {name:<25}        {bad_out} of {n_bad}             {good_out} of {len(scored) - n_bad}")

# --- 4. The mixture: sampling sources by weight ---------------------------------------------------------
sources = {"web prose": 8_000_000, "code": 1_500_000, "dialogue": 400_000, "reference": 100_000}
names, sizes = list(sources), np.array(list(sources.values()), dtype=float)
TRAINING_TOKENS = 20_000_000                                  # how much the model will read in total


def describe(title, weights):
    weights = weights / weights.sum()
    passes = TRAINING_TOKENS * weights / sizes                # times each source is read through
    print(f"   {title}")
    for name, w, p in zip(names, weights, passes):
        print(f"      {name:<10} {w:>6.1%} of every batch   read {p:>5.1f} times")


print(f"\nFour sources ({int(sizes.sum()):,} tokens) and a training run of {TRAINING_TOKENS:,} tokens:")
describe("in proportion to size", sizes)
describe("in proportion to size ** 0.5 (softened)", sizes ** 0.5)
describe("chosen by hand: 50 / 20 / 25 / 5", np.array([50, 20, 25, 5.0]))

# Sampling: each training example first picks its source at random with these probabilities.
rng = np.random.default_rng(0)
weights = sizes ** 0.5 / (sizes ** 0.5).sum()
draws = rng.choice(len(names), size=10_000, p=weights)
print("\n10,000 examples drawn with the softened weights:",
      ", ".join(f"{name} {np.sum(draws == i)}" for i, name in enumerate(names)))
