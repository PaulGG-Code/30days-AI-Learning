"""
Lesson 61, Exercise 4: Who is forgotten first?

The lesson showed the vocabulary shrinking when a bigram model is retrained on its
own output. Here you find out WHICH words disappear, and try a second remedy:
keeping every generation's data instead of replacing it.

The script runs as it is, but `survival_by_band` reports that nothing survives and
the "accumulate" regime behaves exactly like "replace".
"""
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
        # TODO 2: when regime is "accumulate", the next model should train on everything
        #         so far: the data it had PLUS the new text (data + written).
        data = written                          # "replace": only the newest synthetic text
    return written


def survival_by_band(final_text):
    """For each frequency band of the ORIGINAL text: (words in the band, how many are still used)."""
    # TODO 1: replace the placeholder below.
    #   - alive = the set of words in final_text
    #   - for each band (name, low, high): collect the words whose count in
    #     original_counts is between low and high, and count how many are in `alive`
    #   - return a list of (name, words in the band, words still alive)
    return [(name, 1, 0) for name, low, high in BANDS]


print(f"Human text: {len(real)} tokens, {len(original_counts)} distinct words.\n")
for regime in ("replace", "accumulate"):
    final = run(regime)
    print(f"Regime '{regime}': generation {N_GENERATIONS} wrote {len(set(final))} distinct words.")
    for name, n_band, n_alive in survival_by_band(final):
        print(f"   words the human text used {name:<16}: {n_alive:>3} of {n_band:>3} survive ({n_alive / n_band:.0%})")
