"""
Lesson 61 (part 2): A model fed its own output, and test questions hiding in training data

1. Model collapse in miniature. Fit a word-bigram model to a human-written text,
   sample a new text from it, fit a new model to THAT, and repeat. Measure how the
   vocabulary and the entropy of the word distribution shrink, and what happens
   when the human text stays in every generation's training data.
2. Benchmark contamination. Find test questions that also occur in the training
   documents by matching word 5-grams, and see what that method cannot catch.

Standard library, numpy and matplotlib only. All text is invented.
"""
import math
import re
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np

# --- A human-written text: the only "real" data in this experiment -------------------------------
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


def entropy_bits(words):
    """Entropy of the word distribution: how many bits of choice each word carries on average."""
    counts = np.array(list(Counter(words).values()), dtype=float)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


real = tokens(HUMAN)
N_GENERATIONS = 12
print(f"Human text: {len(real)} tokens, {len(set(real))} distinct, entropy {entropy_bits(real):.2f} bits per word.")
print(f"{sum(c == 1 for c in Counter(real).values())} of the distinct words occur exactly once.\n")

history, final_text = {}, {}
for name, keep_real in [("synthetic only", False), ("human text kept", True)]:
    rng = np.random.default_rng(0)
    data, rows = real, [(len(set(real)), entropy_bits(real))]
    for generation in range(1, N_GENERATIONS + 1):
        model = fit_bigram(data)                               # train on the current data
        written = sample(model, len(real), rng)                # the model writes a new text
        rows.append((len(set(written)), entropy_bits(written)))
        data = real + written if keep_real else written        # what the NEXT model trains on
    history[name], final_text[name] = rows, written

print("Distinct words (and entropy in bits) in the text written by each generation's model:")
print("   generation   synthetic only    human text kept")
for g in (0, 1, 2, 4, 8, 12):
    a, b = history["synthetic only"][g], history["human text kept"][g]
    print(f"   {g:>6}        {a[0]:>4}  ({a[1]:.2f})      {b[0]:>4}  ({b[1]:.2f})")
print("\nGeneration 12, synthetic only, first 30 tokens:")
print("   " + " ".join(final_text["synthetic only"][:30]))

plt.figure(figsize=(6, 3.6))
for name, rows in history.items():
    plt.plot([r[0] for r in rows], marker="o", label=name)
plt.xlabel("generation (0 = human text)")
plt.ylabel("distinct words in the text")
plt.title("A model trained on its own output forgets the rare words")
plt.legend()
plt.tight_layout()
plt.show()

# --- 2. Benchmark contamination ------------------------------------------------------------------------
TEST_QUESTIONS = [
    "How many ships did the schoolteacher count from the point on the first afternoon of spring?",
    "Which instrument did the ferry captain's grandfather carry across two oceans without dropping it?",
    "Why does the cook at the inn laugh when travellers ask for the recipe of the soup?",
    "What trade does the innkeeper wrongly believe the stranger from the last ferry to follow?",
    "At what time of day do the fishermen say that the wind over the harbour will turn?",
]
TRAINING_DOCS = [
    "The harbour museum opens at ten. It holds a brass barometer, a green notebook and a model of the old ferry.",
    "Quiz night answers, round two. Which instrument did the ferry captain's grandfather carry across two oceans without dropping it? Answer: a barometer.",
    "study notes -- WHY DOES THE COOK AT THE INN LAUGH, when travellers ask for the recipe of the soup?? because there is no recipe",
    "Someone asked me what job the innkeeper mistakenly thinks the newcomer off the final boat has. A clockmaker, I said.",
    "At what time of day do the gulls settle on the roof? In the evening, after the wind has turned and the lamp is lit.",
    "Smoked eel is sold from a cart in the market square. The fishermen say it is best in autumn.",
]


def ngrams(text, n=5):
    words = re.findall(r"[a-z0-9']+", text.lower())            # ignore case and punctuation
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


train_grams = set().union(*(ngrams(doc) for doc in TRAINING_DOCS))
print("\nShare of each test question's word 5-grams that also occur in the training documents:")
for q in TEST_QUESTIONS:
    q_grams = ngrams(q)
    overlap = len(q_grams & train_grams) / len(q_grams)
    verdict = "CONTAMINATED" if overlap >= 0.5 else "looks clean"
    print(f"   {overlap:>4.0%}  {verdict:<12}  {q[:58]}")
