"""
Day 15 Example: A Tiny Language Model (standard library + numpy)

An LLM is trained to do one thing: predict the next token. This script builds the
smallest possible language model that does the same job, a bigram model: it counts
which word follows which in a small text, turns the counts into probabilities, and
generates new text one word at a time.

It is millions of times smaller than a real LLM and only looks one word back
(a context window of 1), but the generation loop is the same:
  1. look at the text so far, 2. get a probability for every possible next token,
  3. pick one, 4. add it to the text, 5. repeat.
"""
from collections import Counter, defaultdict

import numpy as np

corpus = """
the explorer walked into the forest . the forest was dark and quiet .
the explorer found a map in the forest . the map showed a path to the river .
the apprentice followed the explorer to the river . the river was wide and cold .
the apprentice found a boat near the river . the boat was small and old .
the explorer and the apprentice sailed the boat to the mountain .
the mountain was tall and cold . the path to the mountain was long .
"""

# 1. Tokenize: here a token is simply a word (real LLMs use word pieces)
tokens = corpus.split()
vocabulary = sorted(set(tokens))
print(f"Training text: {len(tokens)} tokens, vocabulary of {len(vocabulary)} different tokens")

# 2. "Training": count which token follows which
next_counts = defaultdict(Counter)
for current, following in zip(tokens, tokens[1:]):
    next_counts[current][following] += 1


def next_token_probabilities(word, temperature=1.0):
    """Probability of each possible next token after `word`."""
    candidates = sorted(next_counts[word])
    counts = np.array([next_counts[word][c] for c in candidates], dtype=float)
    # Temperature reshapes the distribution: below 1 sharpens it (safer choices),
    # above 1 flattens it (more surprising choices).
    scores = np.log(counts) / temperature
    probabilities = np.exp(scores - scores.max())
    return candidates, probabilities / probabilities.sum()


# 3. Next-token prediction for one word
print('\nWhat comes after "the"?')
for temperature in (1.0, 0.3, 3.0):
    candidates, probabilities = next_token_probabilities("the", temperature)
    ranked = sorted(zip(candidates, probabilities), key=lambda pair: -pair[1])
    shown = ", ".join(f"{word} {p:.2f}" for word, p in ranked[:5])
    print(f"  temperature {temperature}: {shown}")


# 4. Generation: sample a token, append it, repeat
def generate(start, length, temperature, seed):
    rng = np.random.default_rng(seed)
    words = [start]
    for _ in range(length):
        candidates, probabilities = next_token_probabilities(words[-1], temperature)
        words.append(str(rng.choice(candidates, p=probabilities)))
    return " ".join(words)


print("\nGenerated text:")
for temperature in (0.3, 1.0, 3.0):
    print(f"  temperature {temperature}: {generate('the', 22, temperature, seed=7)}")

# 5. Fluent is not the same as true
print("\nRead the generated sentences again. Some never appear in the training text")
print("and say things it never said (who found what, what was cold). The model is not")
print("lying: it only knows which word tends to follow which, not what is true.")
print("In a real LLM the same effect, at a much larger scale, is called hallucination.")
