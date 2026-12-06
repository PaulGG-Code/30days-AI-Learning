These exercises practise the ideas behind every LLM: tokens and context windows, why models hallucinate, and next-token prediction, which you will build yourself on a tiny scale.

## Exercise 1: Will it fit in the context window?

You want an LLM to summarize a report of 12,000 English words. The model has a context window of 8,000 tokens. Use the rule of thumb from the lesson (100 tokens are about 75 words).

1. Roughly how many tokens is the report? Does it fit?
2. Your instructions take 200 tokens and you want a summary of up to 600 tokens. How many tokens are left for the report itself, and about how many words is that?
3. Suggest one way to summarize the whole report anyway.

<details>
<summary>Show answer</summary>

1. 12,000 words × (100 / 75) ≈ 16,000 tokens. That is twice the window, so it does not fit.
2. The window has to hold the instructions, the report and the answer: 8,000 − 200 − 600 = 7,200 tokens for the report, which is about 7,200 × 0.75 = 5,400 words.
3. Split the report into parts that fit (for example three parts of about 4,000 words), summarize each part separately, then ask the model to combine the three summaries into one. Using a model with a larger context window also works. Simply pasting the full report does not: depending on the tool, it is rejected or cut off, and the model never sees the part that was cut.

</details>

## Exercise 2: A confident wrong answer

A student asks an LLM: "Who won the 1987 regional chess championship in my home town of Little Wexby, and what was the winning move?" The model answers immediately with a full name, a date and a move, all stated with confidence. The student cannot find any of it anywhere.

1. What is this behaviour called, and why does it follow from the way LLMs are trained?
2. Name two things the student could do to get a more reliable result.

<details>
<summary>Show answer</summary>

1. It is a hallucination. An LLM is trained to continue text with likely tokens. A question of the form "who won X" is most often followed by a name and details, so that is what the model produces. Nothing in next-token prediction checks whether the model actually has the facts; an invented name is just as fluent as a real one. Details about a small local event were probably never in its training data.
2. Any two of: check the claim against a trusted source (the chess club, a local newspaper archive) before using it; give the model the source text and ask it to answer only from that text; ask the model to say "I don't know" when it is not sure, which helps but is not a guarantee; treat specific names, numbers, quotations and references as the parts most worth checking.

</details>

## Exercise 3: Build a next-word predictor by counting

Open the "Run it" tab and pick `exercise_3_next_word_counts.py` from the file list. It contains a short text about a cat and a dog, already split into tokens. As it stands, it prints "(nothing yet)".

Fill in the loop that counts which word follows which, then complete `next_word_probabilities()` so it turns the counts for one word into probabilities. You are done when the script prints the probability of each word that can follow "the" and "sat", and the probabilities on each line sum to 1.

<details>
<summary>Show answer</summary>

```python
from collections import Counter, defaultdict

text = (
    "the cat sat on the mat . the dog sat on the rug . "
    "the cat saw the dog . the dog saw the cat ."
)
tokens = text.split()

next_counts = defaultdict(Counter)
for current, following in zip(tokens, tokens[1:]):
    next_counts[current][following] += 1


def next_word_probabilities(word):
    """Return a dict {next_word: probability} for the words seen after `word`."""
    counts = next_counts[word]
    total = sum(counts.values())
    return {following: count / total for following, count in counts.items()}


for word in ["the", "sat"]:
    probabilities = next_word_probabilities(word)
    ranked = sorted(probabilities.items(), key=lambda pair: (-pair[1], pair[0]))
    print(f'After "{word}":', ", ".join(f"{w} {p:.2f}" for w, p in ranked) or "(nothing yet)")
```

Expected output:

```
After "the": cat 0.38, dog 0.38, mat 0.12, rug 0.12
After "sat": on 1.00
```

"the" is followed by "cat" three times, "dog" three times, and "mat" and "rug" once each: 3/8, 3/8, 1/8, 1/8. "sat" was only ever followed by "on", so the model is certain. This table of probabilities is a complete (very small) language model. An LLM answers the same question, "what comes next?", but uses billions of learned weights and thousands of previous tokens instead of a count table and one previous word.

</details>

## Exercise 4: Turn the temperature dial

Open the "Run it" tab and pick `exercise_4_temperature.py`. It starts from the probabilities you computed in Exercise 3 for the word after "the". As it stands, temperature has no effect and the samples are question marks.

Complete `apply_temperature()` so it raises each probability to the power `1 / temperature` and rescales the result to sum to 1. Then complete `sample_words()` so it draws words using the adjusted probabilities. You are done when the three temperatures print three different distributions, and you can say which temperature never produces "mat" or "rug" and why.

<details>
<summary>Show answer</summary>

```python
import numpy as np

words = ["cat", "dog", "mat", "rug"]
probabilities = np.array([0.375, 0.375, 0.125, 0.125])


def apply_temperature(probabilities, temperature):
    """Return new probabilities: p ** (1 / temperature), rescaled to sum to 1."""
    adjusted = probabilities ** (1 / temperature)
    return adjusted / adjusted.sum()


def sample_words(temperature, how_many, seed):
    rng = np.random.default_rng(seed)
    adjusted = apply_temperature(probabilities, temperature)
    return [str(word) for word in rng.choice(words, size=how_many, p=adjusted)]


for temperature in (0.2, 1.0, 5.0):
    adjusted = apply_temperature(probabilities, temperature)
    shown = ", ".join(f"{w} {p:.2f}" for w, p in zip(words, adjusted))
    print(f"temperature {temperature}: {shown}")
    print("   samples:", " ".join(sample_words(temperature, 12, seed=0)))
```

Expected output:

```
temperature 0.2: cat 0.50, dog 0.50, mat 0.00, rug 0.00
   samples: dog cat cat cat dog dog dog dog dog dog dog cat
temperature 1.0: cat 0.38, dog 0.38, mat 0.12, rug 0.12
   samples: dog cat cat cat mat rug dog dog dog rug mat cat
temperature 5.0: cat 0.28, dog 0.28, mat 0.22, rug 0.22
   samples: mat cat cat cat rug rug mat mat dog rug rug cat
```

At temperature 0.2 the likely words take almost all the probability ("mat" and "rug" drop to about 0.002 each, shown as 0.00), so the samples contain only "cat" and "dog": safe and repetitive. At 1.0 the original probabilities are used unchanged. At 5.0 the four words are nearly equally likely, so the rare words show up often: more variety, and in a real model, more risk of nonsense.

</details>
