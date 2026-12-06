These exercises practise reasoning about what it takes to train a language model and how to tell whether one is any good. The coding exercises build the smallest possible language model and evaluate it on held-out text.

## Exercise 1: Train, fine-tune or call an API?

A company of twelve people wants a chatbot that answers customer questions about its own products. A colleague suggests: "Let's train our own LLM from scratch, so it knows our products perfectly." Using today's lesson, give two reasons why this is a poor plan and say what the company should do instead.

<details>
<summary>Show answer</summary>

Any two of these:

- **Data:** Pre-training needs hundreds of billions to trillions of tokens of varied text. A company's product documents are a tiny fraction of that, and a model trained only on them would not even learn fluent language.
- **Compute and cost:** Pre-training needs thousands of accelerators running for weeks, at a cost of tens of millions of dollars or more.
- **Expertise:** It takes a specialised team for distributed training, data pipelines, alignment and safety testing.

What to do instead: build on an existing pre-trained model. Start by using one through an API with good prompts that include the product information (Day 17). If that is not enough, fine-tune an existing model on the company's own examples (Day 18). Both give the model the general language ability someone else already paid for.

</details>

## Exercise 2: The benchmark champion

A new model scores 95% on a well-known public benchmark of maths questions, far above its rivals. You try it on 30 maths problems you wrote yourself last week, and it solves 14. Give two explanations from today's lesson for the gap, and say which of the two results you would trust more for your own use, and why.

<details>
<summary>Show answer</summary>

Two likely explanations:

- **Contamination:** The benchmark is public, so its questions (and answers) may have been in the model's training data. A high score can then reflect memory rather than skill. Your own problems were written last week, so the model cannot have seen them.
- **A benchmark measures only what it contains:** Your problems may be of a different kind or difficulty than the benchmark's. Doing well on one set of questions does not guarantee doing well on another.

Trust your own 30 problems more for your purposes: they are unseen by the model and they match the task you actually care about. Two cautions: 30 is a small sample, so the true rate could be some way from 14 out of 30, and you should keep those problems private if you want to reuse them as a test.

</details>

## Exercise 3: The smallest language model

Open the "Run it" tab and pick `exercise_3_bigram_language_model.py` from the file list. A language model predicts the next token. This one works on single characters and learns by counting: for every character in a short training text, how often is it followed by each other character? Complete TODO 1 (fill the table of counts) and TODO 2 (generate text by repeatedly picking a next character in proportion to the counts). You are done when the script reports 23 known characters, shows that "h" is the most common character after "t", and prints 80 characters of generated text.

<details>
<summary>Show answer</summary>

```python
import random

TEXT = (
    "the explorer walked to the river and watched the water run to the sea. "
    "the apprentice asked the explorer where the river began. "
    "the river began in the mountains where the snow melted in the sun. "
    "the explorer and the apprentice walked to the mountains to see the snow. "
    "the sun was warm and the water was cold and the path was long. "
    "the apprentice learned that the sea and the snow and the river were the same water. "
    "the explorer smiled and said that the path to the sea began in the mountains. "
)

# --- Training: count which character follows which ----------------------------
counts = {}
for first, second in zip(TEXT, TEXT[1:]):
    if first not in counts:
        counts[first] = {}
    counts[first][second] = counts[first].get(second, 0) + 1

print(f"Characters the model knows: {len(counts)}")
if "t" in counts:
    top = sorted(counts["t"].items(), key=lambda item: -item[1])[:3]
    print(f"Most common characters after 't': {top}")

# --- Generation: predict the next character again and again -------------------
def generate(start, length, rng):
    result = start
    for _ in range(length):
        last = result[-1]
        if last not in counts:
            break
        characters = list(counts[last].keys())
        weights = list(counts[last].values())
        result += rng.choices(characters, weights=weights)[0]
    return result

rng = random.Random(26)
print("Generated text:", generate("t", 80, rng))
```

Expected output:

```
Characters the model knows: 23
Most common characters after 't': [('h', 31), ('o', 5), ('e', 4)]
Generated text: tce ansun. a low ple waid sega. wappricorungathe r watee red aplo wa tainounthe r
```

The output is gibberish, but look closely: it has word-length chunks, spaces in plausible places, and fragments such as "the" and "wa". The model has learned something real about which letters follow which, from nothing but counting. Its weakness is that it only ever looks at one previous character. An LLM does the same job, predict the next token, but looks back over thousands of tokens using attention, and stores what it learned in billions of parameters instead of a small table.

</details>

## Exercise 4: Evaluate it on held-out text

Open the "Run it" tab and pick `exercise_4_held_out_perplexity.py`. It contains the trained model from exercise 3, a `probability(first, second)` function, and three texts: the training text, a held-out text of the same kind that the model has never seen, and that held-out text with its characters shuffled. Complete `perplexity(text)`: average the log-probability of every character given the one before it, and return `exp(-average)`. You are done when three real perplexities are printed. Before you run it, predict the order of the three numbers.

<details>
<summary>Show answer</summary>

```python
import math
import random

TEXT = (
    "the explorer walked to the river and watched the water run to the sea. "
    "the apprentice asked the explorer where the river began. "
    "the river began in the mountains where the snow melted in the sun. "
    "the explorer and the apprentice walked to the mountains to see the snow. "
    "the sun was warm and the water was cold and the path was long. "
    "the apprentice learned that the sea and the snow and the river were the same water. "
    "the explorer smiled and said that the path to the sea began in the mountains. "
)

TRAIN_TEXT = TEXT
HELD_OUT_TEXT = (
    "the apprentice climbed the long path and saw the cold snow melt. "
    "the old explorer said the warm sun made the river run. "
)
SCRAMBLED_TEXT = "".join(random.Random(0).sample(HELD_OUT_TEXT, len(HELD_OUT_TEXT)))
VOCAB = sorted(set(TRAIN_TEXT + HELD_OUT_TEXT))

# --- Training (the solution to exercise 3) -------------------------------------
counts = {}
for first, second in zip(TRAIN_TEXT, TRAIN_TEXT[1:]):
    counts.setdefault(first, {})
    counts[first][second] = counts[first].get(second, 0) + 1

def probability(first, second):
    """P(second | first) with add-one smoothing, so unseen pairs never get probability 0."""
    following = counts.get(first, {})
    return (following.get(second, 0) + 1) / (sum(following.values()) + len(VOCAB))

def perplexity(text):
    total_log_probability = 0.0
    pairs = 0
    for first, second in zip(text, text[1:]):
        total_log_probability += math.log(probability(first, second))
        pairs += 1
    average = total_log_probability / pairs
    return math.exp(-average)

print(f"Vocabulary size: {len(VOCAB)} characters")
print(f"A model that guesses blindly would score: {len(VOCAB):.1f}")
print(f"Perplexity on the training text:  {perplexity(TRAIN_TEXT):.2f}")
print(f"Perplexity on held-out text:      {perplexity(HELD_OUT_TEXT):.2f}")
print(f"Perplexity on scrambled text:     {perplexity(SCRAMBLED_TEXT):.2f}")
```

Expected output:

```
Vocabulary size: 23 characters
A model that guesses blindly would score: 23.0
Perplexity on the training text:  6.47
Perplexity on held-out text:      8.64
Perplexity on scrambled text:     29.79
```

Perplexity is roughly the number of characters the model is torn between at each step, so lower is better. Blind guessing among 23 characters would score 23.

- **Training text, 6.47:** the best score, as expected. The model has seen every one of these pairs.
- **Held-out text, 8.64:** worse than on training text, but far better than 23. This is the honest number: it shows the model learned patterns that carry over to new text. The gap between 6.47 and 8.64 is the same training-versus-test gap you met on Day 5.
- **Scrambled text, 29.79:** worse than blind guessing. The model confidently expects English-like patterns ("t" then "h"), and shuffled text keeps breaking them, so it is punished for being confidently wrong.

Real LLMs are evaluated the same way, with tokens instead of characters and held-out text measured in millions of words.

</details>
