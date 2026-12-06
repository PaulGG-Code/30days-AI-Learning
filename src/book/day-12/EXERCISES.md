These exercises practise spotting the context-vector bottleneck, computing attention weights by hand, and building an attention matrix in code.

## Exercise 1: Where is the bottleneck?

A Seq2Seq model without attention uses a context vector of 256 numbers. It is asked to translate (a) a 5-word sentence and (b) a 60-word sentence full of names and dates.

1. For which input is the translation more likely to lose details, and why?
2. Making the context vector 10 times larger helps a little. Why does it not solve the problem?
3. How does attention change what the decoder has access to?

<details>
<summary>Show answer</summary>

1. The **60-word sentence**. Both inputs are compressed into the same 256 numbers. Five words fit comfortably; sixty words with exact names and dates do not, and the encoder's final state tends to remember the last words best and the first ones worst (the fading memory from Day 9).
2. The vector is still a *fixed* size, while inputs can be any length. Whatever size you pick, there is a longer document that overflows it. A bigger vector also means many more weights to train. The problem is the design (everything through one summary), not the number.
3. With attention, the decoder keeps access to **all** of the encoder's hidden states, one per input word, and at each step builds a fresh context vector from the ones that matter for the word it is writing. When it needs the date, it can look back at the date. The amount of information available now grows with the length of the input.

</details>

## Exercise 2: Attention weights by hand

An encoder has read three words and produced these hidden states (the values): A = `[1, 0]`, B = `[0, 1]`, C = `[1, 1]`. At some decoder step, the alignment scores for A, B and C come out as 2, 0 and 0.

1. Turn the scores into attention weights with a softmax. (Use e^2 ≈ 7.39 and e^0 = 1.)
2. Compute the context vector as the weighted sum of the hidden states.
3. What would the weights be if all three scores were equal, and what would that mean?

<details>
<summary>Show answer</summary>

1. Exponentials: 7.39, 1, 1. Their sum is 9.39. Weights: 7.39 / 9.39 ≈ **0.79** for A, and 1 / 9.39 ≈ **0.11** each for B and C. They add up to 1 (0.79 + 0.11 + 0.11 = 1.01 only because of rounding).
2. Context = 0.79 × `[1, 0]` + 0.11 × `[0, 1]` + 0.11 × `[1, 1]` = `[0.79 + 0.11, 0.11 + 0.11]` = **`[0.90, 0.22]`**. It is mostly A, with a little of B and C blended in (with unrounded weights the result is `[0.89, 0.21]`).
3. Equal scores give equal weights of 1/3 each, whatever the scores are. The context vector is then the plain average of all hidden states: the decoder is not focusing on anything, which is close to what the single fixed context vector gave it before attention existed.

Notice that a score of 0 does not mean a weight of 0. The softmax only cares about the *differences* between scores, and every input always gets at least a little weight.

</details>

## Exercise 3: One step of attention

Open the "Run it" tab and pick `exercise_3_attention_step.py` from the file list. The encoder states for "I love green tea" are given, along with a query from a decoder that is about to write the word for "green". Complete:

- `softmax(scores)`: exponentiate the scores and divide by their sum.
- `attend(query, states)`: compute one score per input word (`states @ query`), turn the scores into weights with `softmax`, and return the weights together with the context vector (`weights @ states`).

You are done when the weights sum to 1 and "green" has the largest weight.

<details>
<summary>Show answer</summary>

```python
import numpy as np

np.set_printoptions(precision=2, suppress=True)

source_words = ["I", "love", "green", "tea"]
# One encoder hidden state per input word (hand-made, 3 numbers each)
encoder_states = np.array([
    [1.0, 0.0, 0.0],   # I
    [0.0, 1.0, 0.0],   # love
    [0.0, 0.0, 1.0],   # green
    [0.0, 0.5, 0.5],   # tea
])


def softmax(scores):
    """Turn scores into positive weights that sum to 1."""
    exp = np.exp(scores - np.max(scores))
    return exp / exp.sum()


def attend(query, states):
    """Return (attention weights, context vector) for one decoder step."""
    scores = states @ query          # one dot-product score per input word
    weights = softmax(scores)        # scores -> weights that sum to 1
    context = weights @ states       # weighted sum of the encoder states
    return weights, context


# The decoder is about to write the word for "green"
query = np.array([0.0, 0.0, 3.0])
weights, context = attend(query, encoder_states)

for word, weight in zip(source_words, weights):
    print(f"{word:<6}{weight:.2f}")
print("Sum of weights:", round(float(weights.sum()), 2))
print("Context vector:", context)
```

Expected output:

```
I     0.04
love  0.04
green 0.76
tea   0.17
Sum of weights: 1.0
Context vector: [0.04 0.12 0.84]
```

"green" gets most of the attention (0.76) because its vector points the same way as the query, giving the largest dot product. "tea" gets a noticeable share (0.17) because its vector is partly similar to the query. "I" and "love" score 0 but still receive a small weight each: a softmax never gives exactly zero. The context vector is the blend the decoder receives, dominated by the third dimension. Subtracting `np.max(scores)` before `np.exp` does not change the result; it only stops the numbers from overflowing when scores are large.

</details>

## Exercise 4: A full attention matrix

Open the "Run it" tab and pick `exercise_4_attention_matrix.py` from the file list. It sets up the translation of "I love green tea" into "j'adore le thé vert", with one query per output word. Complete `attention_matrix(queries, states, sharpness)` so that it returns one row of attention weights per output word, multiplying the scores by `sharpness` before the softmax. Then print, for each output word, the input word with the largest weight.

You are done when you can answer: what happens to the weights as `sharpness` goes from 1 to 20? And what does the alignment show about the words "green" and "tea"?

<details>
<summary>Show answer</summary>

```python
import numpy as np

np.set_printoptions(precision=2, suppress=True)

# English "green tea" becomes French "thé vert": the word order is swapped.
source_words = ["I", "love", "green", "tea"]
target_words = ["j'", "adore", "le", "thé", "vert"]

# Hand-made vectors; the 4 dimensions loosely mean [person, feeling, colour, drink]
encoder_states = np.array([
    [1.0, 0.0, 0.0, 0.0],   # I
    [0.0, 1.0, 0.0, 0.0],   # love
    [0.0, 0.0, 1.0, 0.2],   # green
    [0.0, 0.0, 0.2, 1.0],   # tea
])
# One query per output word: what the decoder is looking for at that step
queries = np.array([
    [1.0, 0.0, 0.0, 0.0],   # j'
    [0.0, 1.0, 0.0, 0.0],   # adore
    [0.0, 0.0, 0.2, 0.6],   # le   (the article that goes with "thé")
    [0.0, 0.0, 0.0, 1.0],   # thé
    [0.0, 0.0, 1.0, 0.0],   # vert
])


def softmax(scores):
    exp = np.exp(scores - np.max(scores))
    return exp / exp.sum()


def attention_matrix(queries, states, sharpness):
    """One row of attention weights per output word."""
    rows = []
    for query in queries:
        scores = sharpness * (states @ query)
        rows.append(softmax(scores))
    return np.array(rows)


for sharpness in [1, 5, 20]:
    matrix = attention_matrix(queries, encoder_states, sharpness)
    print(f"\nSharpness {sharpness}")
    print(f"{'':<8}" + "".join(f"{word:>7}" for word in source_words))
    for word, row in zip(target_words, matrix):
        print(f"{word:<8}" + "".join(f"{weight:>7.2f}" for weight in row))

print("\nAlignment (sharpness 5):")
matrix = attention_matrix(queries, encoder_states, 5)
for word, row in zip(target_words, matrix):
    print(f"  {word:<6} <- {source_words[int(np.argmax(row))]}")
```

Expected output:

```
Sharpness 1
              I   love  green    tea
j'         0.48   0.17   0.17   0.17
adore      0.17   0.48   0.17   0.17
le         0.19   0.19   0.26   0.36
thé        0.17   0.17   0.21   0.46
vert       0.17   0.17   0.46   0.21

Sharpness 5
              I   love  green    tea
j'         0.98   0.01   0.01   0.01
adore      0.01   0.98   0.01   0.01
le         0.03   0.03   0.16   0.78
thé        0.01   0.01   0.02   0.97
vert       0.01   0.01   0.97   0.02

Sharpness 20
              I   love  green    tea
j'         1.00   0.00   0.00   0.00
adore      0.00   1.00   0.00   0.00
le         0.00   0.00   0.00   1.00
thé        0.00   0.00   0.00   1.00
vert       0.00   0.00   1.00   0.00

Alignment (sharpness 5):
  j'     <- I
  adore  <- love
  le     <- tea
  thé    <- tea
  vert   <- green
```

With sharpness 1 the weights are spread out: the best match gets under half the attention. At 5 the focus is clear, and at 20 each row is practically a hard lookup of a single input word. Attention can sit anywhere between "average everything" and "pick exactly one"; a trained model controls this itself, because it learns the vectors that produce the scores.

The alignment shows the crossing: "thé" (4th output word) attends to "tea" (4th input word) and "vert" (5th) attends to "green" (3rd). French puts the adjective after the noun, and attention handles the reordering without any special rule, because each output word simply looks for the input it needs wherever it is. The article "le" has no English counterpart, so it borrows from the noun it belongs to.

</details>
