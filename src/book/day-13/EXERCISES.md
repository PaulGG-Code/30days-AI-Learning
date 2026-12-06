These exercises practise the mechanics of self-attention: turning scores into weights, and seeing why a Transformer needs positional encodings.

## Exercise 1: Attention weights by hand

A model is processing the sentence "the cat sat" and is currently focused on the word "sat". The dot products of the query for "sat" with the three keys give these scores: "the" 0, "cat" 2, "sat" 0. (Ignore the scaling step for this exercise.)

Use the softmax to turn the scores into attention weights, rounded to two decimals. Then say in one sentence what the weights mean for the output vector of "sat". You will need e^0 = 1 and e^2 ≈ 7.39.

<details>
<summary>Show answer</summary>

Softmax divides each exponential by the sum of all of them. The sum is 1 + 7.39 + 1 = 9.39.

- "the": 1 / 9.39 ≈ 0.11
- "cat": 7.39 / 9.39 ≈ 0.79
- "sat": 1 / 9.39 ≈ 0.11

The weights sum to 1 (up to rounding). The output for "sat" is the weighted sum of the three value vectors, so it is made of about 79% of the value of "cat" and about 11% each of "the" and "sat". In other words, the new representation of "sat" now carries information about who is sitting.

</details>

## Exercise 2: Why word order needs help

"dog bites man" and "man bites dog" contain exactly the same words. Suppose a Transformer had no positional encodings at all.

1. Would the word "dog" get the same output vector from self-attention in both sentences, or a different one? Explain why.
2. An RNN from Day 9 does not need positional encodings. Why not?

<details>
<summary>Show answer</summary>

1. The same. Self-attention computes a score between every pair of words from their vectors alone, then takes a weighted sum. Nothing in that calculation depends on where a word stands, so the same set of words always produces the same output for each word, whatever the order. The model could not tell who bit whom. Positional encodings fix this by adding a different pattern to each position, so "dog" in first place and "dog" in last place enter the model as different vectors.
2. An RNN reads the words one after another and updates its hidden state at each step, so the order is built into the way it processes the sentence. The Transformer gave up that step-by-step reading to gain parallel processing, and positional encodings are the price.

</details>

## Exercise 3: Compute self-attention yourself

Open the "Run it" tab and pick `exercise_3_attention_weights.py` from the file list. The file contains small query, key and value matrices for the words "cats chase mice" and two unfinished functions. As it stands, every word gets equal weights of 0.33.

Complete `softmax()` and the score calculation in `attention()` so the script does scaled dot-product attention: scores are the queries times the keys, divided by the square root of the key size; the softmax of the scores gives the weights; the weights times the values give the output. You are done when every row of weights still sums to 1 but the rows are no longer equal.

<details>
<summary>Show answer</summary>

```python
import numpy as np

np.set_printoptions(precision=2, suppress=True)

words = ["cats", "chase", "mice"]

Q = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])   # queries, one row per word
K = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])   # keys
V = np.array([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]]) # values


def softmax(scores):
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


def attention(Q, K, V):
    d = K.shape[1]
    scores = Q @ K.T / np.sqrt(d)
    weights = softmax(scores)
    output = weights @ V
    return weights, output


weights, output = attention(Q, K, V)
print("Attention weights (rows = cats, chase, mice):")
print(weights)
print("Row sums:", weights.sum(axis=1))
print("Output vectors:")
print(output)
```

Expected output:

```
Attention weights (rows = cats, chase, mice):
[[0.28 0.14 0.58]
 [0.05 0.19 0.77]
 [0.1  0.1  0.81]]
Row sums: [1. 1. 1.]
Output vectors:
[[5.72 4.28]
 [4.29 5.71]
 [5.   5.  ]]
```

Every word puts most of its weight on "mice", because the key of "mice" (`[2, 2]`) has the largest dot product with all three queries. The output of "mice" is `[5, 5]`: mostly its own value, plus equal small parts of the other two.

</details>

## Exercise 4: Test what positional encoding changes

Open the "Run it" tab and pick `exercise_4_word_order.py`. It gives you a working `attention()` function, a `positional_encoding()` function and the two sentences from Exercise 2. The placeholders make it print `False` and `True`, which is the wrong way round.

Run attention on both sentences, first on the plain word vectors and then on the word vectors with the positional encoding added, and store the output row that belongs to "dog" each time. You are done when the script reports that "dog" gets the same output without positions (`True`) and a different output with positions (`False`), confirming your answer to Exercise 2.

<details>
<summary>Show answer</summary>

```python
import numpy as np

np.set_printoptions(precision=2, suppress=True)
rng = np.random.default_rng(1)
d_model = 4

vocabulary = ["dog", "bites", "man"]
embedding = {word: rng.normal(size=d_model) for word in vocabulary}
W_query = rng.normal(size=(d_model, d_model))
W_key = rng.normal(size=(d_model, d_model))
W_value = rng.normal(size=(d_model, d_model))


def attention(x):
    Q, K, V = x @ W_query, x @ W_key, x @ W_value
    scores = Q @ K.T / np.sqrt(d_model)
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return (exp / exp.sum(axis=1, keepdims=True)) @ V


def positional_encoding(length, dim):
    positions = np.arange(length)[:, None]
    pair_index = np.arange(0, dim, 2)[None, :]
    angles = positions / (10000 ** (pair_index / dim))
    encoding = np.zeros((length, dim))
    encoding[:, 0::2] = np.sin(angles)
    encoding[:, 1::2] = np.cos(angles)
    return encoding


def embed(sentence):
    """Stack the word vectors of a sentence into a matrix, one row per word."""
    return np.array([embedding[word] for word in sentence])


sentence_a = ["dog", "bites", "man"]
sentence_b = ["man", "bites", "dog"]

# Without positional encoding
out_a = attention(embed(sentence_a))
out_b = attention(embed(sentence_b))
dog_a_plain = out_a[0]   # "dog" is the first word of sentence_a
dog_b_plain = out_b[2]   # "dog" is the last word of sentence_b

# With positional encoding added to the word vectors
positions = positional_encoding(3, d_model)
out_a = attention(embed(sentence_a) + positions)
out_b = attention(embed(sentence_b) + positions)
dog_a_pos = out_a[0]
dog_b_pos = out_b[2]

print("dog without positions:", dog_a_plain, "vs", dog_b_plain)
print("dog with positions:   ", dog_a_pos, "vs", dog_b_pos)
print("Without positions, 'dog' gets the same output in both sentences:",
      np.allclose(dog_a_plain, dog_b_plain))
print("With positions,    'dog' gets the same output in both sentences:",
      np.allclose(dog_a_pos, dog_b_pos))
```

Expected output:

```
dog without positions: [-0.48  0.63  2.15 -0.79] vs [-0.48  0.63  2.15 -0.79]
dog with positions:    [ 1.12  1.06  0.1  -1.67] vs [ 1.34  0.86 -0.69 -1.56]
Without positions, 'dog' gets the same output in both sentences: True
With positions,    'dog' gets the same output in both sentences: False
```

Without positions the two "dog" vectors are identical, digit for digit: attention alone cannot see order. Once a position pattern is added, "dog" as the first word and "dog" as the last word become different inputs and get different outputs.

</details>
