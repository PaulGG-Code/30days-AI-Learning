These exercises practise seeing why one-hot vectors carry no meaning, how Word2Vec gets its training examples, and doing arithmetic with word vectors.

## Exercise 1: What one-hot vectors cannot say

Your vocabulary has five words, in this order: `["apple", "cat", "dog", "king", "queen"]`.

1. Write the one-hot vectors for "cat", "dog" and "apple".
2. Compute the dot product of "cat" with "dog", and of "cat" with "apple" (multiply the vectors position by position and add up).
3. A real vocabulary has 50,000 words. How many numbers does a one-hot vector need per word, compared with a 300-dimensional embedding? What do your answers to part 2 tell you about why embeddings are needed?

<details>
<summary>Show answer</summary>

1. cat = `[0, 1, 0, 0, 0]`, dog = `[0, 0, 1, 0, 0]`, apple = `[1, 0, 0, 0, 0]`.
2. cat · dog = 0 and cat · apple = 0. Two different one-hot vectors never have a 1 in the same position, so every product in the sum is zero.
3. A one-hot vector needs 50,000 numbers per word (all zero but one); an embedding needs 300.

The dot product, and therefore the cosine similarity, between any two different words is always exactly 0. To a model using one-hot vectors, "cat" is precisely as unrelated to "dog" as it is to "apple". Anything it learns about cats tells it nothing about dogs. Embeddings fix this by placing "cat" and "dog" close together, so that knowledge about one transfers to the other, and they do it with far fewer numbers.

</details>

## Exercise 2: Collect Skip-gram training pairs

Skip-gram learns from (centre word, context word) pairs taken from a sliding window. Use a window of 2 words on each side.

1. In "the hungry cat drinks warm milk", list the pairs for the centre word "cat".
2. In "the hungry dog drinks cold water", list the pairs for the centre word "dog".
3. "cat" and "dog" never appear in the same sentence here. Explain, using your pairs, why their vectors will still end up similar after training.

<details>
<summary>Show answer</summary>

1. (cat, the), (cat, hungry), (cat, drinks), (cat, warm)
2. (dog, the), (dog, hungry), (dog, drinks), (dog, cold)
3. Training nudges the vector of the centre word so that it scores highly with each of its context words. "cat" is pulled toward "the", "hungry" and "drinks"; "dog" is pulled toward exactly the same three words. Two vectors that are repeatedly pulled toward the same targets end up near each other. The differences ("warm" against "cold") keep them from becoming identical.

This is the distributional hypothesis at work: the model never learns what a cat *is*, only what company the word keeps, and words that keep the same company end up as neighbours.

</details>

## Exercise 3: Measure how similar two words are

Open the "Run it" tab and pick `exercise_3_cosine_similarity.py` from the file list. It contains seven words with hand-made 3-number vectors whose dimensions loosely mean royalty, animal and food. Complete:

- `cosine_similarity(a, b)`: the dot product of the two vectors divided by the product of their lengths.
- `most_similar(word, top_n=2)`: the `top_n` other words with the highest cosine similarity to `word`.

You are done when "king vs queen" prints a value close to 1, "king vs apple" a value close to 0, and each word's nearest neighbour comes from its own group.

<details>
<summary>Show answer</summary>

```python
import numpy as np

# Toy 3-number embeddings. The dimensions loosely mean:
# [royalty, animal, food]
word_to_vec = {
    "king":   np.array([0.9, 0.1, 0.0]),
    "queen":  np.array([0.8, 0.2, 0.1]),
    "throne": np.array([0.7, 0.0, 0.0]),
    "cat":    np.array([0.1, 0.9, 0.2]),
    "dog":    np.array([0.0, 0.8, 0.3]),
    "apple":  np.array([0.0, 0.1, 0.9]),
    "bread":  np.array([0.1, 0.0, 0.8]),
}


def cosine_similarity(a, b):
    """Cosine of the angle between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def most_similar(word, top_n=2):
    """Return the top_n other words closest to `word`, with their similarity."""
    scores = []
    for other, vector in word_to_vec.items():
        if other != word:
            scores.append((cosine_similarity(word_to_vec[word], vector), other))
    scores.sort(reverse=True)
    return [(other, round(float(score), 2)) for score, other in scores[:top_n]]


print("king vs queen:", round(float(cosine_similarity(word_to_vec["king"], word_to_vec["queen"])), 2))
print("king vs apple:", round(float(cosine_similarity(word_to_vec["king"], word_to_vec["apple"])), 2))
for word in ["king", "cat", "apple"]:
    print(f"Most similar to {word}: {most_similar(word)}")
```

Expected output:

```
king vs queen: 0.98
king vs apple: 0.01
Most similar to king: [('throne', 0.99), ('queen', 0.98)]
Most similar to cat: [('dog', 0.98), ('queen', 0.36)]
Most similar to apple: [('bread', 0.99), ('dog', 0.45)]
```

Each word's closest neighbour belongs to the same group (royalty, animals, food), and the similarity falls off sharply after that: for "cat", "dog" scores 0.98 and the runner-up only 0.36. Cosine similarity compares the *direction* of two vectors and ignores their length, which is why "throne" `[0.7, 0, 0]` and "king" `[0.9, 0.1, 0]` are almost identical in its eyes: both point almost purely along the royalty axis.

</details>

## Exercise 4: Solve analogies with vector arithmetic

Open the "Run it" tab and pick `exercise_4_word_analogies.py` from the file list. Complete `analogy(a, b, c)`, which answers "a is to b as c is to ?":

1. Build the target vector `vector(b) - vector(a) + vector(c)`.
2. Compare the target with every word except `a`, `b` and `c` using the cosine similarity from Exercise 3.
3. Return the most similar word.

You are done when the first line prints "man is to king as woman is to queen".

<details>
<summary>Show answer</summary>

```python
import numpy as np

# Toy embeddings. The dimensions loosely mean: [royalty, male, female, young]
word_to_vec = {
    "king":     np.array([0.9, 0.9, 0.1, 0.1]),
    "queen":    np.array([0.9, 0.1, 0.9, 0.1]),
    "man":      np.array([0.1, 0.9, 0.1, 0.1]),
    "woman":    np.array([0.1, 0.1, 0.9, 0.1]),
    "prince":   np.array([0.9, 0.9, 0.1, 0.9]),
    "princess": np.array([0.9, 0.1, 0.9, 0.9]),
    "boy":      np.array([0.1, 0.9, 0.1, 0.9]),
    "girl":     np.array([0.1, 0.1, 0.9, 0.9]),
}


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def analogy(a, b, c):
    """Solve 'a is to b as c is to ?' and return the best matching word."""
    target = word_to_vec[b] - word_to_vec[a] + word_to_vec[c]
    best_word, best_score = None, -1.0
    for word, vector in word_to_vec.items():
        if word in (a, b, c):          # the question words are not allowed as answers
            continue
        score = cosine_similarity(target, vector)
        if score > best_score:
            best_word, best_score = word, score
    return best_word


print("man is to king as woman is to", analogy("man", "king", "woman"))
print("king is to prince as queen is to", analogy("king", "prince", "queen"))
print("girl is to boy as princess is to", analogy("girl", "boy", "princess"))
```

Expected output:

```
man is to king as woman is to queen
king is to prince as queen is to princess
girl is to boy as princess is to prince
```

Follow the first one by hand. king − man = `[0.8, 0, 0, 0]`: subtracting "man" removes the maleness and leaves pure royalty. Adding "woman" `[0.1, 0.1, 0.9, 0.1]` gives `[0.9, 0.1, 0.9, 0.1]`, which is exactly the vector for "queen". The difference between two word vectors captures a *relationship* (here, "add royalty"), and that relationship can be applied to another word.

In this exercise the dimensions were designed by hand so the arithmetic comes out perfectly. Real embeddings learn their dimensions from text, the dimensions have no neat names, and analogies work only approximately, which is why the question words are excluded from the candidates: without that rule the nearest word to king − man + woman is often just "king" itself.

</details>
