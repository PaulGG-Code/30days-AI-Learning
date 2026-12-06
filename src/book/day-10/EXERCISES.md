These exercises practise choosing preprocessing steps with care and turning text into numbers by hand and in code.

## Exercise 1: When cleaning goes wrong

You are building a sentiment classifier for film reviews and you apply the full classic pipeline: lowercase, remove punctuation, remove stop words. Your stop word list includes "not", "no" and "very" (NLTK's English list really does contain all three).

1. Write down what is left of these two reviews after preprocessing: "This film is not good." and "This film is very good!"
2. What has gone wrong, and how would you change the pipeline?
3. Name one task where removing stop words is harmless.

<details>
<summary>Show answer</summary>

1. "This film is not good." becomes `["film", "good"]`. "This film is very good!" also becomes `["film", "good"]`. ("this" and "is" are stop words too.)
2. A negative review and a positive review have become identical, so no model can tell them apart, however clever it is. The word "not" is common, but here it carries the whole meaning. The fix is to keep negation words (remove "not", "no", "never" from the stop word list) or to skip stop word removal for this task.
3. Sorting news articles by topic (sport, politics, science), or searching documents by keyword. There, the content words ("goal", "election", "galaxy") do the work and "the", "is", "not" add little.

The general point: preprocessing steps are choices, not rules. Each one throws information away, and whether that information mattered depends on the task. This is also why large modern language models skip most of these steps.

</details>

## Exercise 2: A bag-of-words by hand

Take these two sentences: "the cat chased the mouse" and "the dog chased the cat".

1. Write the vocabulary in alphabetical order.
2. Write the bag-of-words count vector for each sentence.
3. Now write the vector for "the mouse chased the cat". What do you notice when you compare it with the vector for the first sentence, and what does that tell you about this representation?

<details>
<summary>Show answer</summary>

1. Vocabulary: `["cat", "chased", "dog", "mouse", "the"]`
2. Counting each vocabulary word in turn:
   - "the cat chased the mouse" → `[1, 1, 0, 1, 2]`
   - "the dog chased the cat" → `[1, 1, 1, 0, 2]`
3. "the mouse chased the cat" → `[1, 1, 0, 1, 2]`, exactly the same as the first sentence, although who is chasing whom has been reversed.

A bag-of-words records *which* words appear and *how often*, and nothing about their order. That is good enough to tell that both sentences are about cats and chasing, and useless for telling who did what. It is also why the vocabulary word "the" gets the largest count while saying the least, which is the problem TF-IDF and stop word removal try to address.

</details>

## Exercise 3: Build a preprocessing function

Open the "Run it" tab and pick `exercise_3_clean_text.py` from the file list. As given, `preprocess` only splits the text on spaces, so the output contains tokens like `'The'`, `'book.'` and `'heavy,'`. Complete the function so that it (1) lowercases the text, (2) removes punctuation, (3) splits it into tokens, and (4) removes the stop words in `STOP_WORDS`.

You are done when the most common token is `book` with a count of 4.

<details>
<summary>Show answer</summary>

```python
import string
from collections import Counter

STOP_WORDS = {"the", "a", "an", "is", "are", "was", "were", "and", "or", "of", "to",
              "in", "on", "it", "its", "this", "that", "by", "for", "with"}

text = """The explorer opened the ancient book. The book was heavy, and its pages
were covered in dust. "This book," said the explorer, "is a map of the language
of machines." The apprentice read the book by the light of the fire."""


def preprocess(text):
    """Return a list of clean tokens."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    return [token for token in tokens if token not in STOP_WORDS]


tokens = preprocess(text)
print("Number of tokens:", len(tokens))
print("First ten tokens:", tokens[:10])
print("Most common:", Counter(tokens).most_common(3))
```

Expected output:

```
Number of tokens: 20
First ten tokens: ['explorer', 'opened', 'ancient', 'book', 'book', 'heavy', 'pages', 'covered', 'dust', 'book']
Most common: [('book', 4), ('explorer', 2), ('opened', 1)]
```

Before cleaning, "book" was counted under three different spellings (`book`, `book.` and `book,"`), and the most common token was "the". Lowercasing and removing punctuation merge the variants into one token; removing stop words lets the content words rise to the top. The order of the steps matters: the stop word list is lowercase, so lowercasing has to come first or "The" would slip through.

</details>

## Exercise 4: Build a bag-of-words in code

Open the "Run it" tab and pick `exercise_4_bag_of_words.py` from the file list. It reuses the `preprocess` function from Exercise 3. Complete:

- `build_vocabulary(token_lists)`: return a sorted list of every distinct token across all documents.
- `to_vector(tokens, vocabulary)`: return a list with one count per vocabulary word.

Then, for the last part, build the vectors for "dog chased cat" and "cat chased dog" and print whether they are equal. You are done when each of the three documents prints as a list of six numbers.

<details>
<summary>Show answer</summary>

```python
import string

STOP_WORDS = {"the", "a", "an", "is", "are", "was", "were", "and", "or", "of", "to",
              "in", "on", "it", "its", "this", "that", "by", "for", "with"}

documents = [
    "The cat sat on the mat.",
    "The dog sat on the log.",
    "The cat chased the dog, and the dog chased the cat.",
]


def preprocess(text):
    """Lowercase, remove punctuation, split, drop stop words (from Exercise 3)."""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return [token for token in text.split() if token not in STOP_WORDS]


def build_vocabulary(token_lists):
    """Return a sorted list of every distinct token."""
    vocabulary = set()
    for tokens in token_lists:
        vocabulary.update(tokens)
    return sorted(vocabulary)


def to_vector(tokens, vocabulary):
    """Return a list of counts, one for each vocabulary word."""
    return [tokens.count(word) for word in vocabulary]


token_lists = [preprocess(document) for document in documents]
vocabulary = build_vocabulary(token_lists)
print("Vocabulary:", vocabulary)
for document, tokens in zip(documents, token_lists):
    print(to_vector(tokens, vocabulary), "<-", document)

# Same words, different order: the bag-of-words cannot tell them apart
a = to_vector(preprocess("dog chased cat"), vocabulary)
b = to_vector(preprocess("cat chased dog"), vocabulary)
print("'dog chased cat' and 'cat chased dog' get the same vector:", a == b)
```

Expected output:

```
Vocabulary: ['cat', 'chased', 'dog', 'log', 'mat', 'sat']
[1, 0, 0, 0, 1, 1] <- The cat sat on the mat.
[0, 0, 1, 1, 0, 1] <- The dog sat on the log.
[2, 2, 2, 0, 0, 0] <- The cat chased the dog, and the dog chased the cat.
'dog chased cat' and 'cat chased dog' get the same vector: True
```

Every document is now a row of six numbers, whatever its length, which is the form a classifier needs. Documents 1 and 2 share only the column for "sat"; document 3 shares "cat" with the first and "dog" with the second. The last line confirms what you found by hand in Exercise 2: swapping the order of the words leaves the vector unchanged. This is what scikit-learn's `CountVectorizer` does for you in today's example.

</details>
