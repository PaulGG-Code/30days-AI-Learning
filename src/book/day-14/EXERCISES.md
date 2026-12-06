These exercises review Week 2 and walk through the weekend challenge in a form that runs in the browser: turning text into numbers and training a sentiment classifier.

## Exercise 1: Pick the architecture

For each task, name the Week 2 architecture you would reach for first (CNN, RNN/LSTM, or Transformer) and give a one-sentence reason.

1. Deciding whether a photo of a leaf shows a healthy or a diseased plant.
2. Translating long paragraphs from English to Spanish, trained on millions of sentence pairs.
3. Predicting tomorrow's temperature from the last 30 daily readings on a small device.

<details>
<summary>Show answer</summary>

1. **CNN.** The input is an image, and convolutional layers are built to detect local visual patterns (spots, edges, textures) wherever they appear.
2. **Transformer.** Self-attention connects any two words directly, however far apart, and processes the whole sequence in parallel, which is what makes training on millions of long examples practical.
3. **RNN/LSTM.** The data is a short sequence where order matters, and a small recurrent network is cheap enough for a small device. (A Transformer could do it, but its advantages only show with long sequences and lots of data.)

</details>

## Exercise 2: When cleaning text goes wrong

The challenge code removes stop words. In NLTK's English list, "not" is a stop word. Take the two reviews "This film is good" and "This film is not good".

1. What does each review look like after lowercasing and stop word removal? ("this" and "is" are stop words too.)
2. What problem does that cause for a sentiment model, and what are two ways to avoid it?

<details>
<summary>Show answer</summary>

1. Both become `film good`. The two reviews are now identical.
2. The model receives the same input for a positive and a negative review, so it cannot possibly learn to tell them apart: the information was destroyed before training started. Ways to avoid it: keep negation words by removing them from the stop word list (or skip stop word removal for sentiment tasks), or use features that capture word pairs such as "not good" (Exercise 4), or use a model that reads words in order, like an LSTM or a Transformer, on text that still contains "not".

</details>

## Exercise 3: Build a bag of words by hand

Open the "Run it" tab and pick `exercise_3_bag_of_words.py` from the file list. It holds three short reviews. As it stands, the vocabulary is messy ("Great", "great," and "great" are three different entries) and every count is zero.

Complete `preprocess()` so it lowercases the text, removes punctuation, splits it into words and drops the stop words. Then complete `count_vector()` so it counts how often each vocabulary word occurs in a review. You are done when the vocabulary has exactly five clean words and each review is a list of five counts.

<details>
<summary>Show answer</summary>

```python
import string

reviews = [
    "Great film, great cast!",
    "A boring film.",
    "Not great, not boring.",
]
stop_words = {"a", "the", "and"}


def preprocess(text):
    """Return a list of clean words: lowercase, no punctuation, no stop words."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return [word for word in text.split() if word not in stop_words]


def count_vector(words, vocabulary):
    """Return a list with one count per vocabulary word."""
    return [words.count(word) for word in vocabulary]


cleaned = [preprocess(review) for review in reviews]
vocabulary = sorted(set(word for words in cleaned for word in words))

print("Vocabulary:", vocabulary)
for review, words in zip(reviews, cleaned):
    print(f"{review!r:28} -> {count_vector(words, vocabulary)}")
```

Expected output:

```
Vocabulary: ['boring', 'cast', 'film', 'great', 'not']
'Great film, great cast!'    -> [0, 1, 1, 2, 0]
'A boring film.'             -> [1, 0, 1, 0, 0]
'Not great, not boring.'     -> [1, 0, 0, 1, 2]
```

Each review is now a row of numbers a model can learn from. Notice what was lost: the third review means "neither great nor boring", but its vector only says that "great", "boring" and "not" occurred. Word order is gone.

</details>

## Exercise 4: Train a sentiment classifier and fix its blind spot

Open the "Run it" tab and pick `exercise_4_sentiment_classifier.py`. It has a small training set that includes phrases like "not good" (negative) and "not bad" (positive), and a placeholder model that always answers "positive" (accuracy 0.50).

Complete `train_and_test()`: build a `TfidfVectorizer` with the given `ngram_range`, fit it on the training texts, train a `LogisticRegression(C=10, random_state=0)` and predict the test texts. The script runs your function twice: once with single words, and once with single words plus word pairs. You are done when the second run reaches accuracy 1.00, and you can explain why the first one does not.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

train_texts = [
    "a good film", "really good acting", "good story and good music",
    "I loved it", "great fun", "a great and happy ending",
    "a bad film", "really bad acting", "bad story and bad music",
    "I hated it", "boring and sad", "a sad and boring ending",
    "not good", "not good at all", "the acting was not good", "not great",
    "not bad", "not bad at all", "the acting was not bad", "not boring",
]
train_labels = np.array([1] * 6 + [0] * 6 + [0] * 4 + [1] * 4)  # 1 = positive, 0 = negative

test_texts = ["a happy film", "a sad film", "the film was not good", "the music was not bad"]
test_labels = np.array([1, 0, 0, 1])


def train_and_test(ngram_range):
    vectorizer = TfidfVectorizer(ngram_range=ngram_range)
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    model = LogisticRegression(C=10, random_state=0)
    model.fit(X_train, train_labels)
    predictions = model.predict(X_test)
    return predictions


for name, ngram_range in [("single words", (1, 1)), ("words and pairs", (1, 2))]:
    predictions = train_and_test(ngram_range)
    accuracy = (predictions == test_labels).mean()
    print(f"{name}: accuracy {accuracy:.2f}")
    for text, predicted in zip(test_texts, predictions):
        print(f"   {text!r:26} -> {'positive' if predicted == 1 else 'negative'}")
```

Expected output:

```
single words: accuracy 0.75
   'a happy film'             -> positive
   'a sad film'               -> negative
   'the film was not good'    -> positive
   'the music was not bad'    -> positive
words and pairs: accuracy 1.00
   'a happy film'             -> positive
   'a sad film'               -> negative
   'the film was not good'    -> negative
   'the music was not bad'    -> positive
```

With single words, "the film was not good" is just the words "not" and "good" (plus neutral ones). "good" pulls towards positive, and "not" appears equally often in positive and negative training reviews, so it tells the model nothing. With `ngram_range=(1, 2)` the pair "not good" becomes a feature of its own, and the model learns that this pair is negative and "not bad" is positive. This is a small step towards what RNNs and Transformers do far better: using the context of a word, not just the word.

</details>
