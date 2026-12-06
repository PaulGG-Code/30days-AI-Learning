"""
Day 14, Exercise 3: Turn reviews into numbers by hand (bag of words)

Before any model can read a review, the text must become numbers. Build the
simplest version yourself: clean each review, build a vocabulary, and count how
often each vocabulary word appears in each review.
"""
import string

reviews = [
    "Great film, great cast!",
    "A boring film.",
    "Not great, not boring.",
]
stop_words = {"a", "the", "and"}


def preprocess(text):
    """Return a list of clean words: lowercase, no punctuation, no stop words."""
    # TODO 1: lowercase the text, remove punctuation (see string.punctuation),
    #         split it into words, and drop the words in stop_words.
    return text.split()  # placeholder: no cleaning at all


def count_vector(words, vocabulary):
    """Return a list with one count per vocabulary word."""
    # TODO 2: for each word in vocabulary, count how often it occurs in words.
    return [0 for _ in vocabulary]  # placeholder: all zeros


cleaned = [preprocess(review) for review in reviews]
vocabulary = sorted(set(word for words in cleaned for word in words))

print("Vocabulary:", vocabulary)
for review, words in zip(reviews, cleaned):
    print(f"{review!r:28} -> {count_vector(words, vocabulary)}")
