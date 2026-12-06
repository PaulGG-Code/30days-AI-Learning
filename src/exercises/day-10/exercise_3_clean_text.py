"""
Day 10, Exercise 3: Build a preprocessing function

Your job: finish preprocess() so that it turns raw text into a list of clean
tokens, using the steps from today's lesson. Only the standard library is
needed (no NLTK).
"""
import string
from collections import Counter

STOP_WORDS = {"the", "a", "an", "is", "are", "was", "were", "and", "or", "of", "to",
              "in", "on", "it", "its", "this", "that", "by", "for", "with"}

text = """The explorer opened the ancient book. The book was heavy, and its pages
were covered in dust. "This book," said the explorer, "is a map of the language
of machines." The apprentice read the book by the light of the fire."""


def preprocess(text):
    """Return a list of clean tokens."""
    # TODO 1: convert the text to lowercase
    # TODO 2: remove punctuation
    #         hint: text.translate(str.maketrans("", "", string.punctuation))
    # TODO 3: split the text into tokens on whitespace
    # TODO 4: drop every token that is in STOP_WORDS
    return text.split()   # placeholder: splits on spaces and does nothing else


tokens = preprocess(text)
print("Number of tokens:", len(tokens))
print("First ten tokens:", tokens[:10])
print("Most common:", Counter(tokens).most_common(3))
