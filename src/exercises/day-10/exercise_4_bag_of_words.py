"""
Day 10, Exercise 4: Build a bag-of-words by hand

Your job: turn three short documents into rows of numbers. First collect the
vocabulary, then count how often each vocabulary word appears in each document.
"""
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
    # TODO: collect every token from every list (a set removes duplicates)
    #       and return them as a sorted list
    return []


def to_vector(tokens, vocabulary):
    """Return a list of counts, one for each vocabulary word."""
    # TODO: for each word in the vocabulary, count how often it occurs in tokens
    return []


token_lists = [preprocess(document) for document in documents]
vocabulary = build_vocabulary(token_lists)
print("Vocabulary:", vocabulary)
for document, tokens in zip(documents, token_lists):
    print(to_vector(tokens, vocabulary), "<-", document)

# TODO (last part): build the vectors for "dog chased cat" and "cat chased dog"
#       and print whether they are equal.
