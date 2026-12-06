"""
Day 10 Example: Text Preprocessing and Bag-of-Words, No Downloads Needed
Part 1 walks through the preprocessing steps from the lesson using only
Python's standard library (the NLTK versions need data files that cannot be
downloaded in the browser).
Part 2 turns sentences into numbers with a bag-of-words and trains a tiny
sentiment classifier with scikit-learn.
"""
import re
import string
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# A small hand-written stop word list (NLTK's English list has about 180 words)
STOP_WORDS = {"the", "a", "an", "is", "are", "was", "were", "and", "or", "of",
              "to", "in", "on", "it", "this", "that", "over", "i", "my", "with"}


def tokenize(text):
    """Split text into words and punctuation marks."""
    return re.findall(r"[A-Za-z0-9']+|[^\sA-Za-z0-9]", text)


def simple_stem(word):
    """A very crude stemmer: chop off a few common English endings."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    return word


# ---------------- Part 1: preprocessing step by step ----------------
text = "The quick brown foxes are jumping over the lazy dogs!"
print("Original:           ", text)

tokens = tokenize(text)
print("1. Tokenized:       ", tokens)

tokens = [t.lower() for t in tokens]
print("2. Lowercased:      ", tokens)

tokens = [t for t in tokens if t not in string.punctuation]
print("3. No punctuation:  ", tokens)

tokens = [t for t in tokens if t not in STOP_WORDS]
print("4. No stop words:   ", tokens)

stems = [simple_stem(t) for t in tokens]
print("5. Stemmed:         ", stems)
print("   (stems need not be real words; a lemmatizer would look them up in a dictionary)")

print("\nWord counts:", Counter(stems).most_common(3))

# ---------------- Part 2: from words to numbers ----------------
reviews = [
    ("I love this product, it works great", 1),
    ("Great quality and great price", 1),
    ("Fantastic, I love it", 1),
    ("Very happy with this purchase", 1),
    ("Terrible product, complete waste of money", 0),
    ("I hate it, it broke after a week", 0),
    ("Awful quality, very disappointing", 0),
    ("Not happy, a waste of money", 0),
]
texts = [review for review, label in reviews]
labels = [label for review, label in reviews]

# CountVectorizer lowercases, tokenizes and counts words for us.
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)      # one row per review, one column per word
vocabulary = vectorizer.get_feature_names_out()

print(f"\nBag-of-words matrix: {X.shape[0]} reviews x {X.shape[1]} vocabulary words")
print("First review:", repr(texts[0]))
row = X[0].toarray()[0]
print("Its non-zero columns:", {str(vocabulary[i]): int(row[i]) for i in row.nonzero()[0]})

# Any classifier from Week 1 can now learn from these numbers.
model = LogisticRegression().fit(X, labels)

weights = sorted(zip(model.coef_[0], vocabulary))
print("\nMost negative words:", [str(word) for weight, word in weights[:4]])
print("Most positive words:", [str(word) for weight, word in weights[-4:]])

for sentence in ["I love the quality", "what a waste", "not great"]:
    prediction = model.predict(vectorizer.transform([sentence]))[0]
    print(f"{sentence!r:24} -> {'positive' if prediction == 1 else 'negative'}")

print("\nNote the last one: a bag-of-words ignores word order, so 'not great' is")
print("judged by its words one at a time. Fixing that needs models that read")
print("sequences, like the RNNs from Day 9.")
