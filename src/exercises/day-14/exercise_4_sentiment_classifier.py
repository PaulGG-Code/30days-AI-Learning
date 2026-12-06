"""
Day 14, Exercise 4: Train a sentiment classifier and fix its blind spot

Part 1: replace the "always positive" placeholder with a real model:
        TfidfVectorizer + LogisticRegression.
Part 2: make the model see word pairs such as "not good" by using
        ngram_range=(1, 2) in the vectorizer, and compare the predictions.
"""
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
    # TODO 1: create a TfidfVectorizer(ngram_range=ngram_range), fit_transform it
    #         on train_texts and transform test_texts.
    # TODO 2: fit a LogisticRegression(C=10, random_state=0) on the training
    #         vectors and predict the labels of the test vectors.
    predictions = np.ones(len(test_texts), dtype=int)  # placeholder: always "positive"
    return predictions


for name, ngram_range in [("single words", (1, 1)), ("words and pairs", (1, 2))]:
    predictions = train_and_test(ngram_range)
    accuracy = (predictions == test_labels).mean()
    print(f"{name}: accuracy {accuracy:.2f}")
    for text, predicted in zip(test_texts, predictions):
        print(f"   {text!r:26} -> {'positive' if predicted == 1 else 'negative'}")
