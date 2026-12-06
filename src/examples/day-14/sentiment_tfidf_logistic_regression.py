"""
Day 14 Example: Sentiment Analysis You Can Run in the Browser (scikit-learn only)

The weekend challenge builds a sentiment classifier with Keras and word embeddings,
which needs TensorFlow. This script solves the same task with tools from Week 1 and
Day 10: clean the text, turn each review into numbers (TF-IDF: a word count that
gives rare words more weight than common ones), and train a logistic regression.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# 1. A small hand-written dataset: 1 = positive review, 0 = negative review
positive = [
    "This movie was fantastic, I loved every minute of it",
    "Absolutely brilliant and captivating, a must watch",
    "The acting was superb and the story was moving",
    "A wonderful film with a great cast",
    "I really enjoyed this, funny and heartwarming",
    "Great direction, great music, a beautiful film",
    "One of the best movies I have seen this year",
    "Loved the characters and the clever plot",
    "An amazing story, beautifully told",
    "Funny, smart and full of heart, I loved it",
    "The cast was excellent and the ending was perfect",
    "A delightful and enjoyable movie for the whole family",
    "Superb acting and a wonderful, touching story",
    "I enjoyed every scene, simply brilliant",
    "A great film, exciting from start to finish",
    "Beautiful pictures and an excellent script",
    "This was a fantastic and enjoyable surprise",
    "Perfect pacing, amazing cast, I loved it",
]
negative = [
    "Terrible film, a complete waste of time and money",
    "I hated it, the worst movie I have seen this year",
    "Boring plot and awful acting",
    "The story was dull and the ending was terrible",
    "A bad script and a boring, slow film",
    "I was bored the whole time, what a waste",
    "Awful, I walked out after an hour",
    "The worst acting I have ever seen",
    "Dull characters and a predictable, boring plot",
    "A terrible, disappointing mess",
    "Poor direction and a horrible script",
    "I hated the characters and the story made no sense",
    "Slow, dull and disappointing from start to finish",
    "A waste of a great cast, the film was awful",
    "Horrible music and bad acting, I hated it",
    "Disappointing and boring, not worth the money",
    "The plot was a predictable mess, a bad film",
    "Poor pacing, terrible ending, a waste of time",
]
texts = positive + negative
labels = np.array([1] * len(positive) + [0] * len(negative))

# 2. Split: the model never sees the test reviews while it learns
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.33, random_state=42, stratify=labels
)

# 3. Preprocess and vectorize. TfidfVectorizer lowercases, strips punctuation,
#    tokenizes, and (with stop_words) drops very common words like "the" and "was".
vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)  # learn the vocabulary on training data only
X_test_vec = vectorizer.transform(X_test)
print(f"Training reviews: {len(X_train)}, test reviews: {len(X_test)}")
print(f"Vocabulary size: {len(vectorizer.vocabulary_)} words")

# 4. Train and evaluate
model = LogisticRegression(random_state=42)
model.fit(X_train_vec, y_train)
predictions = model.predict(X_test_vec)
print("\nResults on the test reviews:")
print(classification_report(y_test, predictions, target_names=["negative", "positive"]))
print(f"With only {len(X_test)} test reviews, one mistake moves accuracy by {100 / len(X_test):.0f} points,")
print("so treat this score as a rough guide. Real projects use thousands of reviews.\n")

# 5. Look inside: which words push a review towards each label?
vocabulary = np.array(vectorizer.get_feature_names_out())
order = np.argsort(model.coef_[0])
print("Most negative words:", ", ".join(vocabulary[order[:6]]))
print("Most positive words:", ", ".join(vocabulary[order[-6:][::-1]]))

# 6. Try it on new sentences, including one that this simple model gets wrong
new_reviews = [
    "A brilliant and funny film",
    "Dull and boring, I hated it",
    "This movie was not great",
]
print("\nNew reviews:")
probabilities = model.predict_proba(vectorizer.transform(new_reviews))[:, 1]
for review, p in zip(new_reviews, probabilities):
    label = "positive" if p >= 0.5 else "negative"
    print(f"  {review!r:35} -> {label} (probability of positive: {p:.2f})")

print("\nThe last one is the limit of counting words: 'not' is dropped as a stop word,")
print("and word counts ignore order, so 'not great' looks just like 'great'.")
print("Models that read words in order (RNNs, Transformers) can handle this.")
