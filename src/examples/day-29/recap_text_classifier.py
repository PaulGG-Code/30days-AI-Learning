"""
Day 29 Example: A Recap Project That Chains the Course Together

One small project, built from ideas you met on different days:

  Day 2   data and labels              Day 5   train/test split and metrics
  Day 3   supervised learning          Day 10  turning text into numbers
  Day 4   unsupervised clustering      Day 28  handing unsure cases to a human

Task: route short customer messages to the right team
(billing, shipping or technical). The messages are generated from word lists,
so the script needs no downloads and gives the same result every time.
"""
import random
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# --- Day 2: data. Each message gets a label (the team that should handle it) ---
TOPIC_WORDS = {
    "billing": "invoice refund charge payment card price bill subscription receipt charged".split(),
    "shipping": "delivery package courier tracking late address parcel shipped arrive lost".split(),
    "technical": "login password error crash update install screen bug freeze reset".split(),
}
FILLER = "please help my the is not with have need still today again order account app".split()

def make_message(topic, rng):
    """A few topic words, some filler words, and often two words from another topic."""
    words = rng.sample(TOPIC_WORDS[topic], 3) + rng.sample(FILLER, 4)
    if rng.random() < 0.6:                       # real messages are messy
        other = rng.choice([t for t in TOPIC_WORDS if t != topic])
        words += rng.sample(TOPIC_WORDS[other], 2)
    rng.shuffle(words)
    return " ".join(words)

rng = random.Random(29)
labels = [topic for topic in TOPIC_WORDS for _ in range(100)]
messages = [make_message(topic, rng) for topic in labels]
print(f"{len(messages)} messages, for example:")
for i in (0, 100, 200):
    print(f"  [{labels[i]}] {messages[i]}")

# --- Day 5: hold back a test set the model never sees during training ---------
train_text, test_text, y_train, y_test = train_test_split(
    messages, labels, test_size=0.3, random_state=29, stratify=labels
)

# --- Day 10: text -> numbers. TF-IDF gives one column per word ----------------
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(train_text)   # learn the vocabulary on training text only
X_test = vectorizer.transform(test_text)
print(f"\nEach message is now a vector of {X_train.shape[1]} numbers (one per known word).")

# --- Day 3: supervised learning ------------------------------------------------
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)

# --- Day 5: evaluate on the held-out messages ----------------------------------
y_pred = model.predict(X_test)
print(f"\nTest accuracy: {accuracy_score(y_test, y_pred):.2f}")
print(classification_report(y_test, y_pred))

# What did it learn? The words with the largest weights for each team.
vocabulary = np.array(vectorizer.get_feature_names_out())
print("Strongest words per team:")
for team, weights in zip(model.classes_, model.coef_):
    print(f"  {team:<10} {', '.join(vocabulary[np.argsort(weights)[-4:][::-1]])}")

# --- Day 4: unsupervised learning. Could we find the teams WITHOUT labels? -----
clusters = KMeans(n_clusters=3, n_init=10, random_state=29).fit_predict(X_train)
print("\nK-Means clusters (no labels used) against the true teams:")
y_train_arr = np.array(y_train)
for c in range(3):
    counts = {team: int(((clusters == c) & (y_train_arr == team)).sum()) for team in TOPIC_WORDS}
    print(f"  cluster {c}: {counts}")

# --- Day 28: let the model handle what it is sure of, send the rest to a person -
confidence = model.predict_proba(X_test).max(axis=1)
sure = confidence >= 0.6
print(f"\nConfident on {sure.sum()} of {len(sure)} test messages "
      f"(accuracy there: {accuracy_score(np.array(y_test)[sure], y_pred[sure]):.2f}).")
print(f"The other {(~sure).sum()} would go to a human "
      f"(model accuracy there: {accuracy_score(np.array(y_test)[~sure], y_pred[~sure]):.2f}).")

# New messages the model has never seen
print("\nRouting new messages:")
for text in ["my card was charged twice please refund", "the app shows an error after the update",
             "where is my parcel", "hello there"]:
    probs = model.predict_proba(vectorizer.transform([text]))[0]
    team = model.classes_[probs.argmax()]
    note = "" if probs.max() >= 0.6 else "  <- not sure, ask a human"
    print(f"  '{text}' -> {team} ({probs.max():.2f}){note}")
