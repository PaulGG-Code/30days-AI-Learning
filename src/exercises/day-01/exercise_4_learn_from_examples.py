"""
Day 1, Exercise 4: Let the program learn its own rules

Instead of writing rules by hand, we give the program labelled examples
and let it count which words go with which answer. This is a tiny taste
of machine learning.

predict() is already written. Your job is to finish train().
"""

# Each example is (sentence, correct answer)
examples = [
    ("it is hot and sunny", "ice cream"),
    ("what a scorching afternoon", "ice cream"),
    ("so warm and sunny today", "ice cream"),
    ("blazing hot outside", "ice cream"),
    ("cold and rainy morning", "tea"),
    ("it is freezing today", "tea"),
    ("a chilly rainy evening", "tea"),
    ("so cold outside", "tea"),
]


def train(examples):
    """Count how often each word appears with each answer.

    Should return a dictionary like:
        {"hot": {"ice cream": 2, "tea": 0}, "cold": {"ice cream": 0, "tea": 2}, ...}
    """
    counts = {}
    # TODO: loop over the examples. For every word in the sentence
    #       (use sentence.split()), make sure counts[word] exists as
    #       {"ice cream": 0, "tea": 0}, then add 1 to counts[word][answer].
    return counts


def predict(counts, sentence):
    """Add up the counts of every known word and pick the answer with the higher total."""
    scores = {"ice cream": 0, "tea": 0}
    for word in sentence.lower().split():
        if word in counts:
            scores["ice cream"] += counts[word]["ice cream"]
            scores["tea"] += counts[word]["tea"]
    if scores["ice cream"] > scores["tea"]:
        return "ice cream"
    if scores["tea"] > scores["ice cream"]:
        return "tea"
    return "not sure"


counts = train(examples)
print(f"Words learned: {len(counts)}")

for sentence in ["a scorching day", "freezing and chilly", "warm afternoon", "it is windy"]:
    print(f"{sentence:20} -> {predict(counts, sentence)}")
