"""
Day 1, Exercise 3: Add rules to a rule-based program

The function below is the weather adviser from today's example.
Your job is to add two new rules. Run the file first to see what it
prints, then make the changes described in the TODO comments.
"""


def recommend(sentence):
    text = sentence.lower()

    # TODO 1: if the sentence contains "snow", return "Build a snowman!"
    #         Think about WHERE this rule must go so that
    #         "It's cold and snowing" gives the snowman answer, not the tea answer.

    if "hot" in text or "sunny" in text:
        return "It's a good day for ice cream!"
    elif "cold" in text or "rainy" in text:
        return "Perhaps a hot cup of tea is in order."
    # TODO 2: if the sentence contains "windy", return "Fly a kite!"
    else:
        return "I'm not sure what to recommend. Tell me more!"


test_sentences = [
    "It's hot today",
    "A cold and rainy morning",
    "It's cold and snowing",
    "Very windy out there",
    "It is not cold at all",
]

for sentence in test_sentences:
    print(f"{sentence:26} -> {recommend(sentence)}")
