"""
Day 19, Exercise 3: Retrieve the best document by word overlap

The "retrieve" step of RAG finds the document most relevant to a question.
The simplest way to score relevance is to count the words that the question
and the document have in common.

Your job: finish `overlap_score` and `retrieve_best`.
Right now `retrieve_best` always returns the first document, which is wrong.
"""

documents = [
    "The museum is open from 10am to 5pm every day except Monday.",
    "Tickets cost 12 dollars for adults and 6 dollars for children.",
    "Guided tours start at 11am and 2pm and last one hour.",
    "The museum cafe is on the ground floor next to the gift shop.",
]


def words(text):
    """Lower-case the text, drop punctuation, and return its SET of words."""
    cleaned = "".join(ch if ch.isalnum() else " " for ch in text.lower())
    return set(cleaned.split())


def overlap_score(question, document):
    """Return how many different words the question and document share."""
    # TODO: use words() on both texts and count the words they have in common.
    # Hint: for two sets a and b, `a & b` is the set of items in both.
    return 0


def retrieve_best(question):
    """Return the document with the highest overlap score."""
    # TODO: compute overlap_score for every document and return the best one.
    return documents[0]


for question in ["How much do tickets cost for children?",
                 "When do the guided tours start?",
                 "Where is the cafe?"]:
    print("Q:", question)
    print("   ->", retrieve_best(question))
