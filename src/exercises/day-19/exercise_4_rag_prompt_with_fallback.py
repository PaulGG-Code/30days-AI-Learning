"""
Day 19, Exercise 4: Build the RAG prompt, and refuse when nothing relevant is found

This extends Exercise 3. Retrieval now uses TF-IDF and cosine similarity
(the same tools as the example rag_retrieval_demo.py), which is already
written for you in `retrieve`.

Your job: finish `build_prompt` so that
  - if the best similarity score is below MIN_SCORE, it returns the fixed
    string NO_CONTEXT_REPLY (we do not even ask the model), and
  - otherwise it returns a prompt containing the retrieved documents as a
    numbered list, followed by the question.

No real LLM is called anywhere in this file. We only build the prompt.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

documents = [
    "The museum is open from 10am to 5pm every day except Monday.",
    "Tickets cost 12 dollars for adults and 6 dollars for children.",
    "Guided tours start at 11am and 2pm and last one hour.",
    "The museum cafe is on the ground floor next to the gift shop.",
]

MIN_SCORE = 0.2
NO_CONTEXT_REPLY = "Sorry, I could not find anything about that in the museum's documents."

vectorizer = TfidfVectorizer(stop_words="english")
doc_vectors = vectorizer.fit_transform(documents)


def retrieve(question, top_k=2):
    """Return the top_k (score, document) pairs, best first."""
    scores = cosine_similarity(vectorizer.transform([question]), doc_vectors)[0]
    return sorted(zip(scores, documents), reverse=True)[:top_k]


def build_prompt(question):
    retrieved = retrieve(question)
    # TODO 1: if the best score (retrieved[0][0]) is below MIN_SCORE,
    #         return NO_CONTEXT_REPLY.
    # TODO 2: otherwise build and return a prompt with this shape:
    #
    #   Answer using only the context below.
    #
    #   Context:
    #   [1] first retrieved document
    #   [2] second retrieved document
    #
    #   Question: the question
    #   Answer:
    return "TODO: build the prompt for: " + question


for question in ["How much are tickets for adults?", "Can I bring my dog?"]:
    print(build_prompt(question))
    print("-" * 60)
