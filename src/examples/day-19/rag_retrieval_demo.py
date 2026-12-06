"""
Day 19 Example: A tiny retrieval-augmented generation (RAG) pipeline

RAG has three steps:
  1. RETRIEVE the documents most relevant to the question,
  2. AUGMENT the prompt by pasting those documents into it,
  3. GENERATE an answer with an LLM that reads the augmented prompt.

This script does steps 1 and 2 for real, using only scikit-learn.
Step 3 needs a real LLM, which cannot run in the browser, so we stop at
printing the exact prompt that WOULD be sent to the model.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Our "knowledge base": facts the model was never trained on -------------
documents = [
    "Riverside Library is open from 9am to 6pm on weekdays.",
    "On Saturdays Riverside Library is open from 10am to 2pm. It is closed on Sundays.",
    "A library card is free for residents. Bring a photo ID to the front desk.",
    "You can borrow up to 8 books at a time for 3 weeks.",
    "Late books cost 20 cents per day, up to a maximum of 5 dollars per book.",
    "The library cafe sells coffee, tea and sandwiches until 4pm.",
]

# --- Step 1: retrieve -------------------------------------------------------
# TF-IDF turns each text into a vector of word weights. A word gets a high
# weight when it is frequent in this document but rare in the others, so
# "late" or "card" count for much more than "the" or "is".
vectorizer = TfidfVectorizer(stop_words="english")
doc_vectors = vectorizer.fit_transform(documents)


def retrieve(question, top_k=2):
    """Return the top_k (score, document) pairs most similar to the question."""
    question_vector = vectorizer.transform([question])
    # Cosine similarity: 1.0 = same direction (same words), 0.0 = no shared words.
    scores = cosine_similarity(question_vector, doc_vectors)[0]
    ranked = sorted(zip(scores, documents), reverse=True)
    return ranked[:top_k]


# --- Step 2: augment --------------------------------------------------------
def build_prompt(question, retrieved):
    """Paste the retrieved documents into the prompt, above the question."""
    context = "\n".join(f"[{i + 1}] {doc}" for i, (_, doc) in enumerate(retrieved))
    return (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say \"I don't know\".\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


# --- Run the pipeline on two questions --------------------------------------
questions = [
    "How much do I pay if my books are late?",
    "Is the library open on Saturdays?",
]

for question in questions:
    print("=" * 70)
    print("Question:", question)

    retrieved = retrieve(question, top_k=2)
    print("\nStep 1 - retrieved documents (similarity score, text):")
    for score, doc in retrieved:
        print(f"  {score:.2f}  {doc}")

    prompt = build_prompt(question, retrieved)
    print("\nStep 2 - the augmented prompt:")
    print("-" * 70)
    print(prompt)
    print("-" * 70)

    # Step 3 - generate. A REAL LLM WOULD BE CALLED HERE, for example:
    #     answer = llm(prompt)
    # No model runs in this demo. The point is that the model would now be
    # reading the library's own facts instead of guessing from memory.
    print("Step 3 - (not run) this prompt would now be sent to an LLM.\n")

print("Notice: retrieval matched on shared words only. A question that uses")
print("different words (\"fine\" instead of \"late\") could miss the right document.")
print("Real systems use embeddings (Day 11) to match on meaning instead.")
