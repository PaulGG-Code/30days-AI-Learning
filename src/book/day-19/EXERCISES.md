These exercises practise choosing the right LLM approach for a task and building the retrieve and augment steps of a RAG pipeline yourself.

## Exercise 1: RAG or fine-tuning?

A supermarket chain wants a staff assistant that answers questions about store policies (returns, opening hours, discount rules). The policies are in a 200-page handbook that changes every few weeks. One engineer suggests fine-tuning an LLM on the handbook (Day 18); another suggests RAG. Decide which fits better and give two reasons based on how each approach works.

<details>
<summary>Show answer</summary>

RAG fits better.

1. The handbook changes every few weeks. With RAG you update the documents and the next answer already uses the new text. With fine-tuning the knowledge is baked into the model's weights, so every change means training again.
2. Staff need to trust the answer. A RAG prompt contains the actual handbook passages, so the assistant can quote or point to the section it used and a person can check it. A fine-tuned model answers from memory and can blend or invent policy details with nothing to check against.

Fine-tuning is the better tool when you want to change how a model behaves (its tone, format or skill at a task), not when you want it to know facts that keep changing.

</details>

## Exercise 2: Find the broken step

A library chatbot built with RAG is asked "What is the penalty for returning something after the due date?" and replies "The cafe sells coffee until 4pm, so there is no penalty." The developer prints the prompt that was sent to the model and sees this context:

```
[1] The library cafe sells coffee, tea and sandwiches until 4pm.
[2] A library card is free for residents.
```

The document "Late books cost 20 cents per day" does exist in the collection. Which of the three RAG steps failed, how can you tell, and what is one likely cause?

<details>
<summary>Show answer</summary>

The **retrieve** step failed. You can tell because the right document never reached the prompt: the model was only given passages about the cafe and library cards, so it had nothing correct to work from. The generate step then made things worse by forcing an answer out of irrelevant context instead of saying it did not know, but it could not have answered correctly.

A likely cause is word mismatch. The question says "penalty" and "after the due date" while the document says "cost" and "late": they mean the same thing but share no words, so a retriever that matches on shared words gives the right document a score of zero. Fixes include retrieving by meaning with embeddings (Day 11), retrieving more passages, and instructing the model to say "I don't know" when the context does not contain the answer.

</details>

## Exercise 3: Retrieve the best document by word overlap

Open the "Run it" tab and pick `exercise_3_word_overlap_retrieval.py` from the file list. It holds four short documents about a museum and three questions. As given, `retrieve_best` always returns the first document. Complete `overlap_score` (count the words a question and a document share) and `retrieve_best` (return the document with the highest score). You are done when each of the three questions prints the document that answers it.

<details>
<summary>Show answer</summary>

```python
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
    return len(words(question) & words(document))


def retrieve_best(question):
    """Return the document with the highest overlap score."""
    return max(documents, key=lambda doc: overlap_score(question, doc))


for question in ["How much do tickets cost for children?",
                 "When do the guided tours start?",
                 "Where is the cafe?"]:
    print("Q:", question)
    print("   ->", retrieve_best(question))
```

Expected output:

```
Q: How much do tickets cost for children?
   -> Tickets cost 12 dollars for adults and 6 dollars for children.
Q: When do the guided tours start?
   -> Guided tours start at 11am and 2pm and last one hour.
Q: Where is the cafe?
   -> The museum cafe is on the ground floor next to the gift shop.
```

`words()` turns each text into a set, and `&` keeps the words present in both sets, so the score is the number of shared words. `max(..., key=...)` returns the document with the highest score. This is the "retrieve" step in its simplest form. It works here because each question happens to reuse words from the right document.

</details>

## Exercise 4: Build the prompt, or refuse

Open the "Run it" tab and pick `exercise_4_rag_prompt_with_fallback.py`. Retrieval (now with TF-IDF, as in the day's example) is already written. Complete `build_prompt` so that it returns the fixed reply `NO_CONTEXT_REPLY` when the best similarity score is below `MIN_SCORE`, and otherwise returns a prompt with the two retrieved documents as a numbered context list followed by the question. You are done when the ticket question prints a full prompt and the dog question prints the fixed reply.

<details>
<summary>Show answer</summary>

```python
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
    if retrieved[0][0] < MIN_SCORE:
        return NO_CONTEXT_REPLY
    context = "\n".join(f"[{i + 1}] {doc}" for i, (score, doc) in enumerate(retrieved))
    return ("Answer using only the context below.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer:")


for question in ["How much are tickets for adults?", "Can I bring my dog?"]:
    print(build_prompt(question))
    print("-" * 60)
```

Expected output:

```
Answer using only the context below.

Context:
[1] Tickets cost 12 dollars for adults and 6 dollars for children.
[2] The museum is open from 10am to 5pm every day except Monday.

Question: How much are tickets for adults?
Answer:
------------------------------------------------------------
Sorry, I could not find anything about that in the museum's documents.
------------------------------------------------------------
```

The first question shares words with the ticket document, so it scores well and gets a prompt. Nothing in the documents mentions dogs, so the best score is 0 and the system refuses without calling a model at all. Checking the retrieval score first is a cheap guard against the failure in Exercise 2, where a model was handed irrelevant context and answered anyway. Note that the second retrieved document (opening hours) is not relevant to tickets: `top_k=2` always returns two documents, relevant or not.

</details>
