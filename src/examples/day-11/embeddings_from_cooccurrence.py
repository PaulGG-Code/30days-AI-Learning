"""
Day 11 Example: Word Embeddings from Scratch
Builds word vectors from a tiny corpus using nothing but counting:
1. count which words appear near each other (a co-occurrence matrix),
2. re-weight the counts and compress them into short dense vectors with SVD,
3. compare words with cosine similarity.
This is the "count-based" route to embeddings (the idea behind GloVe).
Runs in the browser: uses only numpy and matplotlib (no gensim needed).
"""
import numpy as np
import matplotlib.pyplot as plt

corpus = [
    "the king rules the kingdom",
    "the queen rules the kingdom",
    "the king wears a crown",
    "the queen wears a crown",
    "the king sits on the throne",
    "the queen sits on the throne",
    "the king leads the army",
    "the queen wears a gown",
    "the cat chases the mouse",
    "the dog chases the cat",
    "the cat drinks milk",
    "the dog drinks water",
    "the dog eats food",
    "the cat eats food",
    "the dog barks at the cat",
    "i eat an apple for lunch",
    "i eat an orange for lunch",
    "the apple is a sweet fruit",
    "the orange is a sweet fruit",
    "i peel the orange",
    "the apple is red",
]
sentences = [sentence.split() for sentence in corpus]
vocab = sorted({word for sentence in sentences for word in sentence})
index = {word: i for i, word in enumerate(vocab)}
print(f"Corpus: {len(corpus)} sentences, vocabulary of {len(vocab)} words")

# Step 1: co-occurrence counts. For every word, count the words that appear
# within 2 positions to its left or right.
window = 2
counts = np.zeros((len(vocab), len(vocab)))
for sentence in sentences:
    for i, word in enumerate(sentence):
        for j in range(max(0, i - window), min(len(sentence), i + window + 1)):
            if i != j:
                counts[index[word], index[sentence[j]]] += 1

print("\nWords seen near 'king': ",
      {vocab[j]: int(c) for j, c in enumerate(counts[index["king"]]) if c > 0})
print("Words seen near 'queen':",
      {vocab[j]: int(c) for j, c in enumerate(counts[index["queen"]]) if c > 0})

# Step 2: re-weight, then compress.
# Raw counts are dominated by "the", which sits next to everything. PPMI
# (positive pointwise mutual information) asks a fairer question: do these two
# words appear together MORE often than their overall frequencies predict?
total = counts.sum()
word_prob = counts.sum(axis=1) / total
expected = np.outer(word_prob, word_prob) * total      # counts we'd see by chance
ppmi = np.zeros_like(counts)
seen = counts > 0
ppmi[seen] = np.maximum(np.log(counts[seen] / expected[seen]), 0)

# SVD keeps only the strongest directions of the table.
dim = 8
U, S, _ = np.linalg.svd(ppmi)
embeddings = U[:, :dim] * S[:dim]         # each row is now an 8-number word vector
print(f"\nEach word went from {len(vocab)} counts to a dense vector of {dim} numbers.")
print("king  =", np.round(embeddings[index["king"]], 2))
print("queen =", np.round(embeddings[index["queen"]], 2))


# Step 3: compare words by the angle between their vectors.
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def similarity(word_a, word_b):
    return cosine_similarity(embeddings[index[word_a]], embeddings[index[word_b]])


print("\nCosine similarity (1 = same direction, 0 = unrelated):")
for a, b in [("king", "queen"), ("cat", "dog"), ("apple", "orange"),
             ("king", "apple"), ("cat", "crown"), ("dog", "orange")]:
    print(f"  {a:>6} vs {b:<7} {similarity(a, b):5.2f}")

print("\nNearest neighbours:")
for word in ["queen", "dog", "apple", "throne"]:
    others = [w for w in vocab if w != word]
    best = sorted(others, key=lambda w: similarity(word, w), reverse=True)[:3]
    print(f"  {word:>6}: {', '.join(best)}")

print("\nNobody told the program that kings and queens are alike. It follows")
print("from the distributional hypothesis: they keep the same company.")

# Plot the first two dimensions for a few content words
shown = ["king", "queen", "crown", "throne", "cat", "dog", "mouse",
         "apple", "orange", "fruit"]
plt.figure(figsize=(7, 5))
for word in shown:
    x, y = embeddings[index[word], 0], embeddings[index[word], 1]
    plt.scatter(x, y, color="tab:blue")
    plt.annotate(word, (x, y), xytext=(5, 5), textcoords="offset points")
plt.title("Toy word embeddings (first two dimensions)")
plt.xlabel("dimension 1")
plt.ylabel("dimension 2")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
