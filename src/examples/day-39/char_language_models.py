"""
Lesson 39 Example: A language model from scratch, from counting to learning (numpy only)

Three character-level language models on the same small text. Each one answers
the same question: "given the characters so far, how likely is each next character?"

  1. Bigram by counting:  look at 1 previous character, count what follows it.
  2. Bigram as a neural net: the same model, but the table is LEARNED by gradient descent.
  3. A small MLP: looks at 3 previous characters through a learned embedding table.

For each model we print the average "surprise" (cross-entropy loss) on the training
text and on held-out validation text, and a sample of text the model writes.
"""
import numpy as np
import matplotlib.pyplot as plt

text = """
the explorer walked along the river in the morning. the river was wide and the water was cold. the
apprentice carried the map and the lantern. they followed the path into the forest. the forest was
dark and quiet. the explorer stopped near an old stone bridge. the apprentice looked at the map and
found the mountain. the path to the mountain was long and steep. they crossed the bridge and walked
into the forest. in the evening the explorer made a fire near the river. the apprentice opened the
map and looked at the path. the fire was warm and the night was cold. in the morning they walked
along the path to the mountain. the mountain was tall and the wind was cold. the explorer carried
the lantern and the apprentice carried the water. they stopped near a tall stone and looked at the
river. the river was long and the water was dark. the apprentice found an old boat near the bridge.
the boat was small and the wood was old. they crossed the river in the boat. the explorer looked at
the forest and the mountain. the wind was warm and the morning was quiet. they followed the river to
a small stone bridge. the apprentice made a fire and the explorer opened the map. the night was long
and the fire was small. in the morning the explorer found a path near the water. the path was steep
and the stone was cold. they walked along the path and crossed an old bridge. the apprentice stopped
and looked at the mountain. the mountain was near and the path was long. the explorer and the
apprentice walked into the wind. in the evening they found a small boat near the river. the water
was quiet and the night was warm. the explorer carried the map and the apprentice carried the
lantern. they followed the path to the old stone bridge. the forest was quiet and the river was
dark. the apprentice opened the map near the fire. the explorer looked at the path and the mountain.
in the morning they crossed the river and walked to the mountain. the wind was cold and the path was
steep. the apprentice found a tall stone near the water. they stopped and made a fire. the evening
was warm and the forest was dark. the explorer walked along the river and found the boat. the boat
was old and the water was cold. they followed the river into the forest. the night was quiet and the
fire was warm. in the morning the apprentice carried the lantern to the bridge. the bridge was old
and the stone was dark. the explorer opened the map and found a path into the mountain. they walked
along the water and stopped near the boat. the wind was quiet and the evening was long. the
apprentice looked at the fire and the explorer looked at the night. they crossed the forest and
followed the wind to the river. the boat was near and the water was wide. the explorer made a fire
near a tall stone. the morning was cold and the path was dark. the apprentice walked to the river
and found the lantern. they stopped near the old boat and opened the map.
"""
text = " ".join(text.split())  # one long line, single spaces

# --- Tokens and vocabulary -----------------------------------------------------
# Our tokens are single characters. The vocabulary is every distinct character.
chars = sorted(set(text))
vocab_size = len(chars)
char_to_id = {c: i for i, c in enumerate(chars)}


def encode(string):
    return np.array([char_to_id[c] for c in string])


def decode(ids):
    return "".join(chars[i] for i in ids)


data = encode(text)
n_train = int(0.85 * len(data))            # first 85% to learn from,
train, val = data[:n_train], data[n_train:]  # last 15% held out to test on
print(f"Text: {len(text)} characters, vocabulary of {vocab_size}: {''.join(chars)!r}")
print(f"Training tokens: {len(train)}   Validation tokens: {len(val)}")
print(f"'the map' -> {encode('the map').tolist()} -> {decode(encode('the map'))!r}\n")


def softmax(logits):
    """Turn a row of scores (logits) into probabilities that sum to 1."""
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def surprise(probs, targets):
    """Cross-entropy: the average of -log(probability given to the true next token)."""
    return -np.log(probs[np.arange(len(targets)), targets]).mean()


def report(name, train_loss, val_loss):
    print(f"  {name:<22} train loss {train_loss:.3f}   val loss {val_loss:.3f}   "
          f"val perplexity {np.exp(val_loss):.2f}")


def generate(next_token_probs, n_chars=90, seed=3):
    """The generation loop: get probabilities, sample one token, append, repeat."""
    rng = np.random.default_rng(seed)
    ids = encode("the").tolist()
    for _ in range(n_chars):
        ids.append(int(rng.choice(vocab_size, p=next_token_probs(ids))))
    return decode(ids)


print("Baseline: guessing uniformly among all characters")
report("uniform guess", np.log(vocab_size), np.log(vocab_size))

# --- Model 1: bigram by counting -------------------------------------------------
# counts[a, b] = how many times character b came right after character a.
counts = np.zeros((vocab_size, vocab_size))
np.add.at(counts, (train[:-1], train[1:]), 1)
# Add a tiny pseudo-count so no pair has probability exactly 0 (log(0) is infinite),
# then divide each row by its total so the row becomes a probability distribution.
bigram_probs = (counts + 0.01) / (counts + 0.01).sum(axis=1, keepdims=True)


def bigram_loss(ids):
    return surprise(bigram_probs[ids[:-1]], ids[1:])


print("\nModel 1: bigram by counting (context length 1)")
report("bigram, counted", bigram_loss(train), bigram_loss(val))
print("  sample:", generate(lambda ids: bigram_probs[ids[-1]]))

# --- Model 2: the same bigram as a one-layer neural net ---------------------------
# Input: the previous character as a one-hot row. One weight matrix W turns it into
# 26 logits. Multiplying a one-hot row by W just picks out one row of W, so W is a
# table of logits with exactly the same shape as the count table.
x_ids, y_ids = train[:-1], train[1:]
one_hot = np.eye(vocab_size)[x_ids]            # shape (examples, vocab_size)
W = np.zeros((vocab_size, vocab_size))         # start knowing nothing

print("\nModel 2: bigram learned by gradient descent")
for step in range(300):
    probs = softmax(one_hot @ W)               # forward pass
    loss = surprise(probs, y_ids)
    # Gradient of the loss with respect to the logits: (probabilities - one-hot target)
    dlogits = probs.copy()
    dlogits[np.arange(len(y_ids)), y_ids] -= 1
    dlogits /= len(y_ids)
    W -= 40.0 * (one_hot.T @ dlogits)          # w = w - learning_rate * gradient
    if step in (0, 10, 100, 299):
        print(f"  step {step:>3}: train loss {loss:.3f}")
learned_probs = softmax(W)                     # row a = P(next char | previous char a)
report("bigram, learned", surprise(learned_probs[train[:-1]], train[1:]),
       surprise(learned_probs[val[:-1]], val[1:]))
print("  Gradient descent arrived at (almost) the table that counting gave us directly.")

# --- Model 3: an MLP that sees 3 characters through embeddings --------------------
context_length, embed_size, hidden_size = 3, 8, 64


def make_windows(ids):
    """Every run of 3 characters (input) with the character that follows (target)."""
    X = np.stack([ids[i:len(ids) - context_length + i] for i in range(context_length)], axis=1)
    return X, ids[context_length:]


X_train, Y_train = make_windows(train)
X_val, Y_val = make_windows(val)

rng = np.random.default_rng(0)
C = rng.normal(0, 0.3, (vocab_size, embed_size))            # embedding table: one row per character
W1 = rng.normal(0, 0.2, (context_length * embed_size, hidden_size))
W2 = rng.normal(0, 0.01, (hidden_size, vocab_size))
b1, b2 = np.zeros(hidden_size), np.zeros(vocab_size)


def mlp_forward(X):
    emb = C[X].reshape(len(X), -1)     # look up 3 embeddings, lay them side by side: (batch, 24)
    hidden = np.tanh(emb @ W1 + b1)    # hidden layer: (batch, 64)
    probs = softmax(hidden @ W2 + b2)  # logits -> probabilities: (batch, 26)
    return emb, hidden, probs


def mlp_loss(X, Y):
    return surprise(mlp_forward(X)[2], Y)


print("\nModel 3: MLP with a 3-character context and learned embeddings")
n_params = C.size + W1.size + b1.size + W2.size + b2.size
print(f"  parameters: {n_params} (the bigram table has {W.size})")
history = []
for step in range(3001):
    batch = rng.integers(0, len(X_train), 64)       # a random mini-batch of 64 windows
    X, Y = X_train[batch], Y_train[batch]
    emb, hidden, probs = mlp_forward(X)

    # Backward pass: the chain rule, one layer at a time, from the loss back to the embeddings.
    dlogits = probs
    dlogits[np.arange(len(Y)), Y] -= 1
    dlogits /= len(Y)
    dW2, db2 = hidden.T @ dlogits, dlogits.sum(axis=0)
    dpre = (dlogits @ W2.T) * (1 - hidden ** 2)      # through tanh
    dW1, db1 = emb.T @ dpre, dpre.sum(axis=0)
    demb = (dpre @ W1.T).reshape(len(X), context_length, embed_size)
    dC = np.zeros_like(C)
    np.add.at(dC, X, demb)                           # each embedding row collects its gradients

    learning_rate = 0.5 if step < 2000 else 0.15     # smaller steps near the end
    for param, grad in ((C, dC), (W1, dW1), (b1, db1), (W2, dW2), (b2, db2)):
        param -= learning_rate * grad

    if step % 250 == 0:
        history.append((step, mlp_loss(X_train, Y_train), mlp_loss(X_val, Y_val)))
        if step % 750 == 0:
            print(f"  step {step:>4}: train loss {history[-1][1]:.3f}   val loss {history[-1][2]:.3f}")

report("MLP, 3 characters", mlp_loss(X_train, Y_train), mlp_loss(X_val, Y_val))
print("  sample:", generate(lambda ids: mlp_forward(np.array([ids[-context_length:]]))[2][0]))

print("\nOne character of context gives letter soup; three characters give real words.")

# --- Figure: training and validation loss of the MLP ------------------------------
steps, train_curve, val_curve = zip(*history)
plt.figure(figsize=(7, 4))
plt.plot(steps, train_curve, label="MLP, training loss")
plt.plot(steps, val_curve, label="MLP, validation loss")
plt.axhline(bigram_loss(val), color="gray", linestyle="--", label="bigram, validation loss")
plt.axhline(np.log(vocab_size), color="gray", linestyle=":", label="uniform guess")
plt.xlabel("training step")
plt.ylabel("average surprise (cross-entropy)")
plt.title("Three characters of context beat one")
plt.legend()
plt.tight_layout()
plt.show()
