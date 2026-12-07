
# Lesson 39: A language model from scratch: from counting to learning

## One question, asked again and again

On Day 15 our explorer met the giants of language and learned their secret: a large language model is trained to do one thing, predict the next token. On Day 26 the explorer watched the forge from a distance. In this stage of the expedition we stop watching and build one, small enough to hold in the hand.

A **language model** is a function that takes the text so far and returns a probability for every possible next token. That is the whole game. Writing an essay, answering a question, completing code: each is that one function called in a loop, with one token picked each time and added to the text.

This lesson builds three language models on the same small text, each a little smarter than the one before:

1. a model that **counts** which character follows which,
2. the same model, but **learned** by gradient descent instead of counted,
3. a small neural network that looks at the previous three characters.

The first two give the same answer, and seeing why is the point of the lesson: once a model is something you train rather than something you count, you can make it bigger. Everything in the next three lessons, up to a small GPT, is this lesson's third model with a better middle.

The example file is `char_language_models.py`. It uses only numpy and runs in about a second.

## Tokens, vocabulary and context length

Our text is about 2,900 characters of plain prose about an explorer and an apprentice, written with a small set of words so that there is something to learn.

A **token** is the unit the model reads and predicts. Day 10 showed that real models use subword pieces. Here we take the simplest possible choice: one token is one character. The **vocabulary** is the list of all distinct tokens. Each token gets a number, its id, because models work on numbers.

```python
chars = sorted(set(text))
vocab_size = len(chars)
char_to_id = {c: i for i, c in enumerate(chars)}
```

```text
Text: 2934 characters, vocabulary of 26: ' .abcdefghiklmnopqrstuvwxy'
Training tokens: 2493   Validation tokens: 441
'the map' -> [20, 9, 6, 0, 13, 2, 16] -> 'the map'
```

The vocabulary has 26 tokens: the space, the full stop and the 24 letters that happen to occur. Turning text into ids is called **encoding**, and turning ids back into text is **decoding**.

The **context length** is how many previous tokens the model is allowed to look at when it predicts the next one. Models 1 and 2 have a context length of 1. Model 3 has a context length of 3. The models you chat with have context lengths in the thousands or more, but it is the same idea.

Before any modelling, the text is split: the first 85% is the **training** text and the last 15% is held out as **validation** text. Day 5 explained why: a score on text the model has already seen says nothing about how it handles new text.

## Model 1: count what follows what

A **bigram** model predicts the next character from the current one alone. To build it, walk through the training text and count every pair of neighbours in a 26 by 26 table: row = current character, column = next character.

```python
counts = np.zeros((vocab_size, vocab_size))
np.add.at(counts, (train[:-1], train[1:]), 1)
# Add a tiny pseudo-count so no pair has probability exactly 0 (log(0) is infinite),
# then divide each row by its total so the row becomes a probability distribution.
bigram_probs = (counts + 0.01) / (counts + 0.01).sum(axis=1, keepdims=True)
```

Each row of `bigram_probs` now sums to 1. The row for `t` says: after a `t`, the next character is `h` with this probability, a space with that probability, and so on. That table is the whole model.

To write text with it, use the loop from Day 15: get the probabilities for the next token, **sample** one (pick at random, in proportion to the probabilities), append it, repeat.

```python
def generate(next_token_probs, n_chars=90, seed=3):
    """The generation loop: get probabilities, sample one token, append, repeat."""
    rng = np.random.default_rng(seed)
    ids = encode("the").tolist()
    for _ in range(n_chars):
        ids.append(int(rng.choice(vocab_size, p=next_token_probs(ids))))
    return decode(ids)
```

The same function is used for all three models. Only the argument changes: a small function that maps the ids so far to 26 probabilities.

## Measuring a language model: surprise

Reading samples is not a measurement. We need a number.

Give the model a piece of text and, at every position, ask what probability it gave to the character that actually came next. If it gave the true character a probability of 0.9, it was barely surprised. If it gave 0.01, it was very surprised. The standard way to turn a probability into a surprise is `-log(probability)`: it is 0 when the probability is 1, and it grows without limit as the probability approaches 0.

The average surprise over a text is the **cross-entropy loss** (often called the negative log-likelihood). It is the same loss as the one used for classification on Day 6, because next-token prediction is classification with `vocab_size` classes.

```python
def surprise(probs, targets):
    """Cross-entropy: the average of -log(probability given to the true next token)."""
    return -np.log(probs[np.arange(len(targets)), targets]).mean()
```

**Perplexity**, which Day 26 introduced, is `exp(loss)`. It reads as "the model is as unsure as if it were choosing between this many equally likely tokens". A model that knows nothing and spreads its bets evenly over 26 characters has a loss of `log(26) = 3.258` and a perplexity of exactly 26. That is the number to beat.

```text
Baseline: guessing uniformly among all characters
  uniform guess          train loss 3.258   val loss 3.258   val perplexity 26.00

Model 1: bigram by counting (context length 1)
  bigram, counted        train loss 1.600   val loss 1.629   val perplexity 5.10
  sample: the ere ne t. red warie wanther thedg thend. thern the the s te thexpr warrke l. cr foung st
```

One character of context takes the model from 26 choices to about 5. The sample shows what that buys: plausible letter pairs, a few short words by luck, and no memory of what word it was in the middle of writing.

The pseudo-count of 0.01 in the code matters. Without it, any pair that never occurred in training has a probability of exactly 0. If that pair then turns up in the validation text, its surprise is infinite, and so is the average. One unseen pair ruins the whole score. Adding a small amount to every cell is called **smoothing**.

## Model 2: the same table, learned

Now build the same model a different way. Instead of counting, start with a table of zeros and let gradient descent fill it in.

The table is called `W` and holds one row of 26 scores for each possible current character. These raw scores are called **logits**. They can be any number, positive or negative. **Softmax** turns a row of logits into probabilities: take `exp` of each one (so all are positive), then divide by their sum (so they add up to 1).

```python
for step in range(300):
    probs = softmax(one_hot @ W)               # forward pass
    loss = surprise(probs, y_ids)
    # Gradient of the loss with respect to the logits: (probabilities - one-hot target)
    dlogits = probs.copy()
    dlogits[np.arange(len(y_ids)), y_ids] -= 1
    dlogits /= len(y_ids)
    W -= 40.0 * (one_hot.T @ dlogits)          # w = w - learning_rate * gradient
```

Two lines deserve a comment.

`one_hot @ W`: each input character is written as a row of 26 zeros with a single 1 at its id. Multiplying such a row by `W` picks out one row of `W`. So this "neural network" has one layer, no hidden units, and does nothing but look up a row of a table.

The gradient: for softmax followed by cross-entropy, the gradient of the loss with respect to the logits is `probabilities - one_hot_target`. It is worth remembering, because every model in this stage ends the same way. It says: push the logit of the true next character up by how much probability it was missing, and push every other logit down by how much probability it wrongly received. When the predicted probabilities match how often each character really follows, the pushes cancel out and learning stops.

That last sentence tells us where gradient descent must end up: at the table of observed frequencies, which is what counting gave us directly.

```text
Model 2: bigram learned by gradient descent
  step   0: train loss 3.258
  step  10: train loss 1.880
  step 100: train loss 1.626
  step 299: train loss 1.606
  bigram, learned        train loss 1.606   val loss 1.635   val perplexity 5.13
```

Counting reached a training loss of 1.600 and learning reached 1.606, still creeping down. Notice the loss at step 0: 3.258, exactly `log(26)`. A table of zeros gives every character the same probability, so an untrained model should score the uniform-guess loss. If your first loss is far from `log(vocab_size)`, something is wrong before training has begun.

For a bigram, counting is faster and exact, so why learn? Because counting has nowhere to go.

## Why counting runs out of road

To improve the model, give it more context. With two characters of context the count table needs 26 × 26 rows; with three, 26 × 26 × 26 = 17,576 rows of 26 cells each. Our training text has fewer than 2,500 characters. Most rows would never be visited, and a row that was visited once "knows" one example. The table grows by a factor of 26 for each extra character, and no amount of text keeps up. (Exercise 4 lets you watch this happen.)

Counting has a second weakness: every context is a separate row. What the model learned about `the` teaches it nothing about `she`, although the two behave alike. A learned model can share.

## Model 3: three characters through an embedding table

The third model replaces the table with a small network. The design, a neural language model with a learned vector per token, goes back to a 2003 paper by Yoshua Bengio and colleagues.

First, each character gets a learned vector of 8 numbers, its **embedding**. Day 11 met embeddings for words; these are the same idea for characters, and they are learned as part of the model rather than in a separate step. The embedding table `C` has 26 rows of 8 numbers.

Then the forward pass:

```python
def mlp_forward(X):
    emb = C[X].reshape(len(X), -1)     # look up 3 embeddings, lay them side by side: (batch, 24)
    hidden = np.tanh(emb @ W1 + b1)    # hidden layer: (batch, 64)
    probs = softmax(hidden @ W2 + b2)  # logits -> probabilities: (batch, 26)
    return emb, hidden, probs
```

Look up the three context characters, lay their embeddings side by side (24 numbers), pass them through a hidden layer of 64 units, and produce 26 logits. The model has 3,498 parameters. A count table for the same context would have 456,976 cells.

Training uses **mini-batches**: each step draws 64 random windows from the training text rather than using all of them, which is noisier but much cheaper per step. The backward pass is the chain rule from Day 6 written out by hand, starting from the same `probabilities - one_hot_target`:

```python
    dW2, db2 = hidden.T @ dlogits, dlogits.sum(axis=0)
    dpre = (dlogits @ W2.T) * (1 - hidden ** 2)      # through tanh
    dW1, db1 = emb.T @ dpre, dpre.sum(axis=0)
    demb = (dpre @ W1.T).reshape(len(X), context_length, embed_size)
    dC = np.zeros_like(C)
    np.add.at(dC, X, demb)                           # each embedding row collects its gradients
```

The last line is the interesting one: the gradient flows all the way back into the embedding table, so the vectors for the characters are themselves being learned.

```text
Model 3: MLP with a 3-character context and learned embeddings
  parameters: 3498 (the bigram table has 676)
  step    0: train loss 3.217   val loss 3.217
  step  750: train loss 0.608   val loss 0.727
  step 1500: train loss 0.525   val loss 0.654
  step 2250: train loss 0.454   val loss 0.571
  step 3000: train loss 0.451   val loss 0.586
  MLP, 3 characters      train loss 0.451   val loss 0.586   val perplexity 1.80
  sample: the explorest was was liver oped a small stopped the map and the opened the path in they foun
```

Validation perplexity drops from 5.10 to 1.80: on held-out text the model is now, on average, choosing between fewer than two characters. The sample is made of real words, and the mistakes ("explorest", "liver") are blends of words it has seen. It still has no idea what a sentence is, because it cannot see past three characters.

A caution about these numbers. Our text was written with only about 50 distinct words, so three characters are often enough to identify the word. On ordinary English the gain from one character of context to three would be real but far smaller.

## Reading the two losses

The example prints two losses at every checkpoint, and the pair tells you more than either one.

*   **Both falling together:** the model is learning patterns that hold in new text. This is the first 2,000 steps above.
*   **Training loss falling, validation loss flat or rising:** the model has started memorising the training text. Between steps 2,250 and 3,000 the training loss went from 0.454 to 0.451 while the validation loss went from 0.571 to 0.586. On a text this small, that is where to stop.
*   **A gap between them:** some gap is normal (0.451 against 0.586 here). A large gap means the model is too big for the data, or the data too small for the model.

Report the validation loss. The training loss only shows that the optimiser works.

## Common mistakes

1.  **Measuring only on the training text.** A big enough model can drive the training loss toward zero by memorising. It tells you nothing.
2.  **Allowing a probability of zero.** One impossible-according-to-the-model token in the evaluation text makes the loss infinite. Counted models need smoothing. A softmax gives every token a probability above zero, which is one quiet advantage of the learned models.
3.  **Comparing perplexities across different tokens.** A perplexity of 1.8 per character and a perplexity of 20 per word are not on the same scale, and neither are two models with different vocabularies. Compare only like with like, on the same held-out text.
4.  **Skipping the sanity check.** Before training, the loss should be close to `log(vocab_size)`. After training, it should be below the bigram's. Both checks cost one line.

## When not to build it this way

The fixed-window network is a teaching model, and it has a hard limit. Making the window wider makes the first layer wider, and each position in the window gets its own separate weights: what the model learns about a word in positions 1 to 3 does not transfer to the same word in positions 4 to 6. And however wide the window, anything outside it does not exist.

A counted model is still worth having. It takes one line to build, and it is the baseline every later model must beat. If a neural model cannot beat the bigram on held-out text, the bug is in the neural model.

## Where this leads

Our explorer now holds a working language model: tokens in, logits out, softmax, cross-entropy, a training loop, a sampling loop. None of those parts will change again. What changes is the middle: the part that turns the context into something the last layer can predict from.

The next lesson replaces the fixed window with **attention**, which lets every position look back at all earlier positions and decide for itself which ones matter. After that we assemble the full recipe and train a small GPT.

---

*"Before the giant could speak, someone had to count which letter follows which."*

**End of Lesson 39**

---
