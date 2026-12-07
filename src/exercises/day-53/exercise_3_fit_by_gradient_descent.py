"""
Lesson 53, Exercise 3: Maximum likelihood by gradient descent

The lesson showed that the distribution which makes 200 observed tokens most
probable is their observed frequencies. Here you reach the same answer the
way a language model does: start from logits of zero and follow the gradient
of the cross-entropy loss downhill.

The script runs as it is, but nothing is trained yet.
"""
import numpy as np

rng = np.random.default_rng(0)
tokens = ["the", "a", "map", "river"]
true_probs = np.array([0.5, 0.25, 0.15, 0.10])
data = rng.choice(4, size=200, p=true_probs)      # 200 observed tokens (as indices 0..3)

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def nll(logits, observed):
    """Average negative log-likelihood = cross-entropy loss, in nats."""
    return -np.mean(np.log(softmax(logits)[observed]))

freq = np.bincount(data.astype(int), minlength=4) / len(data)
print(f"observed frequencies: {freq}")
print(f"loss with all logits at zero: {nll(np.zeros(4), data):.4f}   (log(4) = {np.log(4):.4f})")

# TODO 1: write fit(observed, steps, learning_rate=1.0). Start from
#         logits = np.zeros(4). At each step: probs = softmax(logits); the
#         gradient of the average loss with respect to the logits is
#         probs - (frequencies of `observed`), which is Lesson 52's
#         "probs - one_hot" averaged over the data; then
#         logits -= learning_rate * gradient. Return the logits.

# TODO 2: fit the 200 tokens for 500 steps. Print the learned probabilities
#         next to `freq`, and the loss.
#         Done: the probabilities match `freq` to three decimals.

# TODO 3: now a tiny sample in which "river" never appears:
tiny = np.array([0, 0, 1, 0, 2, 0])
#         Fit it for 100, 10,000 and 100,000 steps. Print the probability the
#         model gives to "river" and the loss it would suffer if the next
#         token WERE "river", which is -log(that probability).

# TODO 4: smoothing. Add one imaginary observation of each token to `tiny`
#         (np.concatenate([tiny, np.arange(4)])), fit for 10,000 steps, and
#         print the same two numbers.
print("\nnothing fitted yet (complete the TODOs)")
