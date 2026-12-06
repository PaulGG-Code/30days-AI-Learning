"""
Day 9 Example: A Recurrent Neural Network, One Step at a Time
Part 1 runs the basic RNN update h_t = tanh(W_x x_t + W_h h_{t-1} + b) by hand
and shows that the hidden state remembers word ORDER.
Part 2 measures how quickly the memory of the first word fades: the
vanishing gradient problem from today's lesson.
Runs in the browser: uses only numpy (no TensorFlow needed).
"""
import numpy as np

np.set_printoptions(precision=2, suppress=True)
rng = np.random.default_rng(0)

# A tiny vocabulary. Each word is a one-hot vector (a single 1 among 0s).
vocab = ["dog", "bites", "man"]
word_to_index = {word: i for i, word in enumerate(vocab)}


def one_hot(word):
    vector = np.zeros(len(vocab))
    vector[word_to_index[word]] = 1.0
    return vector


# The RNN's parameters. A trained network would have learned these numbers;
# here they are random, because we only want to watch the mechanics.
hidden_size = 4
W_x = rng.normal(0, 1.0, (hidden_size, len(vocab)))   # input  -> hidden
W_h = rng.normal(0, 0.5, (hidden_size, hidden_size))  # hidden -> hidden (the loop)
b = np.zeros(hidden_size)


def rnn_step(x_t, h_prev):
    """One time step: mix the current input with the memory of the past."""
    return np.tanh(W_x @ x_t + W_h @ h_prev + b)


def run_rnn(sentence, verbose=True):
    h = np.zeros(hidden_size)             # the memory starts empty
    for t, word in enumerate(sentence.split(), start=1):
        h = rnn_step(one_hot(word), h)    # the SAME weights are reused at every step
        if verbose:
            print(f"  step {t}: read {word!r:8} -> hidden state {h}")
    return h


print("Part 1: the hidden state depends on word order")
print("'dog bites man'")
h_a = run_rnn("dog bites man")
print("'man bites dog'")
h_b = run_rnn("man bites dog")

# A model without memory can only add the word vectors up: order is lost.
bag_a = sum(one_hot(w) for w in "dog bites man".split())
bag_b = sum(one_hot(w) for w in "man bites dog".split())
print("\nAdding up the word vectors (no memory):", bag_a, "vs", bag_b, "-> identical")
print("Final RNN hidden states:               ", h_a, "vs", h_b, "-> different")

# ---------------------------------------------------------------
# Part 2: how much does the FIRST word still matter after many steps?
# We nudge the first input slightly and measure how far the final hidden
# state moves. This sensitivity is what backpropagation through time relies
# on: if it is close to zero, the network cannot learn from that early word.
# ---------------------------------------------------------------
def final_state(first_input, n_steps):
    h = rnn_step(first_input, np.zeros(hidden_size))
    fillers = [one_hot("bites"), one_hot("man")]   # the rest of the sequence
    for step in range(n_steps - 1):
        h = rnn_step(fillers[step % 2], h)
    return h


print("\nPart 2: influence of the first word on the final hidden state")
print(f"{'sequence length':<18}{'change in final state'}")
nudge = np.array([0.01, 0.0, 0.0])
for n_steps in [1, 2, 5, 10, 20, 40]:
    base = final_state(one_hot("dog"), n_steps)
    nudged = final_state(one_hot("dog") + nudge, n_steps)
    change = np.linalg.norm(nudged - base)
    print(f"{n_steps:<18}{change:.2e}")

print("\nEvery extra step shrinks the influence a little more, so over a long")
print("sequence it fades towards zero: the first word is effectively forgotten.")
print("This is the vanishing gradient problem, and the reason LSTMs and GRUs")
print("add a gated memory that can carry information across many steps.")
