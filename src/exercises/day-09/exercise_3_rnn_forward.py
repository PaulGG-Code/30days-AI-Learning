"""
Day 9, Exercise 3: Write the RNN step yourself

The update rule of a basic RNN is
    h_t = tanh(W_x @ x_t + W_h @ h_prev + b)
Your job: implement rnn_step, then use it to read two sentences that contain
the same words in a different order.
"""
import numpy as np

np.set_printoptions(precision=3, suppress=True)

vocab = ["dog", "bites", "man"]

# Fixed weights so that everyone gets the same numbers
W_x = np.array([[0.5, -0.3, 0.8],
                [-0.6, 0.9, 0.1]])     # input -> hidden (2 hidden units, 3 words)
W_h = np.array([[0.4, -0.7],
                [0.6, 0.2]])           # hidden -> hidden
b = np.array([0.0, 0.1])


def one_hot(word):
    vector = np.zeros(len(vocab))
    vector[vocab.index(word)] = 1.0
    return vector


def rnn_step(x_t, h_prev):
    """Return the new hidden state."""
    # TODO: replace the next line with the RNN update rule from the docstring above
    return np.zeros(2)


def read_sentence(sentence):
    """Feed the sentence to the RNN word by word; return the final hidden state."""
    h = np.zeros(2)
    # TODO: loop over sentence.split(), and for each word update h with rnn_step
    return h


print("dog bites man ->", read_sentence("dog bites man"))
print("man bites dog ->", read_sentence("man bites dog"))
