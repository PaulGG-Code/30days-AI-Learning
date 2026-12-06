"""
Day 12, Exercise 3: One step of attention

Your job: implement softmax and one attention step, then check which input
word the decoder focuses on.
"""
import numpy as np

np.set_printoptions(precision=2, suppress=True)

source_words = ["I", "love", "green", "tea"]
# One encoder hidden state per input word (hand-made, 3 numbers each)
encoder_states = np.array([
    [1.0, 0.0, 0.0],   # I
    [0.0, 1.0, 0.0],   # love
    [0.0, 0.0, 1.0],   # green
    [0.0, 0.5, 0.5],   # tea
])


def softmax(scores):
    """Turn scores into positive weights that sum to 1."""
    # TODO: apply np.exp to the scores, then divide by the sum of the results
    return np.zeros(len(scores))


def attend(query, states):
    """Return (attention weights, context vector) for one decoder step."""
    # TODO 1: scores = dot product of every encoder state with the query
    #         (states @ query does this for all rows at once)
    # TODO 2: weights = softmax of the scores
    # TODO 3: context = weighted sum of the encoder states (weights @ states)
    weights = np.zeros(len(states))
    context = np.zeros(states.shape[1])
    return weights, context


# The decoder is about to write the word for "green"
query = np.array([0.0, 0.0, 3.0])
weights, context = attend(query, encoder_states)

for word, weight in zip(source_words, weights):
    print(f"{word:<6}{weight:.2f}")
print("Sum of weights:", round(float(weights.sum()), 2))
print("Context vector:", context)
