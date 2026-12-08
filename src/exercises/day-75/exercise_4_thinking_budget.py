"""
Lesson 75, Exercise 4: A budget for thinking

The lesson's step network read ONE new bit per step and wrote one scratchpad
entry per bit: 32 written steps for a 32-bit string. Writing costs time and
tokens. What if the model is only allowed to write every 2nd, 4th, 8th...
bit, and has to digest a whole chunk of bits in a single step?

The script runs as it is, but only for chunk = 1 (the lesson's setting).
Generalise the two functions marked TODO so that the table fills in for
every chunk size.
"""
import numpy as np

HIDDEN, TRAIN_STEPS, LENGTH = 16, 2000, 32


def train_network(X, y, seed=0, batch=64, lr=0.01):
    """The lesson's small network: inputs -> 16 tanh units -> one probability."""
    rng = np.random.default_rng(seed)
    n_in = X.shape[1]
    params = [rng.normal(0, 1 / np.sqrt(n_in), (n_in, HIDDEN)), np.zeros(HIDDEN),
              rng.normal(0, 1 / np.sqrt(HIDDEN), HIDDEN), np.zeros(1)]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, TRAIN_STEPS + 1):
        rows = rng.integers(0, len(X), batch)
        xb, yb = X[rows], y[rows]
        hidden = np.tanh(xb @ params[0] + params[1])
        prob = 1 / (1 + np.exp(-(hidden @ params[2] + params[3])))
        d_out = (prob - yb) / batch
        d_hidden = np.outer(d_out, params[2]) * (1 - hidden ** 2)
        grads = [xb.T @ d_hidden, d_hidden.sum(axis=0), hidden.T @ d_out, d_out.sum(keepdims=True)]
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] = params[i] - lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return params


def predict(params, X):
    hidden = np.tanh(X @ params[0] + params[1])
    return (hidden @ params[2] + params[3] > 0).astype(int)


def signed(bits):
    return 2.0 * bits - 1.0


train_bits = np.random.default_rng(32).integers(0, 2, (4000, LENGTH))
test_bits = np.random.default_rng(1032).integers(0, 2, (2000, LENGTH))
test_answer = test_bits.sum(axis=1) % 2


def train_chunk_step(chunk):
    """A step network that reads the last scratchpad entry and the next
    `chunk` bits, and writes the running parity after those bits."""
    running = np.cumsum(train_bits, axis=1) % 2              # the worked solutions
    # TODO 1: this builds the training examples for chunk = 1 only.
    # Generalise it: for start = 0, chunk, 2 * chunk, ... the input is
    #   [running parity before position `start`] + [bits start .. start + chunk - 1]
    # (1 + chunk numbers) and the target is the running parity after the
    # last bit of the chunk. np.column_stack and np.vstack will help.
    before = np.hstack([np.zeros((len(running), 1), dtype=int), running[:, :-1]])
    inputs = np.stack([before.ravel(), train_bits.ravel()], axis=1)
    targets = running.ravel()
    return train_network(signed(inputs), targets)


def solve_in_chunks(step_net, bits, chunk):
    """Apply the step network chunk by chunk; return the final answer."""
    state = np.zeros(len(bits), dtype=int)
    # TODO 2: this loop reads one bit per step. Make it read `chunk` bits per step.
    for position in range(bits.shape[1]):
        state = predict(step_net, signed(np.stack([state, bits[:, position]], axis=1)))
    return state


print(f"Parity of {LENGTH}-bit strings, writing to the scratchpad every `chunk` bits")
print("  chunk   steps written   accuracy")
for chunk in [1]:        # TODO 3: when both functions handle chunks, use [1, 2, 4, 8, 16, 32]
    step_net = train_chunk_step(chunk)
    accuracy = (solve_in_chunks(step_net, test_bits, chunk) == test_answer).mean()
    print(f"  {chunk:5d}   {LENGTH // chunk:13d}   {accuracy:7.1%}")
print("  (other chunk sizes: not implemented yet)")
