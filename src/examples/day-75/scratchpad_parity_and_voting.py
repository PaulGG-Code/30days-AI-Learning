"""
Lesson 75: Thinking before answering, at toy scale

The task: is the number of 1s in a string of bits odd (answer 1) or even
(answer 0)? This is called the PARITY of the string.

  Part 1  A small network answers in ONE step: bits in, answer out.
          It copes with short strings and fails on long ones.
  Part 2  The same kind of network learns ONE SMALL STEP instead:
          (running parity so far, next bit) -> new running parity.
          Applied bit by bit, writing each result on a scratchpad that the
          next step reads, it is right at every length.
  Part 3  Real models slip now and then. We make each written step wrong
          2% of the time and watch long chains of steps go wrong.
  Part 4  Self-consistency: run several chains, take the majority answer.

Only numpy. Everything is generated in this file.
"""
import numpy as np

HIDDEN = 16          # both networks get the same 16 hidden units
TRAIN_STEPS = 2000   # and the same number of training updates


# --- One small network: inputs -> 16 tanh units -> one probability -------------------
def train_network(X, y, seed=0, batch=64, lr=0.01):
    """Train with Adam (lesson 36) on log loss. Returns the four weight arrays."""
    rng = np.random.default_rng(seed)
    n_in = X.shape[1]
    W1, b1 = rng.normal(0, 1 / np.sqrt(n_in), (n_in, HIDDEN)), np.zeros(HIDDEN)
    W2, b2 = rng.normal(0, 1 / np.sqrt(HIDDEN), HIDDEN), np.zeros(1)
    theta = np.concatenate([W1.ravel(), b1, W2, b2])     # all weights in one long vector
    cut = np.cumsum([W1.size, HIDDEN, HIDDEN])
    m, v = np.zeros_like(theta), np.zeros_like(theta)

    def unpack(theta):
        return [theta[:cut[0]].reshape(n_in, HIDDEN), theta[cut[0]:cut[1]], theta[cut[1]:cut[2]], theta[cut[2]:]]

    for t in range(1, TRAIN_STEPS + 1):
        W1, b1, W2, b2 = unpack(theta)
        rows = rng.integers(0, len(X), batch)
        xb, yb = X[rows], y[rows]
        hidden = np.tanh(xb @ W1 + b1)
        prob = 1 / (1 + np.exp(-(hidden @ W2 + b2)))
        d_out = (prob - yb) / batch                       # gradient of log loss
        d_hidden = np.outer(d_out, W2) * (1 - hidden ** 2)
        grad = np.concatenate([(xb.T @ d_hidden).ravel(), d_hidden.sum(axis=0), hidden.T @ d_out, [d_out.sum()]])
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad * grad
        theta = theta - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return unpack(theta)


def predict(params, X):
    """The network's answer, 0 or 1, for each row of X."""
    hidden = np.tanh(X @ params[0] + params[1])
    return (hidden @ params[2] + params[3] > 0).astype(int)


def signed(bits):
    """Feed bits to the network as -1 / +1 instead of 0 / 1."""
    return 2.0 * bits - 1.0


def make_strings(n, length, seed):
    bits = np.random.default_rng(seed).integers(0, 2, (n, length))
    return bits, bits.sum(axis=1) % 2


# --- Part 1: answer in one step -------------------------------------------------------
print("PART 1. One step: the whole string in, the answer out")
print("  (4000 training strings and 2000 fresh test strings per length)")
LENGTHS = [2, 4, 8, 12, 16, 32]
for length in LENGTHS:
    train_bits, train_answer = make_strings(4000, length, seed=length)
    test_bits, test_answer = make_strings(2000, length, seed=1000 + length)
    one_shot = train_network(signed(train_bits), train_answer)
    accuracy = (predict(one_shot, signed(test_bits)) == test_answer).mean()
    print(f"  length {length:2d}: accuracy {accuracy:6.1%}")
print("  Guessing scores 50%.")

# --- Part 2: learn one small step, then apply it again and again ----------------------
# Training data: worked solutions. Each string gives one example per bit:
# (running parity before this bit, this bit) -> running parity after it.
train_bits, _ = make_strings(4000, 32, seed=32)
running = np.cumsum(train_bits, axis=1) % 2                  # the worked solution
before = np.hstack([np.zeros((len(running), 1), dtype=int), running[:, :-1]])
step_inputs = np.stack([before.ravel(), train_bits.ravel()], axis=1)
step_net = train_network(signed(step_inputs), running.ravel())


def solve_step_by_step(bits, slip=0.0, rng=None):
    """Read one bit at a time. The scratchpad holds every intermediate result;
    each step reads the last entry and the next bit, and writes a new entry."""
    scratchpad = np.zeros((bits.shape[0], bits.shape[1] + 1), dtype=int)
    for position in range(bits.shape[1]):
        step_input = np.stack([scratchpad[:, position], bits[:, position]], axis=1)
        written = predict(step_net, signed(step_input))
        if slip > 0:                                         # an occasional wrong step
            written = np.where(rng.random(len(written)) < slip, 1 - written, written)
        scratchpad[:, position + 1] = written
    return scratchpad[:, 1:]                                 # the last column is the answer


print("\nPART 2. The same kind of network, one small step at a time")
cases = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
print("  The step it learned (running parity, next bit -> new running parity):")
print("   ", ",  ".join(f"({a},{b})->{out}" for (a, b), out in zip(cases, predict(step_net, signed(cases)))))
example = np.array([[1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0]])
print("  One string worked through:")
print("    bits        ", " ".join(map(str, example[0])))
print("    scratchpad  ", " ".join(map(str, solve_step_by_step(example)[0])))
print(f"    answer: {solve_step_by_step(example)[0, -1]}  (the string has {example.sum()} ones)")
for length in LENGTHS + [64, 256]:
    test_bits, test_answer = make_strings(1000, length, seed=1000 + length)
    accuracy = (solve_step_by_step(test_bits)[:, -1] == test_answer).mean()
    print(f"  length {length:3d}: accuracy {accuracy:6.1%}   steps written: {length}")

# --- Part 3: every step can slip -------------------------------------------------------
SLIP = 0.02
print(f"\nPART 3. Each written step is wrong {SLIP:.0%} of the time")
rng = np.random.default_rng(7)
for length in [4, 8, 16, 32, 64, 128]:
    test_bits, test_answer = make_strings(3000, length, seed=2000 + length)
    pad = solve_step_by_step(test_bits, slip=SLIP, rng=rng)
    truth = np.cumsum(test_bits, axis=1) % 2
    clean = (pad == truth).all(axis=1).mean()                # not one wrong entry
    right = (pad[:, -1] == test_answer).mean()               # final answer right
    print(f"  length {length:3d}: every step right {clean:6.1%} (0.98**{length} = {0.98 ** length:5.1%})"
          f"   final answer right {right:6.1%}")
print("  Parity forgives an even number of slips, so the answer drifts towards 50%, not 0%.")

# --- Part 4: self-consistency -----------------------------------------------------------
LENGTH, QUESTIONS, MAX_CHAINS = 32, 1000, 41
test_bits, test_answer = make_strings(QUESTIONS, LENGTH, seed=3000)
rng = np.random.default_rng(11)
# answers[q, c] = final answer of chain c on question q (each chain slips independently)
answers = np.stack([solve_step_by_step(test_bits, slip=SLIP, rng=rng)[:, -1]
                    for _ in range(MAX_CHAINS)], axis=1)
print(f"\nPART 4. Self-consistency on strings of length {LENGTH}: k chains, majority answer")
for k in [1, 3, 5, 11, 21, 41]:
    votes_for_one = answers[:, :k].sum(axis=1)
    majority = (votes_for_one * 2 > k).astype(int)           # k is odd, so no ties
    accuracy = (majority == test_answer).mean()
    print(f"  k = {k:2d}: accuracy {accuracy:6.1%}   steps written per question: {k * LENGTH:5d}")

# A mistake that every chain shares is not voted away. Suppose that on 15% of the
# questions the model misreads the question itself, the same way in every chain.
misread = np.random.default_rng(13).random(QUESTIONS) < 0.15
shared = np.where(misread[:, None], 1 - answers, answers)
print("  The same, when 15% of questions are misread identically by every chain:")
for k in [1, 11, 41]:
    majority = (shared[:, :k].sum(axis=1) * 2 > k).astype(int)
    print(f"  k = {k:2d}: accuracy {(majority == test_answer).mean():6.1%}")
print("  Voting removes independent slips. It cannot remove a mistake all chains share.")
