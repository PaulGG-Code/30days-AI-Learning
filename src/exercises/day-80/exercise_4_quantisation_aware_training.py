"""
Lesson 80, Exercise 4: Quantisation-aware training at 3 bits

Post-training quantisation rounds a finished network and hopes. Quantisation-
aware training (QAT) lets the network practise being rounded: every forward
pass uses the ROUNDED weights, and the update is applied to full-precision
copies, as if the rounding step had slope 1.

A digit classifier (64 -> 16 -> 10) is trained normally, then three things are
compared at 3 bits per weight, from three random starting points:
  - round it as it is                              (post-training quantisation)
  - train it 100 more steps normally, then round    (a fair control: same extra training)
  - train it 100 more steps with QAT, then round

The script runs as it is, but train() ignores qat_bits, so the last two
columns are identical. Complete the TODO (it is one line) and compare.
"""
import numpy as np
from sklearn.datasets import load_digits

digits = load_digits()
X, y = digits.data / 16.0, digits.target
order = np.random.default_rng(0).permutation(len(X))
X_train, y_train = X[order[:1000]], y[order[:1000]]
X_test, y_test = X[order[1000:]], y[order[1000:]]
onehot = np.eye(10)[y_train]

def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def quantise(W, bits):
    """Symmetric, one scale per output channel (the lesson's quantise_weights)."""
    levels = 2 ** (bits - 1) - 1
    scale = np.abs(W).max(axis=0, keepdims=True) / levels
    return np.round(W / scale) * scale

def rounded(params, bits):
    """The network as it would be stored: both weight matrices quantised, biases left alone."""
    return [quantise(params[0], bits), params[1], quantise(params[2], bits), params[3]]

def forward(params, X):
    hidden = np.maximum(X @ params[0] + params[1], 0)
    return hidden @ params[2] + params[3], hidden

def train(params, steps, lr, qat_bits=None):
    """Full-batch Adam on the label loss. With qat_bits set, this is quantisation-aware training."""
    params = [p.copy() for p in params]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for step in range(1, steps + 1):
        # TODO: when qat_bits is set, the forward and backward passes must use the ROUNDED
        #       weights: used = rounded(params, qat_bits). Otherwise used = params.
        #       (The placeholder ignores qat_bits, so "QAT" is just ordinary training.)
        used = params
        logits, hidden = forward(used, X_train)
        grad = (softmax(logits) - onehot) / len(X_train)
        back = (grad @ used[2].T) * (hidden > 0)
        grads = [X_train.T @ back, back.sum(axis=0), hidden.T @ grad, grad.sum(axis=0)]
        # ...but the update goes to the full-precision copies (the straight-through trick).
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
    return params

def test_accuracy(params):
    return float(np.mean(forward(params, X_test)[0].argmax(axis=1) == y_test))

BITS, HIDDEN = 3, 16
print(f"Test accuracy, weights at {BITS} bits (except the first column)")
print("   start   full precision   rounded as it is   100 more steps, rounded   100 QAT steps, rounded")
rows = []
for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    start = [rng.normal(0, np.sqrt(2 / 64), (64, HIDDEN)), np.zeros(HIDDEN),
             rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, 10)), np.zeros(10)]
    trained = train(start, steps=150, lr=0.02)
    more = train(trained, steps=100, lr=0.005)
    qat = train(trained, steps=100, lr=0.005, qat_bits=BITS)
    rows.append([test_accuracy(trained), test_accuracy(rounded(trained, BITS)),
                 test_accuracy(rounded(more, BITS)), test_accuracy(rounded(qat, BITS))])
    print(f"   {seed:5d}   {rows[-1][0]:14.3f}   {rows[-1][1]:16.3f}   {rows[-1][2]:23.3f}   {rows[-1][3]:22.3f}")
mean = np.mean(rows, axis=0)
print(f"    mean   {mean[0]:14.3f}   {mean[1]:16.3f}   {mean[2]:23.3f}   {mean[3]:22.3f}")
