These exercises practise the two economies of this lesson, training fewer numbers and storing each number in fewer bits, and the judgement of when to use them at all.

## Exercise 1: Fifty customers

A language model has 124 million weights in 12 blocks. In each block you put LoRA adapters of rank 8 on two attention matrices, each 768 by 768. How many numbers are trained, and what share of the model is that? Your company then fine-tunes the model separately for 50 customers. Compare the storage needed for 50 fully fine-tuned copies with one base model plus 50 adapters, at 4 bytes per number.

<details>
<summary>Show answer</summary>

**Trainable numbers.** One adapter is a `B` of 768 by 8 and an `A` of 8 by 768: `8 * (768 + 768) = 12,288` numbers. There are `12 * 2 = 24` adapted matrices, so `24 * 12,288 = 294,912` trainable numbers. Out of 124 million that is about 0.24%.

(For comparison, each adapted matrix alone holds `768 * 768 = 589,824` weights, so the adapter is about 2% of the matrix it sits on. The share of the whole model is much smaller because most matrices get no adapter.)

**Storage.** One full copy is `124,000,000 * 4` bytes, about 496 MB. Fifty copies: about 24.8 GB.

One adapter is `294,912 * 4` bytes, about 1.2 MB. Fifty adapters are about 59 MB, plus one shared base model of 496 MB: about 555 MB in total, roughly 45 times less. Each new customer adds 1.2 MB instead of 496 MB.

The second saving is operational: one base model can stay loaded in memory and serve all fifty customers by switching adapters, instead of fifty separate models being loaded and unloaded.

</details>

## Exercise 2: Prompt, retrieve, fine-tune or compress?

For each situation, say what you would do first and why.

(a) A support assistant must answer questions about a product catalogue whose prices and stock change every week.

(b) A model must return every answer as JSON with your company's field names. A long prompt with ten examples gets it right 93% of the time, and the long prompt is paid for on every request. You have 5,000 correct input-output pairs from the past year.

(c) A team has 30 examples of "our brand voice" and wants to fine-tune a model on them.

(d) A model you are happy with takes 28 GB at 32 bits per weight. It must run on laptops with 8 GB of memory and no network connection.

<details>
<summary>Show answer</summary>

**(a) Retrieve.** The model is missing knowledge, and the knowledge changes weekly. Look up the relevant catalogue entries at question time and put them in the prompt. Fine-tuning would have to be repeated every week, would store prices unreliably, and could not show where an answer came from.

**(b) Fine-tune, with LoRA.** The model is missing a behaviour (a strict format), prompting has been tried and falls short, there is plenty of good data, and the long prompt is a running cost that fine-tuning removes. Hold back a few hundred of the 5,000 pairs as an evaluation set that training never sees, and compare the fine-tuned model with the 93% baseline on it.

**(c) Not yet: prompt.** Thirty examples are too few to fine-tune on and leave nothing over for evaluation; the likely result is an adapter that has memorised thirty texts. Put a handful of the examples and a description of the voice into the prompt, and keep the rest to judge the results. If that is not good enough, the next step is collecting a few hundred examples, not training on thirty.

**(d) Quantise, then measure.** The model has `28 GB / 4 bytes = 7 billion` weights. At 8 bits it needs about 7 GB, which leaves almost nothing of the 8 GB for the computation itself and the rest of the system. At 4 bits it needs about 3.5 GB, which fits. Four bits is beyond what simple rounding does well, so use an established 4-bit method rather than your own, and run your evaluation set on the quantised model before shipping it. If the quality loss is too large, the alternative is a smaller model, quantised less.

</details>

## Exercise 3: LoRA by hand

Open the "Run it" tab and pick `exercise_3_lora_by_hand.py` from the file list. A pretrained matrix of 600 weights must be adapted to a new task from 80 examples, by training only a rank-2 pair `B` and `A`. The optimiser and the data are ready; as it stands nothing is learned, and the test error stays at 2.9268. Complete TODOs 1 to 3: the effective weights, the two gradients, and the merged result.

You are done when the test error after LoRA is below 0.02 with 100 trainable numbers instead of 600, the pretrained weights are reported as untouched, and the merged matrix agrees with "base + adapter" to within rounding. Then do TODO 4: predict what happens when `A` also starts at zero.

<details>
<summary>Show answer</summary>

```python
import numpy as np

rng = np.random.default_rng(1)
d_in, d_out, rank = 30, 20, 2

# A "pretrained" weight matrix, and a new task whose true weights differ by a rank-2 shift.
W_pretrained = rng.normal(0, 1 / np.sqrt(d_in), (d_out, d_in))
shift = rng.normal(size=(d_out, 2)) @ rng.normal(size=(2, d_in)) / np.sqrt(d_in)
W_new_task = W_pretrained + shift


def new_task_data(n):
    X = rng.normal(size=(n, d_in))
    return X, X @ W_new_task.T + rng.normal(0, 0.1, (n, d_out))


X_train, Y_train = new_task_data(80)
X_test, Y_test = new_task_data(1000)


def error(W, X, Y):
    return ((X @ W.T - Y) ** 2).mean()


def gradient_wrt_weights(W):
    """Gradient of the training error with respect to a full weight matrix W."""
    return 2 * (X_train @ W.T - Y_train).T @ X_train / Y_train.size


def adam(params, gradients, steps=400, lr=0.01):
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        for i, grad in enumerate(gradients()):
            m[i] = 0.9 * m[i] + 0.1 * grad
            v[i] = 0.999 * v[i] + 0.001 * grad ** 2
            params[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)


def train_lora(A, B):
    def gradients():
        W_effective = W_pretrained + B @ A          # the frozen weights plus the low-rank update
        G = gradient_wrt_weights(W_effective)
        return [G @ A.T, B.T @ G]                   # gradient for B, gradient for A

    adam([B, A], gradients)
    return W_pretrained + B @ A                     # the merged weights


print(f"Pretrained model on the new task: test error {error(W_pretrained, X_test, Y_test):.4f}")

A = rng.normal(0, 1 / np.sqrt(d_in), (rank, d_in))   # small random numbers
B = np.zeros((d_out, rank))                          # zeros, so training starts at the pretrained model
W_before = W_pretrained.copy()
W_merged = train_lora(A, B)
print(f"After LoRA with rank {rank}:           test error {error(W_merged, X_test, Y_test):.4f}")
print(f"Trainable numbers: {A.size + B.size} (A: {A.size}, B: {B.size}) instead of {W_pretrained.size}")
print("Pretrained weights left untouched:", bool((W_pretrained == W_before).all()))

two_step = X_test @ W_pretrained.T + (X_test @ A.T) @ B.T
print(f"Merged vs. base + adapter, largest difference: {np.abs(X_test @ W_merged.T - two_step).max():.1e}")

# What if A starts at zero as well?
A0, B0 = np.zeros((rank, d_in)), np.zeros((d_out, rank))
W_stuck = train_lora(A0, B0)
print(f"\nWith A and B both starting at zero: test error {error(W_stuck, X_test, Y_test):.4f}")
print("Largest entry of A and of B after training:", np.abs(A0).max(), np.abs(B0).max())
```

Output:

```text
Pretrained model on the new task: test error 2.9268
After LoRA with rank 2:           test error 0.0110
Trainable numbers: 100 (A: 60, B: 40) instead of 600
Pretrained weights left untouched: True
Merged vs. base + adapter, largest difference: 5.3e-15

With A and B both starting at zero: test error 2.9268
Largest entry of A and of B after training: 0.0 0.0
```

With a sixth of the weights trainable, the error falls from 2.93 to 0.011, next to the noise floor of 0.01. The pretrained matrix is bit-for-bit the same as before, and folding `B @ A` into it gives the same predictions as applying base and adapter separately: the difference of 5.3e-15 is floating-point rounding.

TODO 4: with `A` and `B` both zero, nothing is learned at all. The gradient for `B` is `G @ A.T`, which is zero because `A` is zero, and the gradient for `A` is `B.T @ G`, which is zero because `B` is zero. Each matrix can only learn through the other, so two zeros stay zero for ever, however long you train. This is why LoRA starts one of them at zero (so the model starts unchanged) and the other at small random values (so there is something to learn through).

</details>

## Exercise 4: Per-row quantisation

Open the "Run it" tab and pick `exercise_4_quantise_per_row.py`. It extends the lesson's quantisation example. There, one scale and one zero-point served a whole matrix. But the rows of the first weight matrix do not all span the same range, and a row of small weights gets only a few of the available integer values. Complete `per_row` so that each row is quantised with its own scale and zero-point (TODO 1), and count the extra numbers this needs (TODO 2).

You are done when the 3-bit accuracy rises from 0.9444 to above 0.96, the average error is lower in every row of the table, and the script reports 80 extra numbers.

<details>
<summary>Show answer</summary>

```python
import warnings

import numpy as np
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def quantise(weights, bits=8):
    """Affine quantisation of a whole array with ONE scale and ONE zero-point."""
    levels = 2 ** bits - 1
    scale = (weights.max() - weights.min()) / levels
    zero_point = np.round(-weights.min() / scale)
    codes = np.clip(np.round(weights / scale) + zero_point, 0, levels).astype(np.uint8)
    return codes, scale, zero_point


def dequantise(codes, scale, zero_point):
    return ((codes.astype(np.float32) - zero_point) * scale).astype(np.float32)


def whole_matrix(W, bits):
    """The lesson's method: quantise, then restore, with one range for the whole matrix."""
    return dequantise(*quantise(W, bits))


def per_row(W, bits):
    """Quantise each row on its own, so every row gets a scale that fits its own range."""
    return np.stack([dequantise(*quantise(row, bits)) for row in W])


X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=200, random_state=0).fit(X_train, y_train)
W1, W2 = [m.T.astype(np.float32) for m in model.coefs_]      # (32, 64) and (10, 32): one row per unit
b1, b2 = [b.astype(np.float32) for b in model.intercepts_]


def accuracy(W1, W2):
    hidden = np.maximum(0, X_test @ W1.T + b1)
    return ((hidden @ W2.T + b2).argmax(axis=1) == y_test).mean()


row_ranges = W1.max(axis=1) - W1.min(axis=1)
print(f"Range of the whole first matrix: {W1.max() - W1.min():.2f}")
print(f"Range of its rows: from {row_ranges.min():.2f} to {row_ranges.max():.2f}")
print(f"\nAccuracy with 32-bit weights: {accuracy(W1, W2):.4f}\n")

print("bits   whole matrix   per row   average error, whole -> per row")
for bits in (8, 4, 3, 2):
    whole = accuracy(whole_matrix(W1, bits), whole_matrix(W2, bits))
    rows = accuracy(per_row(W1, bits), per_row(W2, bits))
    error_whole = np.abs(whole_matrix(W1, bits) - W1).mean()
    error_rows = np.abs(per_row(W1, bits) - W1).mean()
    print(f"{bits:>4}   {whole:>12.4f}   {rows:>7.4f}   {error_whole:.4f} -> {error_rows:.4f}")

extra = 2 * (len(W1) + len(W2)) - 2 * 2
print(f"\nPrice of per-row quantisation: {extra} extra numbers to store "
      f"(a scale and a zero-point for each of the {len(W1) + len(W2)} rows instead of each of the 2 matrices).")
```

Output:

```text
Range of the whole first matrix: 1.63
Range of its rows: from 0.85 to 1.52

Accuracy with 32-bit weights: 0.9741

bits   whole matrix   per row   average error, whole -> per row
   8         0.9759    0.9741   0.0015 -> 0.0011
   4         0.9685    0.9685   0.0252 -> 0.0184
   3         0.9444    0.9648   0.0534 -> 0.0389
   2         0.8389    0.8796   0.1271 -> 0.0919

Price of per-row quantisation: 80 extra numbers to store (a scale and a zero-point for each of the 42 rows instead of each of the 2 matrices).
```

The whole first matrix spans a range of 1.63, but its rows span between 0.85 and 1.52. With one scale for the whole matrix, a row that only uses half the range only uses about half of the integer values. Giving each row its own scale makes its steps finer, and the average rounding error falls by more than a quarter at every bit width.

At 8 bits and 4 bits this changes little, because the errors were already too small to matter (the 8-bit difference, 0.9759 against 0.9741, is a single test image). Where precision is scarce it helps: at 3 bits accuracy goes from 0.9444 to 0.9648, about two thirds of the way back to the original 0.9741, and at 2 bits from 0.8389 to 0.8796.

The price is 80 extra numbers on top of 2,368 weights, a few percent. This trade, a little bookkeeping for a better fit to each part of the matrix, is one of the ideas behind the methods that make 4-bit models work.

</details>
