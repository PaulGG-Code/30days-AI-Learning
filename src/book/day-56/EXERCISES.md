These exercises practise the lesson's arithmetic and its habit of measuring: predicting a vanishing signal from a line of initialisation code, reading the wiring of a transformer block, and then measuring two things the lesson only described.

## Exercise 1: The loss that sits at 6.908

A colleague trains a plain network of 24 ReLU layers, each 512 units wide, to sort images into 1,000 classes. The weights are created with `rng.normal(0, 0.01, (512, 512))`. The loss is 6.908 at the first step and still 6.908 after an hour. Annoyed, they change the 0.01 to 1.0 "to give it a kick", and the loss is `nan` on the first step. Explain both results with numbers, say what value they should have used, and say what you would still check after fixing it.

<details>
<summary>Show answer</summary>

First, 6.908 is `log(1000)`: the loss of a model that gives every class the same probability. The network is not learning badly. It is not responding to its input at all.

The lesson's rule: each plain ReLU layer multiplies the scale of the signal by about `std * sqrt(fan_in / 2)`. Here the fan-in is 512, so `sqrt(512 / 2) = 16`.

*   With std 0.01 the factor is `0.01 * 16 = 0.16` per layer. Over 24 layers that is `0.16 ** 24`, about 8e-20. The activations reaching the last layer are effectively zero, so the output is the same for every image, and the gradients reaching the early layers are smaller by the same factor. This is the vanishing case. No learning rate fixes it: a step of size 1e-20 is still nothing.
*   With std 1.0 the factor is 16 per layer, and `16 ** 24` is about 8e28. The logits are astronomically large, the softmax overflows, and the loss is `nan`. This is the exploding case.

The value that makes the factor 1 is `std = sqrt(2 / fan_in) = sqrt(2 / 512) = 0.0625`. Note that 0.01 is not "wrong" in general: it is wrong for this width. For a layer with 20,000 inputs, 0.01 would be exactly right.

What to check afterwards: print the activation scale and gradient scale of every layer before training, to confirm they are flat. And remember the lesson's finding that a flat scale was not enough for a plain 32-layer network: the scaled plain network still barely learned, because by the last layer every input produced almost the same vector. For 24 plain layers the practical advice is to add skip connections and normalisation, not only to fix the number.

</details>

## Exercise 2: Two blocks that differ by one line

Two teams show you the forward pass of their transformer block. `attention` and `mlp` are the two branches; `norm1` and `norm2` are layer normalisations.

Team A: `x = norm1(x + attention(x))` then `x = norm2(x + mlp(x))`

Team B: `x = x + attention(norm1(x))` then `x = x + mlp(norm2(x))`

(a) Which is pre-norm and which is post-norm? (b) In which does an untouched copy of the block's input reach the block's output? (c) Team B's 48-block model produces sensible activations inside the blocks, but the logits at the very end are large and grow as they add blocks. What is missing? (d) Team A's 48-block model only trains with a very small learning rate and a long warmup. What would you suggest they try, what evidence from the lesson supports it, and what would you tell them not to conclude from that evidence?

<details>
<summary>Show answer</summary>

**(a)** Team A is post-norm: the normalisation is applied after the branch's output has been added to the skip. Team B is pre-norm: the normalisation is applied to the input of each branch, inside it.

**(b)** Team B. In `x + attention(norm1(x))` the first `x` passes through nothing. In Team A's block, both additions are followed by a normalisation, which subtracts a mean and divides by a standard deviation, so what the skip carried is rescaled twice per block, 96 times in a 48-block model.

**(c)** The final normalisation. In pre-norm nothing ever resets the size of the stream: every branch adds to it. In the lesson's table the pre-norm activation scale rose from 1.6 after layer 1 to 5.6 after layer 32, and it keeps rising with depth. Inside the blocks this does no harm, because each branch normalises its own input. But the output layer reads the raw stream. Pre-norm models apply one more layer norm after the last block, before the projection to logits, as Lesson 41's model did.

**(d)** Try moving the normalisations inside the branches (Team B's wiring), with a final norm. The lesson's evidence: with everything else equal, the pre-norm network still learned when the learning rate was raised tenfold (validation loss 0.75) and when the scaled initialisation was used (1.04), while the post-norm network scored 2.75 (worse than guessing) and 1.81. And the measured cause: when the branch is as large as the skip, each post-norm layer divides the skip's contents by about `sqrt(2)`, so very little of the input survives many layers.

What not to conclude: that post-norm cannot work, or that our numbers transfer. In the lesson post-norm trained well with small starting weights and a gentle learning rate (0.52, close to pre-norm's 0.45). The experiment was 60 steps of a toy network on small images. It shows which wiring is more forgiving, which is a reason to try the change and measure, not a prediction of the result on their model.

</details>

## Exercise 3: What survives on the skip path?

Open the "Run it" tab and pick `exercise_3_skip_path_share.py` from the file list. It runs forward passes only, for pre-norm and post-norm networks of depth 4 to 64, and should report how much of the final vector is still the original input, carried down the skip connections. As it stands every entry is 1. Complete the TODOs: in the post-norm loop, track the number that the skip's copy of the input has been multiplied by (each normalisation divides it by that layer's standard deviation); return the share `multiplier * rms(x) / rms(h)`; then print the prediction `0.5 ** (depth / 2)` beside your measurements. You are done when the post-norm column for scaled initialisation falls to about 1e-05 at depth 32 and agrees with the prediction to within a factor of two at every depth.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

WIDTH = 64
digits = load_digits()
X = digits.data / 16.0
X = (X - X.mean()) / X.std()
x = X[:256]

def rms(a):
    return float(np.sqrt(np.mean(a ** 2)))

def layer_norm(x):
    centred = x - x.mean(axis=1, keepdims=True)
    std = np.sqrt((centred ** 2).mean(axis=1, keepdims=True)) + 1e-5
    return centred / std, std

def branch(u, W):
    return np.maximum(u, 0) @ W                       # relu, then one matrix

def input_share(design, std, depth, seed=0):
    """How much of the final vector is still the untouched input?
    Returns (multiplier on the skip path) * rms(input) / rms(final vector)."""
    rng = np.random.default_rng(seed)
    weights = [rng.normal(0, std, (WIDTH, WIDTH)) for _ in range(depth)]
    h, multiplier = x, 1.0
    for W in weights:
        if design == "pre-norm":
            normed, _ = layer_norm(h)
            h = h + branch(normed, W)                 # nothing touches the skip path
        else:                                         # post-norm
            h, norm_std = layer_norm(h + branch(h, W))
            multiplier *= float((1.0 / norm_std).mean())   # the norm divides the skip too
    return multiplier * rms(x) / rms(h)

SMALL, SCALED = 0.05, float(np.sqrt(2.0 / WIDTH))
print("Share of the final vector that is still the original input (1.0 = all of it)\n")
print(f"{'depth':>6}{'pre-norm':>12}{'post-norm':>12}{'pre-norm':>12}{'post-norm':>12}")
print(f"{'':>6}{'std 0.05':>12}{'std 0.05':>12}{'scaled':>12}{'scaled':>12}")
for depth in (4, 8, 16, 32, 64):
    row = [input_share(design, std, depth)
           for std in (SMALL, SCALED) for design in ("pre-norm", "post-norm")]
    print(f"{depth:>6}" + "".join(f"{value:>12.2g}" for value in row))

print("\nPrediction for post-norm with scaled init: the norm divides by about sqrt(2)")
print("at every layer, so the share should be about 0.5 ** (depth / 2):")
print("   " + "   ".join(f"depth {d}: {0.5 ** (d / 2):.2g}" for d in (4, 8, 16, 32, 64)))
```

Output:

```text
Share of the final vector that is still the original input (1.0 = all of it)

 depth    pre-norm   post-norm    pre-norm   post-norm
          std 0.05    std 0.05      scaled      scaled
     4        0.84        0.83        0.42        0.21
     8        0.74        0.69        0.32        0.06
    16        0.67        0.56        0.27      0.0032
    32        0.53        0.29        0.18     1.2e-05
    64        0.44        0.11        0.14     2.7e-10

Prediction for post-norm with scaled init: the norm divides by about sqrt(2)
at every layer, so the share should be about 0.5 ** (depth / 2):
   depth 4: 0.25   depth 8: 0.062   depth 16: 0.0039   depth 32: 1.5e-05   depth 64: 2.3e-10
```

Read the two "scaled" columns. In pre-norm the input's share falls slowly, from 0.42 to 0.14 over a sixteen-fold increase in depth: nothing rescales the skip, the stream merely grows around it. In post-norm it falls geometrically, and the simple prediction (divide by `sqrt(2)` per layer) matches the measurement at every depth: 1.2e-05 measured against 1.5e-05 predicted at depth 32. At depth 64 less than a billionth of the input is left. With small weights (std 0.05) the branch is much smaller than the skip, each normalisation divides by a number only slightly above 1, and post-norm keeps 0.29 at depth 32. That is why post-norm trained well in the lesson with small weights and badly with the scaled initialisation.

</details>

## Exercise 4: Tame a residual network without normalisation

Open the "Run it" tab and pick `exercise_4_scale_the_branch.py` from the file list. It extends the lesson's example: a 32-layer residual network with scaled initialisation and no normalisation, the design that exploded and failed to train. A published remedy is to make every branch smaller: `h = h + alpha * branch(h)`. The starter ignores `alpha`, so all four rows of its table are the same exploding network. Put `alpha` into the forward pass (TODO 1), then into the two places of the backward pass where the branch is involved (TODO 2). You are done when the gradient check at the top still shows two matching numbers, and the table shows the final activation scale falling as `alpha` falls, with at least one `alpha` that trains at both learning rates.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

DEPTH, WIDTH = 32, 64
SCALED = float(np.sqrt(2.0 / WIDTH))
digits = load_digits()
X = digits.data / 16.0
X = (X - X.mean()) / X.std()
X_train, y_train = X[:1400], digits.target[:1400]
X_val, y_val = X[1400:], digits.target[1400:]

def make_weights(std, seed=0):
    rng = np.random.default_rng(seed)
    weights = [rng.normal(0, std, (WIDTH, WIDTH)) for _ in range(DEPTH)]
    return weights, rng.normal(0, np.sqrt(1.0 / WIDTH), (WIDTH, 10))

def forward_backward(weights, W_out, alpha, x, labels):
    """Residual network WITHOUT normalisation: h = h + alpha * relu(h) @ W."""
    h, cache = x, []
    for W in weights:
        mask = h > 0
        a = h * mask
        h = h + alpha * (a @ W)                       # the branch, scaled down by alpha
        cache.append((a, mask))
    final_scale = float(np.sqrt(np.mean(h ** 2)))
    logits = h @ W_out
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    rows = np.arange(len(labels))
    loss = float(-np.log(probs[rows, labels] + 1e-300).mean())

    d_logits = probs.copy()
    d_logits[rows, labels] -= 1
    d_logits /= len(labels)
    W_out_grad = h.T @ d_logits
    g = d_logits @ W_out.T
    weight_grads = [None] * DEPTH
    for i in reversed(range(DEPTH)):
        a, mask = cache[i]
        weight_grads[i] = alpha * (a.T @ g)           # alpha appears here ...
        g = g + alpha * (g @ weights[i].T) * mask     # ... and here
    return loss, weight_grads, W_out_grad, final_scale

def train(alpha, learning_rate, steps=60, batch_size=32):
    weights, W_out = make_weights(SCALED)
    rng = np.random.default_rng(1)
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(steps):
            batch = rng.integers(0, len(X_train), batch_size)
            loss, grads, W_out_grad, _ = forward_backward(
                weights, W_out, alpha, X_train[batch], y_train[batch])
            if not np.isfinite(loss):
                return None
            for W, grad in zip(weights, grads):
                W -= learning_rate * grad
            W_out -= learning_rate * W_out_grad
        return forward_backward(weights, W_out, alpha, X_val, y_val)[0]

def show(value):
    return "    failed" if value is None else f"{value:>10.2f}"

# A gradient check first: after changing a forward pass, prove the backward pass matches.
weights, W_out = make_weights(0.05)                   # small weights: nothing explodes
alpha, eps = 0.3, 1e-5
_, grads, _, _ = forward_backward(weights, W_out, alpha, X[:20], digits.target[:20])
weights[5][3, 7] += eps
up = forward_backward(weights, W_out, alpha, X[:20], digits.target[:20])[0]
weights[5][3, 7] -= 2 * eps
down = forward_backward(weights, W_out, alpha, X[:20], digits.target[:20])[0]
numeric = (up - down) / (2 * eps)
print(f"gradient check: backward pass {grads[5][3, 7]:.6f}, by nudging the weight {numeric:.6f}\n")

print("Residual network, scaled init, no normalisation: h = h + alpha * branch(h)")
print(f"{'alpha':>24}{'final scale':>14}{'lr 0.03':>10}{'lr 0.1':>10}")
for label, alpha in [("1 (the lesson's)", 1.0), ("0.5", 0.5),
                     ("1 / sqrt(32) = 0.177", 1 / np.sqrt(DEPTH)), ("0.05", 0.05)]:
    weights, W_out = make_weights(SCALED)
    scale = forward_backward(weights, W_out, alpha, X_val, y_val)[3]
    print(f"{label:>24}{scale:>14.1f}{show(train(alpha, 0.03))}{show(train(alpha, 0.1))}")
```

Output:

```text
gradient check: backward pass -0.012319, by nudging the weight -0.012319

Residual network, scaled init, no normalisation: h = h + alpha * branch(h)
                   alpha   final scale   lr 0.03    lr 0.1
        1 (the lesson's)       72084.1    failed    failed
                     0.5          56.6    failed    failed
    1 / sqrt(32) = 0.177           1.8      0.71      0.47
                    0.05           1.1      1.12      0.60
```

With `alpha = 1` each layer roughly doubles the mean square, and the scale after 32 layers is 72,000. With `alpha = 1 / sqrt(32)` each layer multiplies the mean square by about `1 + 1/32`, and 32 of those give a factor of about `e = 2.7` in the mean square, about 1.6 in the scale. We measure 1.8, and the network trains at both learning rates. For comparison, the lesson's residual network with small weights (std 0.05) failed when the learning rate was raised to 0.3; this one still learns at 0.1. Making `alpha` smaller still (0.05) keeps the scale at 1.1 but slows learning, because the branches now contribute very little.

Two points to take away. Choosing `alpha` as one over the square root of the number of layers is the same variance arithmetic as the lesson's scaled initialisation, applied to a sum of branches instead of a chain of them; published transformer recipes do something similar by shrinking the starting weights of each branch as depth grows. And the gradient check is the habit to keep: after TODO 1 alone, the two numbers at the top disagree, which tells you the backward pass no longer matches the forward pass before any training is wasted. Lesson 57 makes that check part of a routine.

</details>
