These exercises practise the pieces of a hand-built network from today's lesson: reading array shapes, using a gradient check to find a bug, and extending backpropagation by one more layer.

## Exercise 1: Twenty times too big

A classmate copies the lesson's network and runs the gradient check on a batch of 20 images. Two of the lines read:

```text
  W2[5, 7]: backprop +0.09315871   numeric +0.00465794
  b2[7]: backprop +0.74938506   numeric +0.03746925
```

They train anyway, with batches of 32 and a learning rate of 0.1, and the training loss sits at 2.33 from the first epoch to the last. What is the bug, how do the two lines above point to it, and why does the loss get stuck at that particular value?

<details>
<summary>Show answer</summary>

Divide the two columns: 0.09315871 / 0.00465794 = 20.0 and 0.74938506 / 0.03746925 = 20.0. Backprop is exactly 20 times the true gradient, and 20 is the number of images in the batch. The loss is an *average* over the batch, but the backward pass is computing the gradient of the *sum*: the `/ N` is missing from `dz2 = (probs - Y) / N`.

A gradient that is `N` times too large acts like a learning rate that is `N` times too large. In training the batches hold 32 images, so the effective learning rate is 0.1 × 32 = 3.2. The lesson showed what a learning rate of 3.0 does to this network: the huge steps switch off every hidden ReLU neuron, and the network can then only output the same probabilities for every image. The best it can do is about 0.1 for each digit, and `-log(0.1)` is 2.30, the "pure guessing" loss. That is why the loss freezes just above 2.30.

The fix is to put the `/ N` back. (Lowering the learning rate to 0.1 / 32 would also work, but then the right learning rate would change every time the batch size did.)

</details>

## Exercise 2: Shapes before code

You want to adapt the lesson's network to recognise handwritten letters: images of 28 by 28 pixels, 26 classes, one hidden layer of 100 neurons, mini-batches of 50 images. Before writing any code, work out: (a) the shapes of `W1`, `b1`, `W2`, `b2` and the total number of parameters; (b) the shapes of `z1`, `probs`, `dz2`, `da1` and `dW1` during training; (c) roughly what the loss should be before any training.

<details>
<summary>Show answer</summary>

(a) Each image flattens to 28 × 28 = 784 numbers. So `W1` is (784, 100), `b1` is (100,), `W2` is (100, 26) and `b2` is (26,). Total: 78,400 + 100 + 2,600 + 26 = 81,126 parameters.

(b) With a batch of 50:

- `z1 = X @ W1 + b1` is (50, 784) @ (784, 100), giving (50, 100).
- `probs` has one row per image and one column per class: (50, 26).
- `dz2 = (probs - Y) / N` has the same shape as `z2` and `probs`: (50, 26).
- `da1 = dz2 @ W2.T` is (50, 26) @ (26, 100), giving (50, 100), the same shape as `a1`.
- `dW1 = X.T @ dz1` is (784, 50) @ (50, 100), giving (784, 100), the same shape as `W1`.

Every gradient has the shape of the array it belongs to, and the batch size 50 never appears in a parameter's shape: the same weights serve any batch size.

(c) An untrained network should give each of the 26 letters a probability of about 1/26, so the loss should start near `-log(1/26)`, which is about 3.26. A starting loss far from that (say 15, or 0.2) means something is wrong with the initial weights, the loss function or the labels.

</details>

## Exercise 3: Catch a bug with a gradient check

Open the "Run it" tab and pick `exercise_3_gradient_check.py` from the file list. It is the lesson's network with one bug planted in `backward`. It runs, and it even reaches a test accuracy of 0.964, so nothing looks wrong. First complete `numeric_gradient` (TODO 1) so that the check prints real numbers instead of `nan`, and note which parameters come out `DIFFERENT`. Then fix the bug (TODO 2). You are done when all five lines say `OK` and the final training loss has dropped from 0.0866 to 0.0753.

<details>
<summary>Show answer</summary>

With `numeric_gradient` written but the bug still in place, the check prints `DIFFERENT` for the three `W1` and `b1` entries and `OK` for `W2` and `b2`. So the last layer's gradients are right and the error is introduced on the way back to the first layer: the line `dz1 = da1` forgets the ReLU. It should block the gradient wherever `z1` was not positive.

```python
"""
Lesson 35, Exercise 3: Catch a bug with a gradient check

This is the lesson's network (64 -> 32 -> 10 on the 8x8 digits), but the backward
pass below contains ONE bug. The script runs and the network even learns something,
which is exactly why this kind of bug is dangerous.

Your job: write the gradient check, use it to find which gradients are wrong,
then fix the bug.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data / 16.0, digits.target, test_size=0.2, random_state=0, stratify=digits.target
)


def one_hot(labels, n_classes=10):
    out = np.zeros((len(labels), n_classes))
    out[np.arange(len(labels)), labels] = 1.0
    return out


def init_params(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(2 / 64), (64, 32)), "b1": np.zeros(32),
        "W2": rng.normal(0, np.sqrt(2 / 32), (32, 10)), "b2": np.zeros(10),
    }


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.maximum(z1, 0)
    z2 = a1 @ params["W2"] + params["b2"]
    return softmax(z2), (X, z1, a1)


def cross_entropy(probs, Y):
    return -np.mean(np.log((probs * Y).sum(axis=1) + 1e-12))


def backward(params, probs, Y, cache):
    X, z1, a1 = cache
    N = X.shape[0]
    dz2 = (probs - Y) / N
    dW2 = a1.T @ dz2
    db2 = dz2.sum(axis=0)
    da1 = dz2 @ params["W2"].T
    dz1 = da1 * (z1 > 0)           # fixed: ReLU passes gradient only where it was active
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def numeric_gradient(params, name, index, X, Y, eps=1e-5):
    """Estimate d(loss)/d(params[name][index]) without using backward().

    TODO 1: nudge params[name][index] up by eps and compute the loss, nudge it down
            by eps and compute the loss, put the original value back, and return
            (loss_plus - loss_minus) / (2 * eps).
    """
    original = params[name][index]
    params[name][index] = original + eps
    loss_plus = cross_entropy(forward(params, X)[0], Y)
    params[name][index] = original - eps
    loss_minus = cross_entropy(forward(params, X)[0], Y)
    params[name][index] = original
    return (loss_plus - loss_minus) / (2 * eps)


# --- Gradient check on 20 images ----------------------------------------------
params = init_params()
X_small, Y_small = X_train[:20], one_hot(y_train[:20])
probs, cache = forward(params, X_small)
grads = backward(params, probs, Y_small, cache)

print("Gradient check (backprop vs finite differences):")
for name, index in [("W1", (27, 3)), ("W1", (36, 20)), ("b1", (3,)), ("W2", (5, 7)), ("b2", (7,))]:
    numeric = numeric_gradient(params, name, index, X_small, Y_small)
    backprop = grads[name][index]
    agree = abs(backprop - numeric) < 1e-7
    print(f"  {name}{list(index)}: backprop {backprop:+.8f}   numeric {numeric:+.8f}   "
          f"{'OK' if agree else 'DIFFERENT'}")

# --- Train exactly as in the lesson --------------------------------------------
rng = np.random.default_rng(0)
Y_train = one_hot(y_train)
for epoch in range(30):
    order = rng.permutation(len(X_train))
    for start in range(0, len(order), 32):
        batch = order[start:start + 32]
        probs, cache = forward(params, X_train[batch])
        grads = backward(params, probs, Y_train[batch], cache)
        for name in params:
            params[name] -= 0.1 * grads[name]

train_loss = cross_entropy(forward(params, X_train)[0], Y_train)
test_accuracy = np.mean(forward(params, X_test)[0].argmax(axis=1) == y_test)
print(f"\nAfter 30 epochs: training loss {train_loss:.4f}, test accuracy {test_accuracy:.3f}")
```

Output:

```text
Gradient check (backprop vs finite differences):
  W1[27, 3]: backprop +0.01310153   numeric +0.01310153   OK
  W1[36, 20]: backprop +0.00000000   numeric +0.00000000   OK
  b1[3]: backprop +0.01337414   numeric +0.01337414   OK
  W2[5, 7]: backprop +0.00465794   numeric +0.00465794   OK
  b2[7]: backprop +0.03746925   numeric +0.03746925   OK

After 30 epochs: training loss 0.0753, test accuracy 0.967
```

Look at `W1[36, 20]`: the true gradient is exactly zero, because hidden neuron 20 was switched off for all 20 images, so nudging its weights changes nothing. The buggy version reported +0.097 there and would have kept adjusting a weight that had no effect on the loss.

The uncomfortable part is how little the bug cost: test accuracy 0.964 with it, 0.967 without, a difference of one test image. Only the training loss (0.0866 against 0.0753) and the gradient check gave it away. Bugs in a backward pass often look like "a model that is slightly worse than it should be", which is why the check is worth the ten lines.

</details>

## Exercise 4: Add a second hidden layer

Open the "Run it" tab and pick `exercise_4_second_hidden_layer.py`. The network is now 64 → 32 → 16 → 10. The forward pass is complete, but `backward` only computes gradients for the last layer, so the first two layers keep their random starting weights and test accuracy stalls at about 0.55. Finish `backward` by applying the lesson's steps 4 to 6 twice (TODO 1 and TODO 2). You are done when all six gradient-check lines say `OK` and test accuracy is above 0.95.

<details>
<summary>Show answer</summary>

The pattern for every layer is the same three moves: pass the gradient back through the weights (`@ W.T`), apply the ReLU mask of that layer, then compute that layer's weight and bias gradients from the layer's input.

```python
"""
Lesson 35, Exercise 4: Add a second hidden layer

The network is now 64 -> 32 -> 16 -> 10: two hidden layers instead of one.
The forward pass is already written. The backward pass only computes the
gradients of the LAST layer (W3, b3); the others are left at zero, so the first
two layers never change and the network learns far less than it could.

Your job: finish backward() by applying the chain rule two more times.
The gradient check below tells you when every gradient is right.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data / 16.0, digits.target, test_size=0.2, random_state=0, stratify=digits.target
)


def one_hot(labels, n_classes=10):
    out = np.zeros((len(labels), n_classes))
    out[np.arange(len(labels)), labels] = 1.0
    return out


def init_params(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(2 / 64), (64, 32)), "b1": np.zeros(32),
        "W2": rng.normal(0, np.sqrt(2 / 32), (32, 16)), "b2": np.zeros(16),
        "W3": rng.normal(0, np.sqrt(2 / 16), (16, 10)), "b3": np.zeros(10),
    }


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]       # (N, 32)
    a1 = np.maximum(z1, 0)
    z2 = a1 @ params["W2"] + params["b2"]      # (N, 16)
    a2 = np.maximum(z2, 0)
    z3 = a2 @ params["W3"] + params["b3"]      # (N, 10)
    return softmax(z3), (X, z1, a1, z2, a2)


def cross_entropy(probs, Y):
    return -np.mean(np.log((probs * Y).sum(axis=1) + 1e-12))


def backward(params, probs, Y, cache):
    X, z1, a1, z2, a2 = cache
    N = X.shape[0]
    grads = {name: np.zeros_like(value) for name, value in params.items()}

    # Last layer: exactly as in the lesson, with a2 playing the part of a1.
    dz3 = (probs - Y) / N                      # (N, 10)
    grads["W3"] = a2.T @ dz3                   # (16, 10)
    grads["b3"] = dz3.sum(axis=0)              # (10,)

    # Second hidden layer: back through W3, then through the second ReLU.
    da2 = dz3 @ params["W3"].T                 # (N, 10) @ (10, 16) -> (N, 16)
    dz2 = da2 * (z2 > 0)                       # (N, 16)
    grads["W2"] = a1.T @ dz2                   # (32, N) @ (N, 16) -> (32, 16)
    grads["b2"] = dz2.sum(axis=0)              # (16,)

    # First hidden layer: back through W2, then through the first ReLU.
    da1 = dz2 @ params["W2"].T                 # (N, 16) @ (16, 32) -> (N, 32)
    dz1 = da1 * (z1 > 0)                       # (N, 32)
    grads["W1"] = X.T @ dz1                    # (64, N) @ (N, 32) -> (64, 32)
    grads["b1"] = dz1.sum(axis=0)              # (32,)

    return grads


def numeric_gradient(params, name, index, X, Y, eps=1e-5):
    original = params[name][index]
    params[name][index] = original + eps
    loss_plus = cross_entropy(forward(params, X)[0], Y)
    params[name][index] = original - eps
    loss_minus = cross_entropy(forward(params, X)[0], Y)
    params[name][index] = original
    return (loss_plus - loss_minus) / (2 * eps)


# --- Gradient check on 20 images ----------------------------------------------
params = init_params()
X_small, Y_small = X_train[:20], one_hot(y_train[:20])
probs, cache = forward(params, X_small)
grads = backward(params, probs, Y_small, cache)

print("Gradient check (backprop vs finite differences):")
checks = [("W1", (27, 3)), ("b1", (3,)), ("W2", (3, 5)), ("b2", (5,)), ("W3", (5, 7)), ("b3", (7,))]
for name, index in checks:
    numeric = numeric_gradient(params, name, index, X_small, Y_small)
    backprop = grads[name][index]
    agree = abs(backprop - numeric) < 1e-7
    print(f"  {name}{list(index)}: backprop {backprop:+.8f}   numeric {numeric:+.8f}   "
          f"{'OK' if agree else 'DIFFERENT'}")

# --- Train --------------------------------------------------------------------
rng = np.random.default_rng(0)
Y_train = one_hot(y_train)
for epoch in range(1, 31):
    order = rng.permutation(len(X_train))
    for start in range(0, len(order), 32):
        batch = order[start:start + 32]
        probs, cache = forward(params, X_train[batch])
        grads = backward(params, probs, Y_train[batch], cache)
        for name in params:
            params[name] -= 0.1 * grads[name]
    if epoch % 10 == 0:
        loss = cross_entropy(forward(params, X_train)[0], Y_train)
        test_accuracy = np.mean(forward(params, X_test)[0].argmax(axis=1) == y_test)
        print(f"epoch {epoch}: training loss {loss:.4f}, test accuracy {test_accuracy:.3f}")
```

Output:

```text
Gradient check (backprop vs finite differences):
  W1[27, 3]: backprop -0.00421724   numeric -0.00421724   OK
  b1[3]: backprop +0.00337942   numeric +0.00337942   OK
  W2[3, 5]: backprop -0.00208835   numeric -0.00208835   OK
  b2[5]: backprop +0.07148120   numeric +0.07148120   OK
  W3[5, 7]: backprop +0.01525009   numeric +0.01525009   OK
  b3[7]: backprop +0.01052043   numeric +0.01052043   OK
epoch 10: training loss 0.1205, test accuracy 0.944
epoch 20: training loss 0.0608, test accuracy 0.969
epoch 30: training loss 0.0327, test accuracy 0.964
```

All six gradients now match, and the network learns: 0.964 on the test set, against 0.553 when only the last layer was being trained. Notice that it is no better than the lesson's one-hidden-layer network (0.967). On 1,437 small images there is not much left for extra depth to find; more layers pay off on larger and harder problems. Notice also that you did not have to derive anything new. Backpropagation through ten layers is this same block of four lines written ten times, which is exactly the repetition that Lesson 38 hands over to the computer.

</details>
