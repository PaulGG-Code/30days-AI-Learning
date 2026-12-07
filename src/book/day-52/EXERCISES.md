These exercises practise using a gradient as a working tool: predicting what a step will do, running a gradient check that can be trusted, finding bugs from the pattern of failures, and deriving the rule for a piece you have not seen before.

## Exercise 1: What a gradient promises, and what it does not

Take the lesson's single neuron: `z = w * x`, `a = relu(z)`, `L = (a - t) ** 2`, with `x = 1.5` and `t = 2.0`. At `w = 0.8` the loss is 0.64 and the gradient `dL/dw` is -2.4.

(a) For learning rates 0.01, 0.1 and 0.5, compute the new weight after one step of gradient descent, the loss that the gradient *predicts* (old loss plus gradient times the change in `w`), and the loss you *actually* get. What do the three rows tell you?

(b) Which learning rate would reach a loss of exactly zero in one step?

(c) The neuron is restarted at `w = -0.8`, where the loss is 4.0. What learning rate fixes it?

<details>
<summary>Show answer</summary>

**(a)** The update is `w = w - learning_rate * gradient`, so the change in `w` is `learning_rate * 2.4`.

| learning rate | new `w` | predicted loss | actual loss |
|---|---|---|---|
| 0.01 | 0.824 | `0.64 - 2.4 * 0.024 = 0.5824` | `(1.236 - 2) ** 2 = 0.5837` |
| 0.1 | 1.04 | `0.64 - 2.4 * 0.24 = 0.064` | `(1.56 - 2) ** 2 = 0.1936` |
| 0.5 | 2.0 | `0.64 - 2.4 * 1.2 = -2.24` | `(3.0 - 2) ** 2 = 1.0` |

For the small step, prediction and reality agree to three decimal places. For the middle step the loss does fall, but only to 0.19, not to the promised 0.06. For the large step the prediction is a negative loss, which a squared error can never have, and the real loss is 1.0: *worse* than where we started. The step went straight past the bottom of the valley and up the other side.

A gradient is the slope at one point. It promises what happens for a small enough step and nothing beyond that. "The loss rose after an update" does not mean the gradient was wrong. It usually means the step was too long for the curvature of the loss. This is why learning rates are small, why Lesson 41 warmed the learning rate up and clipped gradients, and why a loss that jumps around or explodes is first treated by lowering the learning rate.

**(b)** Zero loss needs `a = 2`, so `w * 1.5 = 2` and `w = 1.3333`. The change needed is 0.5333, and `0.5333 / 2.4 = 0.2222`. That it can be done in one step is a property of this one-weight problem, where the loss is an exact parabola in `w`. With millions of weights, no single learning rate is right for all of them at once.

**(c)** None. At `w = -0.8`, `z = -1.2`, the ReLU outputs 0 and its slope is 0, so the chain-rule product is zero: `dL/dw = -4.0 * 0 * 1.5 = 0`. The update is `learning_rate * 0`, whatever the learning rate. The loss is large and the gradient gives no direction at all. In a real network a unit in this state for *every* training example is a dead unit, and it can only be revived if the weights feeding it change for some other reason. It is one reason for careful initial weights, and for activation functions with a small non-zero slope on the negative side.

</details>

## Exercise 2: "Autograd is broken"

A team has written a custom layer for a model with 20 million parameters. To test it they run a gradient check, and report: "relative errors around 0.3 on every array, including the standard layers. The framework's autograd must be broken." Their setup: the model's usual 32-bit floats, a step of `1e-8` "for accuracy", dropout left on, one-sided differences, and a plan to check all 20 million parameters overnight. List what is wrong with the test and describe the check you would run instead.

<details>
<summary>Show answer</summary>

A failure on *every* array, including layers used by thousands of other people, points at the test, not at the framework. Four things are wrong with it, and each alone could cause the failure.

*   **32-bit floats with a step of `1e-8`.** A 32-bit float carries about seven significant digits. If a weight is around 0.5, adding `1e-8` does not change it at all, so the "nudged" loss equals the original and the estimated slope is zero or pure rounding noise. The lesson's table showed this in 64-bit, where the error grew again once the step went below about `1e-7`; in 32-bit the trouble starts at far larger steps.
*   **Dropout is on.** Dropout zeroes a different random set of units on each forward pass. The two nudged passes then compute two different functions, and their difference has nothing to do with the nudge. Any randomness in the forward pass must be switched off, or made identical between the two passes, for the check to mean anything.
*   **One-sided differences.** At a given step they are far less accurate than central differences (in the lesson's table, an error of `1.0e-07` against `7.6e-12` at a step of `1e-5`). Not fatal alone, but there is no reason to accept it.
*   **Checking all 20 million parameters.** Central differences need two forward passes per parameter: 40 million passes of a large model. It will not finish overnight, and it is not needed.

The check to run instead:

1.  Build a **tiny copy** of the model: the same layer types, including the custom one, with a handful of units and a batch of three or four examples.
2.  Convert it to **64-bit** floats and put it in evaluation mode (no dropout, no other randomness).
3.  Use **central differences** with a step near `1e-5`, on a few hundred **randomly chosen entries** from each array, and compare with autograd by **relative error**. A bug in a formula shows up in almost any entry, so a sample is enough.
4.  Expect about `1e-7` or better. If only the custom layer's parameters, and those upstream of it on the backward path, fail, the bug is in the custom layer's backward rule, which is by far the most likely outcome.

A bug that appears only at full size or in 32-bit is a numerical-precision problem, not a wrong derivative, and needs different tools (looking for overflow, `nan`, and very large or very small activations).

</details>

## Exercise 3: Find the bugs with a gradient check

Open the "Run it" tab and pick `exercise_3_find_the_bugs.py` from the file list. It contains the lesson's network and a backward pass "written by a colleague" that runs without complaint and contains two bugs. Complete the TODOs: write `numeric_gradient` with central differences, write `relative_error`, print the relative error for each of the four arrays, and use the pattern of failures to find and fix both bugs. You are done when all four relative errors are below `1e-7`. Write the check before you read `backward` closely: the point is to let the numbers tell you where to look.

<details>
<summary>Show answer</summary>

```python
import numpy as np

rng = np.random.default_rng(0)
N, D, H, K = 6, 4, 5, 3                           # examples, inputs, hidden units, classes
X = rng.normal(0, 1, (N, D))
Y = np.eye(K)[np.array([0, 2, 1, 2, 0, 1])]       # one-hot labels, (6, 3)
params = {"W1": rng.normal(0, 0.7, (D, H)), "b1": rng.normal(0, 0.1, H),
          "W2": rng.normal(0, 0.7, (H, K)), "b2": rng.normal(0, 0.1, K)}

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.maximum(0, z1)                        # ReLU
    z2 = a1 @ params["W2"] + params["b2"]
    return softmax(z2), (X, z1, a1)

def loss_of(params):
    probs = forward(params, X)[0]
    return -np.mean(np.sum(Y * np.log(probs), axis=1))

def backward(params, probs, Y, cache):
    """A colleague's backward pass. It runs. Is it right?"""
    X, z1, a1 = cache
    dz2 = (probs - Y) / len(X)
    dW2 = a1.T @ dz2
    db2 = dz2.mean(axis=0)
    da1 = dz2 @ params["W2"].T
    dz1 = da1 * (a1 >= 0)
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

probs, cache = forward(params, X)
grads = backward(params, probs, Y, cache)
print(f"loss = {loss_of(params):.6f}")

# TODO 1: the numerical gradient, by central differences
def numeric_gradient(array, eps=1e-5):
    grad = np.zeros_like(array)
    for index in np.ndindex(array.shape):
        original = array[index]
        array[index] = original + eps
        up = loss_of(params)
        array[index] = original - eps
        down = loss_of(params)
        array[index] = original                   # put the number back
        grad[index] = (up - down) / (2 * eps)
    return grad

# TODO 2: difference relative to the size of the numbers
def relative_error(a, b):
    return np.abs(a - b).max() / (np.abs(a).max() + np.abs(b).max())

# TODO 4: the two fixes
def backward_fixed(params, probs, Y, cache):
    X, z1, a1 = cache
    dz2 = (probs - Y) / len(X)
    dW2 = a1.T @ dz2
    db2 = dz2.sum(axis=0)                         # fix 1: sum, not mean (the / N is already in dz2)
    da1 = dz2 @ params["W2"].T
    dz1 = da1 * (z1 > 0)                          # fix 2: a1 >= 0 is ALWAYS true, so nothing was masked
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

# TODO 3: the check, before and after
fixed = backward_fixed(params, probs, Y, cache)
print("\nrelative error   as given    fixed")
for name in params:
    numeric = numeric_gradient(params[name])
    before, after = relative_error(grads[name], numeric), relative_error(fixed[name], numeric)
    print(f"   {name}            {before:.1e}   {after:.1e}   {'pass' if after < 1e-7 else 'FAIL'}")

numeric_b2 = numeric_gradient(params["b2"])
print(f"\nb2: the colleague's gradient is the right one divided by {(numeric_b2 / grads['b2']).mean():.2f}")
print(f"mask (a1 >= 0) lets through {(cache[2] >= 0).mean():.0%} of entries; (z1 > 0) lets through {(cache[1] > 0).mean():.0%}")
```

```text
loss = 1.549601

relative error   as given    fixed
   W1            2.6e-01   2.2e-11   pass
   b1            1.7e-01   2.1e-11   pass
   W2            3.5e-11   3.5e-11   pass
   b2            7.1e-01   1.8e-11   pass

b2: the colleague's gradient is the right one divided by 6.00
mask (a1 >= 0) lets through 100% of entries; (z1 > 0) lets through 73%
```

Read the "as given" column the way the lesson did. `W2` passes, so `dz2` and the `dW2` line are right. `b2` fails although it comes straight from `dz2`, so its own line is wrong: `dz2.mean(axis=0)` instead of `.sum(axis=0)`. The division by `N` was already done inside `dz2`, and averaging divides a second time, which is why the gradient is exactly 6 times too small. `W1` and `b1` both fail, so the fault is something they share, upstream of both: the ReLU line. `a1 >= 0` looks plausible, but `a1` is the *output* of ReLU and is never negative, so the mask is all ones and blocks nothing. The printout confirms it: 100% let through, against 73% for the correct `z1 > 0`.

Neither bug raises an error, and with both in place the network still trains. A bias gradient that is six times too small only makes the biases learn slowly. This is the kind of mistake that survives for months when the only test is "the loss goes down".

</details>

## Exercise 4: Two new pieces, two new gradients

Open the "Run it" tab and pick `exercise_4_new_gradients.py` from the file list. The network has been changed in two places: the hidden layer uses tanh instead of ReLU, and the loss has a penalty on large weights, `0.5 * lam * (sum of squared weights)`. The forward pass and the loss are updated, but the backward pass is not, so the gradient check at the bottom reports three failures. Derive the two missing rules, fix `backward`, and then train with and without the penalty to see what it does. You are done when all four arrays pass and the penalised run ends with clearly smaller weights.

<details>
<summary>Show answer</summary>

```python
import numpy as np

rng = np.random.default_rng(0)
N, D, H, K = 6, 4, 5, 3
X = rng.normal(0, 1, (N, D))
Y = np.eye(K)[np.array([0, 2, 1, 2, 0, 1])]
start = {"W1": rng.normal(0, 0.7, (D, H)), "b1": rng.normal(0, 0.1, H),
         "W2": rng.normal(0, 0.7, (H, K)), "b2": rng.normal(0, 0.1, K)}

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.tanh(z1)                              # CHANGED: tanh instead of ReLU
    z2 = a1 @ params["W2"] + params["b2"]
    return softmax(z2), (X, z1, a1)

def loss_of(params, lam):
    probs = forward(params, X)[0]
    data_loss = -np.mean(np.sum(Y * np.log(probs), axis=1))
    penalty = 0.5 * lam * ((params["W1"] ** 2).sum() + (params["W2"] ** 2).sum())   # CHANGED: new term
    return data_loss + penalty

def backward(params, probs, Y, cache, lam):
    X, z1, a1 = cache
    dz2 = (probs - Y) / len(X)
    dW2 = a1.T @ dz2
    db2 = dz2.sum(axis=0)
    da1 = dz2 @ params["W2"].T
    dz1 = da1 * (1 - a1 ** 2)                     # TODO 1: slope of tanh, from its own output
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0)
    dW1 = dW1 + lam * params["W1"]                # TODO 2: slope of 0.5 * lam * w ** 2 is lam * w
    dW2 = dW2 + lam * params["W2"]
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

def gradient_check(params, lam, eps=1e-5):
    """Largest relative error between backward() and central differences, per array."""
    grads = backward(params, forward(params, X)[0], Y, forward(params, X)[1], lam)
    errors = {}
    for name, array in params.items():
        numeric = np.zeros_like(array)
        for index in np.ndindex(array.shape):
            original = array[index]
            array[index] = original + eps
            up = loss_of(params, lam)
            array[index] = original - eps
            down = loss_of(params, lam)
            array[index] = original
            numeric[index] = (up - down) / (2 * eps)
        errors[name] = np.abs(grads[name] - numeric).max() / (np.abs(grads[name]).max() + np.abs(numeric).max())
    return errors

print("gradient check with lam = 0.1 (below 1e-7 is a pass):")
for name, error in gradient_check({k: v.copy() for k, v in start.items()}, lam=0.1).items():
    print(f"   {name}: {error:.1e}   {'pass' if error < 1e-7 else 'FAIL'}")

# TODO 3: what the penalty does to the weights
print("\n500 steps of gradient descent:")
for lam in (0.0, 0.01):
    p = {k: v.copy() for k, v in start.items()}
    for _ in range(500):
        probs, cache = forward(p, X)
        for name, grad in backward(p, probs, Y, cache, lam).items():
            p[name] -= 0.5 * grad
    size = np.sqrt((p["W1"] ** 2).sum() + (p["W2"] ** 2).sum())
    print(f"   lam = {lam:<5} data loss {loss_of(p, 0.0):.4f}   L2 norm of the weights {size:.3f}"
          f"   smallest probability given to a correct class {forward(p, X)[0][Y == 1].min():.3f}")
```

```text
gradient check with lam = 0.1 (below 1e-7 is a pass):
   W1: 3.4e-11   pass
   b1: 4.1e-11   pass
   W2: 5.3e-11   pass
   b2: 3.6e-11   pass

500 steps of gradient descent:
   lam = 0.0   data loss 0.0040   L2 norm of the weights 8.428   smallest probability given to a correct class 0.994
   lam = 0.01  data loss 0.0517   L2 norm of the weights 5.236   smallest probability given to a correct class 0.926
```

**The tanh rule.** Tanh acts on each entry separately, so, as with ReLU, the incoming gradient is multiplied entry by entry by the function's own slope. The slope of `tanh(z)` is `1 - tanh(z) ** 2`, and since `a1` already holds `tanh(z1)` the rule is `dz1 = da1 * (1 - a1 ** 2)`. Unlike ReLU's slope, this is never exactly zero, but it is close to zero whenever `a1` is near 1 or -1: a saturated tanh unit passes almost no gradient.

**The penalty rule.** The penalty contributes `0.5 * lam * w ** 2` for each weight, whose slope is `lam * w`. A weight now influences the loss along two paths, through the network and through the penalty, and the chain rule says the two contributions add. So the new term is added to what was already there: `dW = dW + lam * W`. In the starter, `b2` passed from the beginning because neither change touches its path.

**What the penalty does.** In each update, `lam * W` pulls every weight a little towards zero, in proportion to its size. With plain gradient descent this is exactly what **weight decay** means. The penalised network ends with weights of norm 5.2 instead of 8.4 and is less extreme in its confidence (0.926 against 0.994 for its least certain example), at the cost of a higher loss on the data it was trained on. Whether that trade is worth it can only be judged on held-out data. With an adaptive optimiser such as Adam, adding the penalty to the gradient and shrinking the weights directly are no longer the same thing, which is why Lesson 41 used AdamW, the variant that applies the shrinking as a separate step.

</details>
