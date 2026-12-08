
# Lesson 52: Calculus for machine learning: gradients, the chain rule and backpropagation in matrix form

## Which way is down

On a slope in thick fog, our explorer cannot see the valley. What can be done is to feel the ground underfoot: which way it tilts, and how steeply. That is enough to walk downhill, one step at a time.

Training a model is that walk. The loss is the height, the model's weights are the position, and the tilt of the ground is the **gradient**. Lesson 35 wrote a backward pass that computed the gradient of a small network, and Lesson 38 built an engine that does it automatically. Both lessons asked you to accept a few formulas: `probs - Y`, a transpose here, a mask there. This lesson is where those formulas come from. It is calculus with everything written as numpy, and every formula is checked the same way: nudge a number, watch the loss.

One model is carried through, in the example file `gradients_and_backprop_by_hand.py`. It is Lesson 35's network shrunk until it can be printed: 4 inputs, 5 hidden units with ReLU, 3 classes, 6 examples, 43 parameters. The forward pass and the names are Lesson 35's:

```python
def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]          # (N, 5)
    a1 = np.maximum(0, z1)                        # ReLU
    z2 = a1 @ params["W2"] + params["b2"]         # (N, 3) scores
    return softmax(z2), (X, z1, a1)
```

The loss is the cross-entropy, the average over the six examples of `-log(probs[correct class])`. With its random starting weights the network has a loss of 1.549601.

## A derivative is a sensitivity

Pick one weight, `W2[0, 0]`, hold the other 42 fixed, and change it a little. The loss changes a little. The **derivative** of the loss with respect to that weight is the ratio of the two: change in loss divided by change in weight, for a change small enough that the ratio stops depending on its size.

```text
1. Nudge ONE weight, W2[0, 0], and watch the loss
   nudge 0.1     loss changes by -0.01347479   change / nudge = -0.13475
   nudge 0.01    loss changes by -0.00135709   change / nudge = -0.13571
   nudge 0.001   loss changes by -0.00013580   change / nudge = -0.13580
   nudge 0.0001  loss changes by -0.00001358   change / nudge = -0.13581
   the ratio settles at the derivative. Backpropagation says -0.13581
```

Read the derivative as a **sensitivity**, an exchange rate between the weight and the loss. Here it is about -0.136: raise this weight by a small amount and the loss falls by 0.136 times that amount. The sign says which way to move, and the size says how much this weight matters at the moment. A derivative of zero means the weight has no effect on the loss just now.

The derivative describes the slope at one point only. Move the weights and every derivative changes. That is why training takes many small steps and measures again after each.

## Many inputs: partial derivatives and the gradient

A loss depends on many numbers at once. The derivative with respect to one of them, with all the others held still, is called a **partial derivative**. Collect the partial derivatives for every entry of an array, in an array of the same shape, and you have the **gradient** of the loss with respect to that array. Here it is for `W2`, measured by nudging each of its 15 entries in turn:

```text
[[-0.1358  0.2428 -0.107 ]
 [ 0.019  -0.027   0.008 ]
 [-0.0979  0.2264 -0.1285]
 [-0.1503  0.3599 -0.2096]
 [-0.1899  0.4067 -0.2168]]
```

The top-left entry is the -0.1358 from the last section. Lesson 35's rule, "a gradient always has the same shape as the thing it is the gradient of", is simply this definition.

The gradient has a geometric meaning that makes it the right thing to follow. Treat it as a direction in the space of weights. Of all the directions you could move in, **the gradient is the one in which the loss rises fastest**, and the rate of that rise is the gradient's length (its L2 norm, from Lesson 51). We can test this. Move `W2` a distance of 0.01 along the gradient, then along 2,000 random directions, then against the gradient:

```text
   step of length 0.01 along the gradient:   loss +0.007849   (predicted: step * length of gradient = +0.007822)
   best of 2,000 random directions:        loss +0.005694
   step AGAINST the gradient:              loss -0.007796
```

No random direction raised the loss as much as the gradient direction, and stepping the opposite way lowered it by almost the same amount. That last line is gradient descent: `weights -= learning_rate * gradient`. The prediction, step times slope, is close but not exact (0.007822 against 0.007849), because the slope itself changes along the way. The larger the step, the worse the straight-line prediction, and this is the whole reason a learning rate can be too large.

## The numerical gradient, and why nobody trains with it

Measuring a slope by nudging is called a **finite-difference** estimate, and the array of such estimates is the **numerical gradient**.

```python
def numeric_gradient(f, array, eps=1e-5):
    """Central differences: nudge each entry up and down, measure the slope of f()."""
    grad = np.zeros_like(array)
    for index in np.ndindex(array.shape):
        original = array[index]
        array[index] = original + eps
        up = f()
        array[index] = original - eps
        down = f()
        array[index] = original                   # put the number back
        grad[index] = (up - down) / (2 * eps)
    return grad
```

It needs no derivation, so it is very hard to get wrong. It has three pitfalls.

**Step size.** There are two ways to estimate. The **one-sided** difference nudges up only: `(f(w + h) - f(w)) / h`. The **central** difference nudges both ways: `(f(w + h) - f(w - h)) / (2 * h)`. Here is the error of each, for a range of step sizes:

```text
   step      one-sided error   central error
   1e-01           1.1e-03         1.9e-05
   1e-03           1.0e-05         1.9e-09
   1e-05           1.0e-07         7.6e-12
   1e-07           1.3e-09         9.6e-10
   1e-09           1.7e-07         6.1e-08
   1e-11           1.2e-05         1.2e-05
   1e-13           3.7e-04         3.7e-04
```

Two effects pull in opposite directions. With a large step the estimate is a slope across a curve, not at a point; the central difference suffers much less from this, which is why it is the one to use. With a tiny step, `f(w + h)` and `f(w - h)` agree in nearly all their digits, the subtraction leaves only rounding noise, and dividing by a tiny `h` magnifies it. The best step sits in between, around `1e-5` for 64-bit numbers. In 32-bit floating point, which carries about seven significant digits, the rounding problem arrives far sooner, so always run this kind of check in 64-bit.

**Cost.** Each parameter needs two forward passes:

```text
   cost: 86 forward passes for 43 parameters; backpropagation: 1 forward + 1 backward
```

For a model with a billion parameters, that is two billion forward passes for one update.

**Kinks.** ReLU has a corner at zero, where it has no slope at all. A central difference straddling the corner reports 0.5, a value ReLU's slope never takes anywhere. If a check fails by a hair on one entry, a unit sitting almost exactly on a kink is a likely cause.

So the numerical gradient is a test instrument, not a training method. To train, we need the gradient by formula, and one rule produces every formula.

## The chain rule

Models are built by feeding the output of one step into the next. The **chain rule** says how sensitivities combine along such a chain: **multiply the local slopes**. If changing `w` by a little changes `z` at a rate of 1.5, and changing `z` changes the loss at a rate of -1.6, then changing `w` changes the loss at a rate of `1.5 * -1.6`.

A single neuron shows it. The chain is `z = w * x`, then `a = relu(z)`, then `L = (a - t) ** 2`, with `x = 1.5` and target `t = 2.0`. Each step has a local slope you can read off: `dL/da = 2 * (a - t)`; `da/dz` is 1 if `z > 0` and 0 otherwise; `dz/dw = x`.

```text
4. Chain rule: w -> z = w * x -> a = relu(z) -> L = (a - t) ** 2
   w = +0.8: L = 0.64   dL/da -1.6 * da/dz 1 * dz/dw 1.5 = -2.40   numeric -2.400000
   w = -0.8: L = 4.00   dL/da -4.0 * da/dz 0 * dz/dw 1.5 = +0.00   numeric +0.000000
```

The product of three local slopes matches the nudge to six decimal places. The second line is worth a pause. With `w = -0.8` the loss is large, yet the gradient is exactly zero: ReLU's slope is 0 there, and a zero anywhere in a product makes the whole product zero. The weight receives no signal about how to improve. This is how a "dead" ReLU unit stops learning, and it is the chain rule's most practical lesson: gradients are products, and products can vanish or grow enormous.

There is one more clause. If a number influences the loss along several paths, the contributions **add**. Lesson 38's engine wrote `self.grad += ...` for exactly that reason, and every sum in the rules below is this clause at work.

Backpropagation is the chain rule applied from the loss backwards, one step at a time, passing along a running product. Lesson 35 called that running product `dz2`, `da1`, `dz1`: "the gradient of the loss with respect to this array".

## The Jacobian, as intuition only

When a step takes a vector in and gives a vector out, its "local slope" is a table: entry `[i, j]` says how much output `i` changes per unit change in input `j`. This table of all partial derivatives is the **Jacobian**. Softmax on three scores is small enough to look at:

```text
   probs = [0.7054 0.2595 0.0351]
[[ 0.2078 -0.183  -0.0248]
 [-0.183   0.1922 -0.0091]
 [-0.0248 -0.0091  0.0339]]
   matches diag(p) - outer(p, p): True   each column sums to [0. 0. 0.]
```

The diagonal is positive (raise a score and its own probability rises), everything else is negative (the others must fall), and each column sums to zero because the probabilities must still add up to 1.

In matrix form the chain rule is: multiply the incoming gradient by the transposed Jacobian. You will almost never build one, though. For a layer with 4,096 inputs and 4,096 outputs the Jacobian has nearly 17 million entries per example, and most of them are zero or repeat a pattern. Each rule of backpropagation is a shortcut that gives the result of that multiplication without the table. The three shortcuts below cover most of a neural network.

## Rule 1: softmax and cross-entropy give `probs - one_hot`

Take one example with correct class `c`. The loss is `-log(probs[c])`, and `probs[c] = exp(z[c]) / sum(exp(z))`. Taking the log of that fraction gives a simpler expression for the loss:

`loss = log(sum(exp(z))) - z[c]`

Now differentiate with respect to one score `z[j]`. The first term gives `exp(z[j]) / sum(exp(z))`, which is exactly `probs[j]`. The second term gives 1 if `j` is the correct class and 0 otherwise, which is the one-hot vector. So:

`dL/dz = probs - one_hot`

The long way round, through the Jacobian, agrees:

```text
   chain rule, J.T @ dL/dp = [-0.2946  0.2595  0.0351]
   probs - one_hot         = [-0.2946  0.2595  0.0351]
```

The result reads naturally: the correct class, given 0.7054, gets -0.2946 ("raise this score"), and each wrong class gets its own probability ("lower this one"). When the model is confidently right, the gradient is nearly zero. For a batch, the loss is an average over `N` examples, so each row is divided by `N`. This is the first line of Lesson 35's backward pass, `dz2 = (probs - Y) / N`.

## Rule 2: the linear layer

The layer is `z2 = a1 @ W2 + b2`. Written out for one entry: `z2[n, j]` is the sum over `i` of `a1[n, i] * W2[i, j]`, plus `b2[j]`. Three questions, three answers.

*   **The weights.** `W2[i, j]` appears only in score `j`, multiplied by `a1[n, i]`. So for one example its gradient is `a1[n, i] * dz2[n, j]`: the input it was multiplied by, times the gradient arriving at the output it fed. Over all `i` and `j` at once, that is the **outer product** `np.outer(a1[n], dz2[n])`. The weight is used by every example in the batch, so the contributions add, and the sum of those outer products is `a1.T @ dz2`.
*   **The bias.** `b2[j]` is added to score `j` of every example with slope 1, so its gradient is the column sum, `dz2.sum(axis=0)`.
*   **The input.** `a1[n, i]` feeds all three scores of its example, through row `i` of `W2`. Adding those three paths gives `dz2 @ W2.T`. This is the gradient handed back to the layer below.

```python
    dz2 = (probs - Y) / len(X)                    # rule 1: softmax + cross-entropy
    dW2 = a1.T @ dz2                              # rule 2: linear layer, weights
    db2 = dz2.sum(axis=0)                         #         linear layer, bias
    da1 = dz2 @ params["W2"].T                    #         linear layer, input
```

So the transposes are not a trick to make shapes fit. `a1.T @ dz2` is "for every weight, input times output gradient, summed over the batch", and `dz2 @ W2.T` is "for every input, the blame from every output it fed". Lesson 38's engine has the same rule for a single multiplication, `self.grad += other.data * out.grad`: the other factor, times the gradient coming back. The matrix form is that line applied to every weight at once.

Lesson 51 adds a remark. For one example the weight gradient is an outer product, a rank-1 matrix. A batch gradient is a sum of `N` of them, so its rank is at most `N`.

## Rule 3: ReLU

`a1 = np.maximum(0, z1)` acts on each entry separately. Its slope is 1 where `z1` is positive and 0 where it is negative, so the gradient passes through unchanged where the unit was active and is blocked where it was not: `dz1 = da1 * (z1 > 0)`. At exactly zero the slope is undefined, and by convention most code uses 0. Every elementwise function works this way: multiply the incoming gradient, entry by entry, by the function's own slope. (Lesson 38's tanh rule, `(1 - t * t) * out.grad`, is the same pattern.)

All three rules, checked against nudging:

```text
6. Backpropagation's rules against the numerical gradient (largest difference in each array)
   rule 1  dz2 = (probs - Y) / N          1.4e-11
   rule 2  dW2 = a1.T @ dz2               1.9e-11   equals the sum of 6 outer products: True
           dW2[1, 2] = sum over examples of a1[n, 1] * dz2[n, 2] = +0.007989   dW2[1, 2] = +0.007989
   rule 3  dz1 = da1 * (z1 > 0), then dW1 2.0e-11   (73% of hidden units were active)
```

## The gradient check: the practitioner's test

Whenever you write a backward pass by hand, compare it with the numerical gradient before you train. This is a **gradient check**. Compare with a **relative error**, the difference divided by the size of the numbers, because gradients can be tiny and an absolute difference of `1e-6` means nothing on its own.

```python
def relative_error(a, b):
    return np.abs(a - b).max() / max(np.abs(a).max() + np.abs(b).max(), 1e-12)
```

The example runs the check twice: on the correct backward pass, and on one with a classic bug, the ReLU mask left out.

```text
7. Gradient check: relative error per array   correct backward   ReLU mask forgotten
   W1                                              1.6e-11              2.6e-01
   b1                                              2.1e-11              1.7e-01
   W2                                              2.3e-11              2.3e-11
   b2                                              2.7e-11              2.7e-11
   training from loss 1.5496:  after 10 steps   correct 0.4582   buggy 0.5639
                                 after 300 steps  correct 0.0031   buggy 0.0032
```

A correct pass agrees to about `1e-11`. The buggy one has relative errors of 0.17 and 0.26, and only in `b1` and `W1`. That pattern locates the fault: `W2` and `b2` are fine, so the error lies after them on the way back, between `da1` and `dW1`.

Now look at the last two lines. With the bug, the loss still falls, and after 300 steps it ends within a hair of the correct run. Nothing in that curve says "bug". On six examples that this network can memorise, a roughly right gradient is good enough. On a real problem a wrong gradient usually means slower training and a worse model, by an amount you cannot see because you have nothing to compare it with. Watching the loss go down does not test a backward pass. The gradient check does.

As a guide for 64-bit numbers and a step near `1e-5`: a relative error below about `1e-7` is a pass, and above about `1e-4` is almost certainly a bug. In between, look for a kink.

## Common mistakes, and what changes at scale

*   **Forgetting that the loss is an average.** Leave out the `/ N` and every gradient is `N` times too large. Training may still work with a smaller learning rate, which hides the mistake until the batch size changes.
*   **Fixing shapes by trial and error.** If a transpose "makes it run", work out which sum it stands for. Two wrong arrangements can have the right shape when a layer happens to be square.
*   **Checking in 32-bit, or with a step that is too small.** The check then fails for correct code, and people stop trusting it.
*   **Checking with dropout or any other randomness switched on.** The two nudged passes must compute the same function.

When not to do any of this by hand: in real work, always. An autograd engine applies these same rules automatically and does not make arithmetic slips. Deriving a gradient yourself is for understanding, and for the rare new operation that a framework cannot differentiate for you or that needs a faster backward pass. Even then the gradient check is the test, and PyTorch includes one (`torch.autograd.gradcheck`).

At scale, the rules are identical and the engineering around them is not. A large model's backward pass runs through hundreds of layers, so the products of the chain rule can shrink towards zero or blow up; much of network design (residual connections, normalisation, careful initial weights, the gradient clipping of Lesson 41) exists to keep them in a workable range. Backpropagation must also keep the forward pass's intermediate arrays, our `cache`, until the backward pass has used them, which is a large share of the memory needed for training.

## Where this leads

Our explorer can now say where each line of a backward pass comes from: one rule, multiply the local slopes, applied to a softmax, a matrix and a ReLU, and checked by nudging. What calculus has not explained is the loss itself. Why `-log` of a probability, and why should averaging it over examples be the right thing to minimise? That answer belongs to probability. Lesson 53 covers uncertainty, likelihood and estimation, and shows that the losses we have been using are not arbitrary choices.

---

*"In the fog you cannot see the valley, but the ground under your boots always tells you which way is down."*

**End of Lesson 52**

---
