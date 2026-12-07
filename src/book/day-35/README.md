
# Lesson 35: A neural network from scratch, in numpy

## Leaving the Library Behind

On Day 6 our explorer watched the scribes of the neural city pass messages forward and send corrections back. On Day 25 they trained a model in a few lines, because scikit-learn did the hard part behind a single call to `fit`. Today the explorer walks into the workshop where `fit` is made, and builds one.

The plan is to write a complete neural network using nothing but numpy, a library that only knows how to do arithmetic on arrays of numbers. No layer objects, no optimiser, no automatic anything. By the end there will be a model that reads handwritten digits about as well as scikit-learn's own network, and every line that produced it will be on the page.

This is the "how do I generate a model?" lesson. The honest answer is that a trained model is just a handful of arrays of numbers, and training is a loop that nudges those numbers. Everything else is detail, and today is about the detail.

## What we are building

The data is `load_digits`: 1,797 images of handwritten digits, each 8 by 8 pixels, flattened into a row of 64 numbers. We scale the pixels to the range 0 to 1 and hold back 20% of the images as a test set, as Day 3 taught us.

The network is a **multi-layer perceptron** (MLP), the plain feedforward network of Day 6: 64 inputs, one hidden layer of 32 neurons with ReLU, and 10 outputs, one per digit. Its entire "knowledge" lives in four arrays:

| Array | Shape | Meaning |
|---|---|---|
| `W1` | (64, 32) | weight from every pixel to every hidden neuron |
| `b1` | (32,) | one bias per hidden neuron |
| `W2` | (32, 10) | weight from every hidden neuron to every output |
| `b2` | (10,) | one bias per output |

That is 64 × 32 + 32 + 32 × 10 + 10 = 2,410 numbers. Training means finding good values for them.

## Where the weights start

Before training, the weights have to be something. They cannot all be zero: every hidden neuron would then compute the same value, receive the same correction, and stay identical to its neighbours for ever. So we start with small random numbers.

```python
def init_params(n_in=64, n_hidden=32, n_out=10, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)),
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out)),
        "b2": np.zeros(n_out),
    }
```

How small matters. If the weights are too large the sums explode from layer to layer; too small and the signal fades to nothing. The scale used here, `sqrt(2 / number_of_inputs)`, is called **He initialisation** and is the usual choice with ReLU: it keeps the signal roughly the same size as it passes through a layer.

## The forward pass, with shapes

A forward pass turns a batch of `N` images into `N` rows of ten probabilities. Because we work on a whole batch at once, every line is a matrix operation, and the most useful habit you can build is to write the shape next to each line.

```python
def forward(params, X):
    """X has shape (N, 64). Returns probabilities (N, 10) and what backprop needs."""
    z1 = X @ params["W1"] + params["b1"]      # (N, 32) weighted sums of the hidden layer
    a1 = np.maximum(z1, 0)                    # (N, 32) ReLU: negative sums become 0
    z2 = a1 @ params["W2"] + params["b2"]     # (N, 10) one score per digit
    probs = softmax(z2)                       # (N, 10)
    return probs, (X, z1, a1)
```

`@` is matrix multiplication: `(N, 64) @ (64, 32)` gives `(N, 32)`. The inner sizes must match and they disappear; the outer sizes remain. Each of the 32 columns of `z1` is one hidden neuron's weighted sum, computed for all `N` images at once.

The last layer produces ten raw scores per image. **Softmax** turns scores into probabilities: take `exp` of every score (making them all positive), then divide each row by its sum (making it add up to 1). The function also returns `X`, `z1` and `a1`, because the backward pass will need them.

## The loss: one number that says how wrong we are

To improve, we need a single number to push down. For classification that number is the **cross-entropy loss**: look at the probability the network gave to the *correct* digit, take `-log` of it, and average over the batch.

```python
def cross_entropy(probs, Y):
    """Average of -log(probability given to the correct class). Y is one-hot."""
    correct_class_prob = (probs * Y).sum(axis=1)
    return -np.mean(np.log(correct_class_prob + 1e-12))
```

`Y` is the labels in **one-hot** form: a row of ten zeros with a single 1 in the position of the true digit. If the network gives the right digit a probability of 1.0 the loss for that image is 0; at 0.5 it is 0.69; at 0.01 it is 4.6. Confident mistakes are punished hard.

There is a useful sanity check here. A network that knows nothing should give each digit a probability of about 0.1, and `-log(0.1)` is 2.30. Our untrained network prints:

```text
Before training, the network guesses:
  loss 2.3183 (pure guessing among 10 classes would give 2.3026), test accuracy 0.131
```

If your starting loss is far from this value, something is wrong before training has even begun.

## Backpropagation, one array at a time

Now the heart of the lesson. We want, for every one of the 2,410 parameters, the **gradient**: how much the loss changes if we nudge that parameter up a little. Day 3 showed gradient descent for one parameter; with the gradients in hand it works the same way for all of them.

The tool is the **chain rule**: if the loss depends on `z2`, and `z2` depends on `W2`, then the effect of `W2` on the loss is the effect of `W2` on `z2` multiplied by the effect of `z2` on the loss. Backpropagation applies this rule backwards through the forward pass, one line at a time. We write `dz2` for "the gradient of the loss with respect to `z2`", an array with the same shape as `z2`, and likewise for the rest.

```python
def backward(params, probs, Y, cache):
    X, z1, a1 = cache
    N = X.shape[0]
    dz2 = (probs - Y) / N                     # (N, 10) softmax + cross-entropy, averaged over the batch
    dW2 = a1.T @ dz2                          # (32, N) @ (N, 10) -> (32, 10), same shape as W2
    db2 = dz2.sum(axis=0)                     # (10,)
    da1 = dz2 @ params["W2"].T                # (N, 10) @ (10, 32) -> (N, 32): blame passed back
    dz1 = da1 * (z1 > 0)                      # ReLU passes gradient only where it was active
    dW1 = X.T @ dz1                           # (64, N) @ (N, 32) -> (64, 32), same shape as W1
    db1 = dz1.sum(axis=0)                     # (32,)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
```

Line by line:

1. **`dz2 = (probs - Y) / N`.** Softmax followed by cross-entropy has a remarkably simple gradient: the predicted probabilities minus the one-hot truth. If the network said 0.7 for the right digit, that entry is -0.3 ("raise this score"); every wrong digit gets its own probability ("lower this score"). Dividing by `N` is there because the loss is an *average* over the batch.
2. **`dW2 = a1.T @ dz2`.** In `z2 = a1 @ W2 + b2`, the weight `W2[i, j]` connects hidden neuron `i` to output `j`. Its effect on the score is the activation `a1[n, i]`, so its gradient is `a1[n, i] * dz2[n, j]` added up over all images `n`. Doing that for every `i` and `j` at once is exactly `a1.T @ dz2`. Shapes confirm it: the result must be (32, 10) like `W2`, and this is the only way to multiply these two arrays that gives it.
3. **`db2 = dz2.sum(axis=0)`.** The bias is added to every row, so its gradient is the column sums.
4. **`da1 = dz2 @ W2.T`.** Now pass the blame back to the hidden layer. Hidden neuron `i` influenced all ten scores through row `i` of `W2`, so it collects blame from all ten.
5. **`dz1 = da1 * (z1 > 0)`.** ReLU either passed its input through unchanged (slope 1) or replaced it with zero (slope 0). So the gradient passes where `z1` was positive and is blocked elsewhere.
6. **`dW1` and `db1`** repeat steps 2 and 3 one layer down, with `X` playing the part of `a1`.

One rule ties it together: **a gradient always has the same shape as the thing it is the gradient of.** When unsure whether a transpose belongs somewhere, write down the shapes; usually only one arrangement fits.

## Trust, but verify: the gradient check

A wrong backward pass rarely crashes. It runs, the loss may even fall, and the model is quietly worse than it should be. So before training we test `backward` against a method that is slow but almost impossible to get wrong: nudge one weight up and down by a tiny `eps`, run the forward pass both times, and measure the slope directly. This is a **finite-difference** estimate.

```python
    original = params[name][index]
    params[name][index] = original + eps
    loss_plus = cross_entropy(forward(params, X_small)[0], Y_small)
    params[name][index] = original - eps
    loss_minus = cross_entropy(forward(params, X_small)[0], Y_small)
    params[name][index] = original            # put the weight back
    numeric = (loss_plus - loss_minus) / (2 * eps)
```

```text
Gradient check (backprop vs finite differences):
  W1[27, 3]: backprop +0.01310153   numeric +0.01310153
  b1[3]: backprop +0.01337414   numeric +0.01337414
  W2[5, 7]: backprop +0.00465794   numeric +0.00465794
  b2[7]: backprop +0.03746925   numeric +0.03746925
```

The two columns agree to eight decimal places, for one entry from each of the four arrays. Why not use finite differences for everything? Each estimate costs two forward passes *per parameter*: 4,820 passes for our tiny network, per update. Backpropagation gets all 2,410 gradients for roughly the price of one extra pass. That efficiency is the whole reason deep learning is practical.

## Mini-batch gradient descent: the training loop

With correct gradients, training is the Day 3 update applied to every array: `parameter = parameter - learning_rate * gradient`. The remaining question is how many images to look at before each update. All 1,437 gives an accurate gradient but only one update per pass through the data. One image gives many updates, each very noisy. The standard compromise is a **mini-batch**: a small random group, here 32 images. One pass through all the training data is an **epoch** (Day 6); with 1,437 images that is 45 updates.

```python
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X_train))  # shuffle: a new order every epoch
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            probs, cache = forward(params, X_train[batch])
            grads = backward(params, probs, Y_train[batch], cache)
            for name in params:                # the gradient descent step
                params[name] -= learning_rate * grads[name]
```

That is the entire learning algorithm: shuffle, take a batch, forward, backward, step.

```text
Training with learning rate 0.1:
  epoch  1   training loss 1.3800   test accuracy 0.733
  epoch  2   training loss 0.7504   test accuracy 0.833
  epoch  3   training loss 0.4941   test accuracy 0.886
  epoch 10   training loss 0.1662   test accuracy 0.950
  epoch 20   training loss 0.0990   test accuracy 0.969
  epoch 30   training loss 0.0753   test accuracy 0.967

From-scratch network: training accuracy 0.988, test accuracy 0.967
scikit-learn MLPClassifier: test accuracy 0.975 (it chose to stop after 73 epochs)
```

After 1,350 small updates the network reads 348 of the 360 unseen digits correctly. The loss falls quickly at first and then flattens, the typical shape of a healthy loss curve (the example plots it). The comparison line is scikit-learn's `MLPClassifier` with the same layer sizes, batch size and learning rate:

```python
sk_model = MLPClassifier(hidden_layer_sizes=(32,), solver="sgd", learning_rate_init=0.1,
                         batch_size=32, max_iter=200, random_state=0).fit(X_train, y_train)
```

It trained for longer and gets three more test digits right. The gap is small because it is the same algorithm; the library adds conveniences, not a different idea.

## Four mistakes everyone makes once

**Wrong shapes.** The lucky version is an error message complaining that two sizes do not match. The unlucky version is silent: numpy's broadcasting stretches arrays to make shapes fit, so subtracting labels of shape `(N,)` from predictions of shape `(N, 1)` quietly produces an `(N, N)` array. Write the expected shape beside every line and check a few with `print(array.shape)`.

**Forgetting to average over the batch.** Leave out the `/ N` and every gradient is `N` times too large. The gradient check exposes it immediately (backprop is exactly `N` times the numeric value). In training it behaves like a learning rate 32 times higher: with that single change our network's loss sits at 2.33 and its accuracy at 0.10.

**A learning rate that is too high.** The example trains the same network with a learning rate of 3.0:

```text
The same network with learning rate 3.0 (far too high):
  training loss per epoch: 2.18  2.32  2.33  2.32  2.33
  test accuracy 0.100; hidden units that output 0 for every training image: 32 of 32
```

The signature is a loss that jumps around, climbs, turns into `nan`, or, as here, freezes at the "pure guessing" value. In this case the huge steps pushed every hidden neuron so far negative that ReLU outputs zero for every image; no gradient flows through a neuron that is always off, so the network can never recover. If the loss is not falling in the first few epochs, try a learning rate ten times smaller before anything else.

**Not shuffling.** If batches arrive in the same order every epoch, and especially if the data is sorted by label, each update pulls the weights towards whatever class is passing by, undoing the last one. Our data was already shuffled by `train_test_split`, so the missing shuffle would do no harm here. But sort the training images by digit and train without shuffling, and the same network reaches only 0.89 test accuracy instead of 0.97.

## When not to do this

You should write a network by hand exactly once, to see that there is no magic in it. After that, use a framework. Deriving gradients by hand does not scale: every new layer type needs a new derivation, and every derivation is a chance for a silent bug. Real frameworks compute the backward pass for you (Lesson 38 builds a tiny version of that machinery), run on graphics processors, and have been tested by a very large number of users.

And remember Day 25: a neural network is not automatically the right model. On small tables of numbers, simpler models are often just as accurate, faster to train and easier to explain.

## Where this leads

Our explorer now holds a working network and knows what every number in it is for: four arrays, a forward pass, a loss, a backward pass, and a loop. Nothing in a large modern model contradicts this picture; there are simply more arrays, cleverer layers and much more data.

The next lesson keeps this network and asks how to train it *well*: better optimisers than plain gradient descent, ways to stop it memorising, and how to tell from the curves when to stop.

---

*"What I cannot build, I do not yet understand; today the explorer built it, one array at a time."*

**End of Lesson 35**

---
