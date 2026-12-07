
# Lesson 56: Why deep networks train: initialisation, normalisation and residual connections

## A message passed down a long line

Our explorer's party crosses a plain in single file, thirty-two people long, and passes a message from the front to the back by whispering. If each person speaks a little more quietly than they heard, the last one hears nothing. If each speaks a little louder, the last one is deafened. The message survives only if every person repeats it at the volume they received it, or if someone runs a rope down the line that carries it past them all.

A deep network has the same problem twice. Activations are passed forward through every layer, and gradients are passed backward through every layer. Lesson 55 ended with a warning: stack thirty layers and the training loop runs without complaint while nothing is learned. This lesson measures why, and then measures the three inventions that fixed it: scaled initialisation, normalisation, and residual connections. Lesson 40 put all three into a transformer block without much comment. Here is the comment.

## The experiment: 32 layers, measured

One network is carried through the lesson: 32 layers, each 64 units wide, looking at the 8 by 8 digits (64 inputs, scaled as in Lesson 36). Every layer has one weight matrix `W` and computes the same small piece, which we call the **branch**: `branch(u) = relu(u) @ W`. What changes from one design to the next is only the wiring around the branch:

| Design | One layer computes |
|---|---|
| plain | `h = branch(h)` |
| norm | `h = branch(norm(h))` |
| residual | `h = h + branch(h)` |
| pre-norm | `h = h + branch(norm(h))` |
| post-norm | `h = norm(h + branch(h))` |

The first file, `signal_through_deep_layers.py`, trains nothing. It runs one forward and one backward pass on 256 digits and reports two things per layer. The **activation scale** is the typical size of the numbers a layer puts out, measured as the root mean square (square them, average, take the square root). The **gradient scale** is the typical size of the gradient of the loss with respect to that layer's output, which is the learning signal the layer receives. We print the gradient scale relative to the last layer, so 1.0 means "as much signal as layer 32 gets".

## Naive initialisation: vanishing and exploding

Start with the plain network and two starting scales for the weights that both look harmless: random numbers with standard deviation (std) 0.05, and with std 0.30.

```text
1. Plain network, two innocent-looking initialisations
                                 L1       L8      L16      L32   |       L1       L8      L16      L32
   plain, std 0.05          3.3e-01  3.4e-05  7.8e-10  2.3e-18   |  1.2e-17  7.3e-14  1.9e-09  1.0e+00
   plain, std 0.30          2.0e+00  5.7e+01  2.2e+03  1.9e+07   |  1.5e+07  3.6e+05  5.3e+03  1.0e+00
```

With std 0.05 the activations shrink from 0.33 after layer 1 to about 0.000000000000000002 after layer 32 (2 at the eighteenth decimal place). With std 0.30 they grow to 19 million. The gradients do the same in the other direction: layer 1 receives a learning signal 17 orders of magnitude weaker than layer 32, or 15 million times stronger. These are the **vanishing gradient** and **exploding gradient** problems. With the first, the early layers never move. With the second, the first update throws the weights so far that the loss becomes infinite.

The cause is plain multiplication. Each layer multiplies the scale of its input by some factor. For this layer the factor is about `std * sqrt(fan_in / 2)`, where **fan-in** is the number of inputs to each unit, here 64. That gives 0.28 for std 0.05 and 1.70 for std 0.30. Neither is far from 1. But 0.28 multiplied by itself 31 times is about 1e-17, and 1.70 multiplied by itself 31 times is about 1e7, which is what the table shows. The backward pass multiplies by the same matrices, transposed, so the gradient compounds in the same way. In a two-layer network (Lesson 35) nobody notices a factor of 0.28. Depth turns it into a wall.

## Scaled initialisation: keep the variance

If the factor is the problem, choose the weights so that the factor is 1.

Each output of the branch is a sum of `fan_in` terms, each a weight times a ReLU output. The mean square of such a sum is `fan_in` times the weights' variance (std squared) times the mean square of the ReLU outputs. ReLU sets the negative half of its inputs to zero, which halves the mean square. So

`mean square out = fan_in * std**2 * 0.5 * mean square in`

and the scale is preserved when `std**2 = 2 / fan_in`. This is the **variance-preserving** idea. For ReLU layers it is known as **He initialisation** (Kaiming He and colleagues, 2015). The earlier **Xavier initialisation** (Xavier Glorot and Yoshua Bengio, 2010) applied the same reasoning to activation functions that do not discard half the signal, which gives a variance of about `1 / fan_in`. The general rule is the durable part: pick the starting scale from the layer's width and its activation function so that a signal comes out about as large as it went in. It is why the `Linear` layer in Lesson 55 began with `np.sqrt(2.0 / n_in)`.

```text
2. Plain network, scaled initialisation: std = sqrt(2 / 64) = 0.177
                                 L1       L8      L16      L32   |       L1       L8      L16      L32
   plain, scaled init       1.2e+00  8.3e-01  4.7e-01  8.3e-01   |  1.2e+00  1.1e+00  1.2e+00  1.0e+00
   How sharp is the right value? Final activation scale for std = sqrt(gain / 64):
      gain 1.0: 1.3e-05
      gain 1.6: 2.3e-02
      gain 2.0: 8.3e-01
      gain 2.4: 1.5e+01
      gain 3.0: 5.4e+02
```

Activations and gradients now hold steady across all 32 layers. The second half of the output shows how narrow the target is: replace the 2 in the formula by 1.6 or 2.4 and the final scale is too small by a factor of 36 or too large by a factor of 18. And the guarantee holds only at the start. Training changes the weights, and nothing keeps the factor at 1 afterwards.

## Layer normalisation: reset the scale at every layer

The second invention stops relying on the weights being the right size. **Layer normalisation** takes the vector of activations for one example, subtracts its mean and divides by its standard deviation, so that whatever arrives, what leaves has mean 0 and standard deviation 1:

```python
def layer_norm(x):
    """Give each example's vector mean 0 and standard deviation 1."""
    centred = x - x.mean(axis=1, keepdims=True)
    std = np.sqrt((centred ** 2).mean(axis=1, keepdims=True)) + 1e-5
    return centred / std, std
```

(The version in real networks, introduced by Jimmy Ba, Jamie Kiros and Geoffrey Hinton in 2016, also multiplies by a learned gain and adds a learned bias. We leave those out.) Put it in front of every branch and feed it the two bad initialisations from before:

```text
3. Layer normalisation before every layer: the scale no longer compounds
                                 L1       L8      L16      L32   |       L1       L8      L16      L32
   norm, std 0.05           3.3e-01  2.9e-01  3.1e-01  2.7e-01   |  9.0e-01  8.2e-01  5.3e-01  1.0e+00
   norm, std 0.30           2.0e+00  1.7e+00  1.9e+00  1.6e+00   |  8.9e-01  8.0e-01  5.2e-01  1.0e+00
```

Weights six times larger give activations six times larger, once, at every layer alike. Nothing compounds, because each layer's input has been reset to the same size. The gradient columns are nearly identical for the two rows. And unlike initialisation, this keeps working during training, because it is part of the computation and not a property of the starting point.

## Residual connections: a rope down the line

The third invention changes what a layer is asked to do. A **residual connection** (or **skip connection**) adds the layer's input to its output: `h = h + branch(h)`. The layer no longer has to reproduce the signal. It only has to add a correction to it. The untouched copy of `h` is the rope down the line.

In the forward pass this is one line, and in the backward pass it is one line too:

```python
        if design in SKIP:
            out = h + out                             # the skip connection
```

```python
        g = g + back if design in SKIP else back      # the skip passes g on untouched
```

The second line is the important one. The gradient arriving at a layer is passed straight on to the layer before, plus whatever came back through the branch. Every layer is connected to the loss by a path that involves no weight matrix at all.

```text
4. Skip connections alone: alive with small weights, still explodes with large ones
                                 L1       L8      L16      L32   |       L1       L8      L16      L32
   residual, std 0.05       1.1e+00  1.5e+00  2.0e+00  4.0e+00   |  3.4e+00  2.7e+00  2.0e+00  1.0e+00
   residual, scaled init    1.6e+00  1.9e+01  3.2e+02  7.8e+04   |  5.4e+04  4.9e+03  2.8e+02  1.0e+00
```

With std 0.05, the plain network was dead: activations of 2e-18 and a gradient of 1e-17 at layer 1. The same weights with skip connections give activations between 1 and 4 and a gradient at layer 1 that is 3.4 times the one at layer 32. Vanishing is cured. Exploding is not. Each layer now adds to the signal, so with the "correct" scaled initialisation every layer roughly doubles the mean square and the scale reaches 78,000. Skip connections need small branches, or something to hold the scale. Residual networks were introduced for image recognition in 2015 (again by He and colleagues) and made networks of more than a hundred layers trainable.

## Residuals plus normalisation, and where the norm goes

Combine the two and there is a choice of where the normalisation sits. **Pre-norm** normalises the input of the branch and leaves the skip path alone: `h = h + branch(norm(h))`. **Post-norm** normalises after the addition: `h = norm(h + branch(h))`.

```text
5. Skip connections plus normalisation: every initialisation is alive
                                 L1       L8      L16      L32   |       L1       L8      L16      L32
   pre-norm, std 0.05       1.1e+00  1.4e+00  1.5e+00  1.9e+00   |  1.6e+00  1.4e+00  1.3e+00  1.0e+00
   pre-norm, scaled init    1.6e+00  3.2e+00  3.8e+00  5.6e+00   |  3.4e+00  2.0e+00  1.5e+00  1.0e+00
   pre-norm, std 0.30       2.3e+00  5.3e+00  6.3e+00  9.3e+00   |  3.9e+00  2.0e+00  1.5e+00  1.0e+00
   post-norm, std 0.05      1.0e+00  1.0e+00  1.0e+00  1.0e+00   |  8.8e-01  9.8e-01  9.4e-01  1.0e+00
   post-norm, scaled init   1.0e+00  1.0e+00  1.0e+00  1.0e+00   |  8.1e-01  9.0e-01  9.7e-01  1.0e+00
   post-norm, std 0.30      1.0e+00  1.0e+00  1.0e+00  1.0e+00   |  1.4e+00  1.6e+00  1.2e+00  1.0e+00
```

All six rows are healthy, including the std 0.30 that destroyed everything else. In pre-norm the stream grows slowly (each branch adds a contribution of fixed size, because its input was normalised), which is why a pre-norm network applies one last normalisation after the final layer. In post-norm the scale is exactly 1 by construction. On this table the two cannot be told apart. To separate them we have to train.

## A healthy scale is necessary, not sufficient

The second file, `which_designs_train.py`, trains each design for 60 steps of plain gradient descent and reports the loss on held-out digits. A network that has learned nothing scores `log(10) = 2.30`.

```text
1. The same recipe for every design: learning rate 0.03
   plain, std 0.05             2.30
   plain, scaled init          2.26
   norm, scaled init           2.22
   residual, std 0.05          0.48
   pre-norm, std 0.05          0.45
   post-norm, std 0.05         0.52

2. Change ONE thing about the recipe. Which wiring still learns?
                             lr 0.3   scaled init
   residual                  failed        failed
   pre-norm                    0.75          1.04
   post-norm                   2.75          1.81
```

Three findings, none of which the scale tables predicted.

**Scaled initialisation and normalisation did not make the plain network learn.** Their scales were perfect and their losses barely moved (2.26 and 2.22). Only the three designs with skip connections learned in 60 steps. The file's last table shows one measurable reason. It computes how alike the network's vectors are for different digits (cosine similarity, from Day 11: 1.00 means pointing the same way):

```text
                              input       L8      L16      L32
   plain, scaled init          0.49     0.78     0.87     0.99
   norm, scaled init           0.49     0.79     0.89     0.99
   residual, std 0.05          0.49     0.59     0.57     0.68
   pre-norm, std 0.05          0.49     0.57     0.54     0.55
   post-norm, std 0.05         0.49     0.58     0.55     0.64
   pre-norm, scaled init       0.49     0.75     0.70     0.72
   post-norm, scaled init      0.49     0.83     0.94     0.97
```

After 32 plain layers every digit produces almost the same vector (0.99). The signal has the right size and has lost its content: the network can no longer tell a 3 from a 7, so there is little to learn from. The skip connection keeps a copy of the input in the stream, and the vectors stay distinct.

**Skip connections alone are fragile.** With small weights and a gentle learning rate they do as well as anything. Raise the learning rate tenfold, or use the scaled initialisation, and the loss stops being a finite number.

**Pre-norm is the forgiving one.** It learned under both changes. Post-norm did worse than guessing at the higher learning rate (2.75) and learned slowly with the scaled initialisation (1.81). The similarity table hints at why: with scaled initialisation, post-norm's vectors collapse (0.97) almost like the plain network's. In post-norm the normalisation sits on the skip path, so every layer rescales what the skip carries. When the branch is as large as the skip, the sum has about twice the mean square and the normalisation divides it by about `sqrt(2)`. After 32 layers, the copy of the input has been divided by `sqrt(2)` 32 times and about one part in 100,000 is left (exercise 3 measures this). The rope has been cut into 32 pieces and retied. In pre-norm nothing touches the skip path. This agrees with published analyses of transformers, which found post-norm models more sensitive to the learning rate and more dependent on a warmup period.

## Why transformers are wired this way

Look again at the block from Lessons 40 and 41: layer norm, attention, add; layer norm, feed-forward, add; and one final layer norm before the output. That is pre-norm, twice per block, exactly the fifth row of our table with attention or a small feed-forward network as the branch. A transformer with a few dozen blocks has well over fifty branches in a row. Without the skip path its gradients and its content would not survive the trip; without normalisation its scale would depend on every weight matrix staying well behaved for the whole of training.

The original transformer of 2017 used post-norm. Most later language models moved the normalisation inside the branch, for the reason our small experiment shows: it trains under a wider range of settings.

## Common mistakes, and how to know it is working

*   **Copying a starting scale from somewhere else.** A std that worked for a width of 64 is wrong for a width of 1,024, and the right scale for ReLU is wrong for other activation functions. Compute it from the fan-in, or use the framework's initialiser for your layer type and check the result.
*   **Looking only at the loss.** A loss stuck at `log(number_of_classes)` does not say whether the signal vanished, exploded or lost its content. Print the activation scale and the gradient scale for every layer, once, before training. It takes one forward and one backward pass.
*   **Normalising the skip path by accident**, or forgetting the final normalisation of a pre-norm network. Both are one-line differences that run without error.
*   **Assuming a healthy scale means a healthy network.** Our plain network with scaled initialisation had flat activations and flat gradients, and learned nothing.

It is working when the per-layer scales at initialisation are within an order of magnitude or two of each other from first layer to last, when they stay that way after some hundreds of steps, and when the loss leaves its starting value within the first few dozen steps.

You do not need any of this machinery for a network of two or three layers: Lesson 35's network trained with a simple starting scale and no normalisation. Adding normalisation and skip connections to a shallow model costs computation and buys little.

## What the toy leaves out

Our branch is one matrix; a transformer's branches are attention and a two-layer feed-forward network. Our layer norm has no learned gain or bias, and large models also use cheaper variants of normalisation. Image networks often use **batch normalisation**, which normalises each unit across the examples in a batch instead of across the units of one example. Published recipes for deep transformers also shrink the starting weights of each branch as the depth grows (exercise 4 tries this), and begin training with a small learning rate that is raised gradually, the warmup of Lesson 41. And sixty steps on 1,400 digits is a test of whether a design starts learning, not of how good it becomes. What carries over to the largest models is the reasoning, and the habit of measuring per-layer scales before blaming anything else.

## Where this leads

Our explorer can now explain every line of a transformer block that exists only to keep the signal alive. Today's failures were easy to find because we planted them and knew where to look. Lesson 57 is about the other case: a network that will not learn and gives no hint why. It builds a procedure for finding out, and plants five realistic bugs to practise on.

---

*"A message that must cross thirty-two hands needs either thirty-two careful hands or one rope; carry both."*

**End of Lesson 56**

---
