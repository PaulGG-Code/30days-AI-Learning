
# Lesson 87: Probing: reading what a network represents

## The instrument with the sealed case

Our explorer carries a barometer that has never been wrong about the weather. One evening, out of curiosity, they unscrew the back. Inside are springs and a small sealed drum, moving in ways the dial does not show. The dial reports one number. The mechanism plainly holds more than that.

A trained network is the same kind of object. Lesson 47 explained models from the **outside**: shuffle an input column, watch the score, and learn which inputs matter. This stage goes **inside**. The field is called **interpretability**: the study of what a trained network has learned and how it computes. It is a young research field, and much of what follows is method and caution, not settled fact. We start with the simplest tool it has, the **probe**, and we use it on a network small enough that we can check every conclusion against the truth.

## Activations are vectors, and properties may be directions

When a network processes one input, every layer produces a list of numbers. Those numbers are the layer's **activations**. A layer with 8 units produces 8 numbers per input, and Lesson 51 taught us to treat such a list as a **vector**: a point in a space with 8 axes, the layer's **activation space**. Feed in a thousand images and you get a thousand points in that space.

The question interpretability asks about those points is: what do they encode? Does the position of a point tell you which digit the image showed, or whether it was odd, or anything else a person would recognise?

A working guess runs through most of this stage. It is often called the **linear representation hypothesis**: a network tends to represent a property as a **direction** in activation space, so that how far a point lies along that direction tells you how strongly the property is present. Lesson 51 showed how to measure "how far along a direction" with a dot product. If the guess holds for a property, a single dot product can read it.

Treat this as a useful hypothesis and not a law. There is good published evidence for it in many cases, and published work has also found properties that are not stored this way. It earns its place because it is simple, testable, and right often enough to build tools on.

## The worked example: a network asked one question

The data is scikit-learn's 8 by 8 handwritten digits. We train a small network (65 inputs, hidden layers of 32, 16 and 8 units, one output) to answer a single yes/no question: **is this digit greater than 4?** It is never told which digit it is looking at.

We also add something of our own. Each image gets a 65th pixel, the **stamp**, inked on a random half of the images. The stamp has nothing to do with the digit, so the network has no reason to care about it.

That gives four properties we can look for inside the network, and for each we know in advance how it relates to the task:

*   **task**: greater than 4 or not. The network was trained on this.
*   **digit**: which of the ten digits. Never given as a label, but closely tied to the task.
*   **parity**: odd or even. Unrelated to the task.
*   **stamp**: was the corner mark added. Unrelated to everything.

The only change to the network of Lesson 35 is that the forward pass keeps every layer's activations instead of throwing them away:

```python
def forward(net, x):
    """Return the activations of every layer: [input, hidden 1, hidden 2, hidden 3, output]."""
    acts = [x]
    for i, (W, b) in enumerate(net):
        z = acts[-1] @ W + b
        acts.append(z if i == len(net) - 1 else np.maximum(z, 0))   # no ReLU on the output
    return acts
```

After training, the network answers its question correctly on 97.7% of held-out images.

## A linear probe

A **probe** is a small, simple model trained to predict a property from a layer's activations. The network is frozen: nothing in it changes. The probe sees only the activations of one layer, and labels for the property.

A **linear probe** is the simplest kind: a linear classifier, here the softmax regression you have written before. For each class it computes one weighted sum of the activations and picks the largest.

```python
def fit_probe(acts, labels, steps=150, lr=1.0, l2=1e-3):
    """Fit a linear classifier that predicts `labels` from `acts`. Returns a predict function and W."""
    mean, std = acts.mean(axis=0), acts.std(axis=0) + 1e-6
    a = (acts - mean) / std                              # standardise, so one step size suits every layer
    n_classes = labels.max() + 1
    W, b = np.zeros((a.shape[1], n_classes)), np.zeros(n_classes)
    onehot = np.eye(n_classes)[labels]
    for _ in range(steps):                               # plain gradient descent on cross-entropy
        scores = a @ W + b
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        g = (p - onehot) / len(a)
        W -= lr * (a.T @ g + l2 * W)
        b -= lr * g.sum(axis=0)
    return (lambda new: (((new - mean) / std) @ W + b).argmax(axis=1)), W / std[:, None]
```

We fit the probe on the activations of 1,200 training images and score it on 597 images it has not seen. Why keep the probe so weak? Because a probe is itself a model that learns. If we used a large network as the probe, it could work the property out for itself from almost any input, and its success would tell us about the probe. A linear probe can only succeed when the layer has already done the hard part and laid the property out along directions. So a linear probe's accuracy measures something specific: **the information is present in this layer, and it is linearly accessible.**

## Reading the table, layer by layer

Here is every property probed at every layer of the trained network. The last column is a control, explained in the next section.

```text
Probe accuracy on held-out images. Guessing would score: task 50%, digit 10%, parity 50%, stamp 50%.

TRAINED network
layer      width     task    digit   parity    stamp   random labels (train / held-out)
input         65    89.8%    96.1%    92.6%   100.0%       53.3% / 49.1%
hidden 1      32    96.6%    93.0%    93.0%    81.2%       52.1% / 49.4%
hidden 2      16    97.8%    85.3%    89.6%    61.5%       50.0% / 49.4%
hidden 3       8    97.5%    67.3%    84.1%    53.1%       50.2% / 49.4%
output         1    97.8%    24.8%    62.6%    46.9%       50.7% / 49.7%
```

Read down each column.

**Task.** From the raw pixels, a linear probe gets 89.8%. From hidden 1 it gets 96.6%, and from hidden 2 onwards about 98%. Each layer rearranges the points so that the answer is easier to read with a straight cut. This is the general pattern published probing studies report for trained classifiers: what the network is trained to output becomes more linearly accessible with depth.

**Stamp.** Perfectly readable at the input, of course: it is one of the inputs. Then it fades: 81.2%, 61.5%, 53.1%, and by the end it is at the level of guessing. The network was never rewarded for carrying the stamp forward, and the narrowing layers have no room for passengers.

**Digit.** Never a label, and yet readable at 93.0% from hidden 1 and 67.3% from hidden 3. It falls with depth, as the network keeps what it needs for "greater than 4" and lets the rest go.

**Parity.** Still 84.1% at hidden 3, in a network that was never asked about odd and even. Hold that thought.

Before concluding anything about what the network "learned", look at the first row. The input row is not a layer of the network at all. It is the raw image. A linear probe on raw pixels reads the digit at 96.1% and parity at 92.6%. So a high probe score in a hidden layer may say nothing about the network: the information was in the input, and the layer simply has not destroyed it yet.

## Controls: what the probe does by itself

A probe score means little alone. Two controls tell us how much of it to credit to training.

### An untrained network

The example keeps a copy of the network with the same shape and its random starting weights, never trained, and probes it in exactly the same way.

```text
UNTRAINED network (same shape, random weights)
layer      width     task    digit   parity    stamp   random labels (train / held-out)
input         65    89.8%    96.1%    92.6%   100.0%       53.3% / 49.1%
hidden 1      32    77.9%    83.2%    86.3%    88.6%       52.3% / 50.6%
hidden 2      16    66.5%    59.0%    85.1%    78.2%       53.8% / 46.4%
hidden 3       8    65.7%    44.9%    73.2%    64.2%       51.8% / 49.2%
output         1    54.1%    23.6%    61.0%    63.7%       49.1% / 49.4%
```

A network that has learned nothing still lets a probe read the digit at 83.2% from its first hidden layer. Random weights scramble the input without erasing it, and the probe does the rest. So the honest reading of "digit: 93.0% at hidden 1" in the trained network is: about ten points better than random weights manage.

Now compare the two tables column by column, because the **difference** is what training did:

*   **Task**: at hidden 3, 97.5% trained against 65.7% untrained. Training built this.
*   **Stamp**: at hidden 3, 53.1% trained against 64.2% untrained. Training removed the stamp faster than random weights do.
*   **Digit**: at hidden 3, 67.3% trained against 44.9% untrained. In this run, training preserved digit identity better than chance weights. Be careful with this one. When we repeated the experiment with four other random starting points, the gap ranged from nothing to about fifteen points. A difference seen in one run of a small network is a hint, not a finding.

### Random labels

The second control gives every image a coin-flip label that means nothing, and trains the same probe to predict it. There is nothing to find, so any success is the probe fitting noise. On the 65 inputs it reaches 53.3% on the images it was trained on and 49.1% on held-out images.

Two lessons come out of that small gap. Always score a probe on held-out examples. And a probe's ability to memorise grows with the number of activations it reads and shrinks with the number of labelled examples, so in a large model, where a layer has thousands of activations and labelled examples are scarce, a probe can fit noise far better than ours can. A published refinement of this idea is the **control task**: design random labels that a probe could memorise, and report **selectivity**, the real task's accuracy minus the control's. High accuracy with low selectivity means the probe is doing the work. Exercise 3 builds one.

## A probe is a direction

For a yes/no property, the trained probe's weights are one vector with the same number of entries as the layer has units. That is a direction in activation space. Project each image's hidden-3 activations onto it and every image becomes a single number:

```python
_, W = fit_probe(acts_train[3], properties["task"][train])
direction = W[:, 1] - W[:, 0]                          # points from "no" towards "yes"
direction /= np.linalg.norm(direction)
projection = (acts_test[3] - acts_train[3].mean(axis=0)) @ direction
```

```text
Hidden 3 of the trained network, projected onto the probe's 'greater than 4' direction
(average over the held-out images of each digit):
  digit            0      1      2      3      4      5      6      7      8      9
  projection   -3.13  -2.08  -3.44  -2.64  -3.13   3.11   3.07   3.56   2.68   2.47
```

Digits 0 to 4 sit on one side, 5 to 9 on the other, with a wide gap between. For this property in this layer, the linear representation hypothesis holds, and we can see it. Lesson 90 will take a direction like this one and push on it.

## Readable is not the same as used

Here is the limit that matters most. A probe is an **observation**. It shows that information can be read from a layer. It cannot show that the network reads it.

The stamp makes the point with numbers. A probe reads it from hidden 1 with 81.2% accuracy. Does the network's answer depend on it? Test that directly: flip the stamp on every held-out image and see how many answers change.

```python
flipped = X[test].copy()
flipped[:, 64] = 1 - flipped[:, 64]
before = forward(trained, X[test])
after = forward(trained, flipped)
changed = ((before[-1][:, 0] > 0) != (after[-1][:, 0] > 0)).mean()
```

```text
The stamp is readable from hidden 1 with 81.2% accuracy.
Flipping the stamp on all 597 held-out images changes the network's answer on 1.8% of them.
```

Clearly present, and almost entirely unused. Had we reported "the network represents the stamp in hidden 1" and stopped, a reader would have assumed it mattered.

Parity teaches the second half of the limit. It is readable at 84.1% from hidden 3. But parity is a function of the digit, and the digit is partly readable there. A probe that can tell a 3 from an 8 can be taught to call one odd and the other even. The probe cannot distinguish "the network represents parity" from "the network represents something from which a probe can work parity out". The same holds for every property that can be computed from another.

So the careful statement of a probing result has three parts: this information is linearly readable at this layer, by this much more than from the input and from an untrained network, and whether the network uses it is a separate question. That separate question needs an **intervention**: change something inside and watch the output. Lesson 89 is about that.

## Common mistakes, when not to probe, and how to know it is working

*   **No baselines.** A probe score without the same probe on the input and on an untrained network cannot be interpreted. Guessing is the wrong comparison: the output row reads the digit at 24.8% against 10% for guessing, and exercise 2 shows why that is unremarkable.
*   **Scoring on the probe's own training examples.** The random-label column shows what that inflates.
*   **A probe that is too powerful.** The more a probe can learn by itself, the less its success says about the layer.
*   **Reading failure as absence.** A linear probe that fails shows the property is not linearly accessible. It may still be there in a form a straight cut cannot read.
*   **Ignoring tangled properties.** If your property is correlated with another in your data, the probe may be reading the other one.

Do not use a probe to claim how a model reaches its answers, and do not use one when you have no reliable labels for the property: a probe can only look for what you already thought to name.

A probing result is sound when it is measured on held-out data, clearly beats the input and untrained baselines, stays put when you change the random seed of the probe and of the network, and comes with a control that scores at chance.

## What changes at scale

The method carries over to large language models almost unchanged: run text through the model, record a layer's activations at chosen token positions, and fit a linear classifier. What changes is everything around it. There is no stamp pixel whose truth you control, so the labelled dataset becomes the hard part, and its hidden correlations become the main risk. Baselines are harder to build, so published work leans on control tasks, on randomly initialised copies of the model, and on comparing many layers. A layer has thousands of activations, so regularisation and held-out testing matter much more. And nobody can retrain the model five times to see whether a gap survives, as we did. The toy version in this lesson is not a small language model. Its value is that every claim could be checked.

## Where this leads

Our explorer has learned to read the instrument's insides, and to say exactly how much a reading is worth. But a probe finds only what we name in advance, and it reads whole layers, not parts. Lesson 88 asks what the parts are. The natural unit, a single neuron, turns out to be the wrong one, and the reason has a name: superposition.

---

*"Finding a thing inside the case tells you it is there; it does not tell you the needle ever listens to it."*

**End of Lesson 87**

---
