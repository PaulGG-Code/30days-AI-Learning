
# Lesson 57: Debugging neural networks: finding out why it will not learn

## The stove that will not light

On a cold morning our explorer's stove will not light. There is no error message. A beginner shakes it, swaps parts at random and hopes. An old hand works down a short list in a fixed order, cheapest check first: is there fuel, is the valve open, is the jet blocked. Each check either finds the fault or rules out a whole class of faults.

A neural network that will not learn is that stove. Ordinary programs fail loudly: they stop with a message that names a line. A network with a bug usually runs to the end and prints a loss. The loss is just a little worse than it should be, or does not move, and nothing says why. This lesson is the old hand's list. To learn to read it, we plant known bugs in a small network, one at a time, and look at what each check reports.

## Why networks fail quietly

Three properties make these bugs different from the ones you are used to.

*   **Almost everything is a legal computation.** Multiply the wrong two arrays and, if the shapes happen to fit, you get numbers. Lesson 55 showed a broadcast that turned five perfect predictions into a loss of 4 without a warning.
*   **Gradient descent hides mistakes.** It improves whatever you give it. A network with a wrong line in its backward pass often still learns, only worse. Exercise 3 has a bug that leaves accuracy at 0.99.
*   **There is no expected output to compare with.** Nobody knows in advance what loss a correct model should reach on a new problem, so "worse than it should be" is hard to see.

The answer to all three is the same: find the few places where you do know what the right number is, and check those.

## The worked example: three rings, seven versions of one network

The task is small on purpose. Points lie on three noisy rings in the plane, one class per ring, with positions in millimetres, so the raw coordinates are numbers in the hundreds. The network has 2 inputs, two hidden layers of 32 units with ReLU, and 3 outputs. It is written in numpy with a hand-made backward pass, like Lesson 35's.

`diagnose_planted_bugs.py` trains it once correctly and six more times with one thing wrong each time. Two of the faults live in the data pipeline and not in the network:

```python
    x_train = raw_train if bug == "inputs not scaled" else (raw_train - mean) / std
    x_val = raw_val if bug == "inputs not scaled" else (raw_val - mean) / std
    labels = rng.permutation(y_train) if bug == "labels shuffled" else y_train
    if bug == "too little data":                     # not a bug in the code at all
        x_train, labels = x_train[:15], labels[:15]
    if bug == "lr too high":
        lr = 30.0
```

Two more are in the model. "No nonlinearity" leaves out the ReLU, and "gradient bug" forgets one line of the backward pass:

```python
    d2 = d3 @ p["W3"].T
    if bug not in ("no nonlinearity", "gradient bug"):
        d2 = d2 * (h2 > 0)             # "gradient bug": this line is forgotten
```

Every version gets the same set of checks. Here is the whole result; the sections below take the columns one at a time, in the order you should run them.

```text
                     loss at     grad    tiny   final  train    val   update/   dead
planted bug            start    check   batch    loss    acc    acc    weight  units
none (healthy)         1.097    3e-06   0.001   0.020   0.99   0.99     7e-03     0%
labels shuffled        1.098    8e-07   0.118   1.077   0.41   0.35     1e-02     6%
no nonlinearity        1.105    3e-08   0.863   1.098   0.31   0.28     1e-01     0%
gradient bug           1.097    1e+00   0.001     nan   0.33   0.33     8e-03   nan%
lr too high            1.097    3e-06   9.927   9.198   0.33   0.33     5e+05    91%
inputs not scaled     16.524    1e-09   1.040   1.098   0.33   0.33     3e+03    86%
too little data        1.088    3e-06   0.001   0.002   1.00   0.63     7e-03     3%
```

Notice first what the accuracy columns alone would tell you. Five of the six faulty versions end at or near 0.33 on held-out data, the score of guessing among three classes. Five different faults, one symptom. The other columns are what tell them apart.

## Check 1: start small, and know the loss at the start

Before anything else, make the problem small: a small model, a small sample of the data, a fixed random seed, no extras such as dropout. A run that takes two seconds can be repeated fifty times in the time a full run takes once, and every check below needs repeats.

Then look at the loss before the first update. This is one of the few numbers you can predict. A network that knows nothing yet should give every class about the same probability, and the cross-entropy loss is then `-log(1 / number_of_classes) = log(number_of_classes)`. For three classes that is `log(3) = 1.099`. For Lesson 55's ten digits it was 2.303. For a language model with a vocabulary of 50,000 tokens it would be about 10.8.

Six versions start within about 0.01 of 1.099. The version with unscaled inputs starts at 16.5. Coordinates in the hundreds, pushed through the first layer, produce huge scores, and the network is confidently wrong before it has learned anything. One number, read before training began, and the fault is narrowed to the inputs or the output layer. (Our network initialises its last layer near zero for exactly this reason: so that the starting loss is `log(3)` when everything is right. If your last layer starts larger, expect a somewhat higher but still modest number.)

## Check 2: the gradient check

Lesson 35 introduced the **gradient check**: nudge one weight up and down by a tiny amount, see how much the loss changes, and compare that with what the backward pass claims. The comparison is a relative error, the difference divided by the sizes:

```python
            numeric, analytic = (up - down) / (2 * eps), grads[name][i, j]
            errors.append(abs(numeric - analytic) / (abs(numeric) + abs(analytic) + 1e-12))
```

A correct backward pass gives tiny errors (ours are between 1e-09 and 3e-06; the kink of the ReLU at zero keeps them from being smaller). A wrong one gives errors near 1. Only one version fails, and the check also says where:

```text
The gradient check, layer by layer, for the version that failed it:
   none (healthy)   W1 2e-08   W2 3e-06   W3 6e-10
   gradient bug     W1 1e+00   W2 1e+00   W3 6e-10
```

The backward pass runs from the output to the input. `W3` is right, and `W2` and `W1` are wrong, so the mistake is between them: in the step from layer 3 back to layer 2. That is where the forgotten line is.

Look at what else that version did. It passed the next check, memorising a tiny batch with a wrong gradient. Then on the full data its loss became `nan`. No other check would have pointed at the backward pass.

When is this check not needed? When a framework's autograd writes the backward pass for you, as in Lesson 55. It is for code where you wrote the derivative yourself. Note also that the unscaled-inputs version passes it with the best score in the table. The check proves that the backward pass matches the forward pass. It says nothing about whether the forward pass is being fed sensible numbers.

## Check 3: overfit one tiny batch

Take a dozen examples and train on only those, for many steps. A working network with a working optimiser must be able to memorise twelve examples and drive the loss to nearly zero. If it cannot learn twelve examples it will not learn twelve thousand, and now the failure reproduces in a fraction of a second.

The healthy network reaches 0.001. Three versions fail in three different ways. Without the nonlinearity the loss stops at 0.863: without a nonlinearity between them, stacked layers multiply out to a single matrix, so the model can only draw straight boundaries, and no straight boundary separates rings. With the learning rate at 30 the loss ends at 9.9, far above where it started, which is the signature of steps so large they throw the weights away. With unscaled inputs it stays at 1.04.

The interesting row is "labels shuffled", which passes: 0.118, on its way to zero. The network happily memorises twelve points with meaningless labels. So this check clears the model and the optimiser, and tells you nothing about the data. Turn off dropout and other regularisation while you run it, since their job is to prevent memorising.

## Check 4: look at the data and the labels

If the model can memorise a tiny batch but the full training loss will not fall, suspect what you are feeding it. The shuffled-labels version shows the pattern: every check on the model passes, and the final training loss is 1.077, barely below `log(3)`. Its labels were shuffled relative to its inputs, which happens in real projects when inputs and labels are sorted, filtered or shuffled separately. There is nothing to learn, and the network correctly learns nothing.

No statistic finds this for you. Print a handful of examples exactly as they enter the model, after all preprocessing, with their labels beside them, and look. Check the range of the inputs, the count of each class, and that example number 17's label is the label of example number 17. In many practitioners' experience more failures are found here than anywhere in the model.

## Check 5: watch the updates and the units during training

Two cheap measurements are worth recording at every step.

The **update-to-weight ratio** is the size of one update divided by the size of the weights it is applied to:

```python
        ratios.append(lr * np.linalg.norm(grads["W2"]) / np.linalg.norm(p["W2"]))
```

It answers "by what fraction does this layer change per step?", and it combines the two things you would otherwise watch separately, the gradient's size and the learning rate. A commonly quoted rule of thumb is that something near one part in a thousand is healthy. Our healthy run peaks at 7e-03. With the learning rate at 30 it is 5e+05: a single step replaces the weights with something hundreds of thousands of times larger. With unscaled inputs it is 3e+03, because huge inputs make huge gradients. A learning rate that is far too low shows the opposite, a ratio near one in a million and a loss that creeps (exercise 4). If the ratio differs wildly between layers, that is Lesson 56's vanishing or exploding gradient.

A **dead unit** is a ReLU unit whose output is zero for every example. Its gradient is zero as well, so it can never recover:

```python
    dead = float(np.mean([(h <= 0).all(axis=0).mean() for h in hidden]))
```

The healthy run has none. After one oversized step, 91% of the units in the high-learning-rate run are dead, and 86% with unscaled inputs. Those networks did not merely have a bad start. Most of their units can no longer learn, and lowering the learning rate afterwards will not bring them back. A few dead units are normal; a large share is a fault.

## Check 6: the gap between training and validation

The last row passes every check on the model and reaches a training accuracy of 1.00. Its validation accuracy is 0.63. Nothing in the code is wrong: it was given fifteen training examples and memorised them. This is overfitting (Lesson 36), and the remedy is more data, a smaller model or regularisation, not debugging.

The gap is the last thing to look at because it only means something once the training loss is falling. Keep the two cases apart: a model that cannot fit its training data has a bug or is too small; a model that fits its training data and fails on new data has a generalisation problem.

## The procedure, in order

The example file ends by walking each version through the checks in order and naming the first one it fails:

```python
def first_failed_check(r):
    """Walk the checks in the order the lesson recommends; name the first that fails."""
    if abs(r["start"] - np.log(N_CLASSES)) > 0.1:
        return "loss at start is not log(3): look at the inputs and the output layer"
    if max(r["check"].values()) > 1e-3:
        return "gradient check: the backward pass does not match the forward pass"
    if not r["tiny"] < 0.2:
        return "cannot memorise 12 examples: model or optimiser is broken"
    if not r["loss"] < 0.5:
        return "memorises 12 examples but not the full set: look at the data and labels"
    if r["train"] - r["val"] > 0.1:
        return "fits training data, fails on new data: overfitting, not a bug"
    return "every check passes"
```

```text
The first check each version fails, taking the checks in order:
   none (healthy)     every check passes
   labels shuffled    memorises 12 examples but not the full set: look at the data and labels
   no nonlinearity    cannot memorise 12 examples: model or optimiser is broken
   gradient bug       gradient check: the backward pass does not match the forward pass
   lr too high        cannot memorise 12 examples: model or optimiser is broken
   inputs not scaled  loss at start is not log(3): look at the inputs and the output layer
   too little data    fits training data, fails on new data: overfitting, not a bug
```

Each fault is stopped at a different point, and the two that stop at the same point are separated by the monitors of check 5. The order matters: each check assumes the earlier ones passed. A tiny-batch test means little if the gradients are wrong, and a validation gap means nothing if the training loss never fell. The thresholds (0.1, 1e-3, 0.2, 0.5) suit this toy problem and are not constants of nature.

## Common mistakes, and what changes at scale

*   **Changing several things at once.** If you lower the learning rate, add a layer and fix the scaling together and it works, you do not know which one mattered, or whether one of them is hiding a bug that remains. One change, one run.
*   **Tuning hyperparameters to fix a bug.** No learning rate rescues shuffled labels. If the tiny-batch test fails, stop tuning and start checking.
*   **Trusting a falling loss.** The version in exercise 3 has a wrong gradient and still reaches 0.99 accuracy. "It learns" is weaker evidence than "the gradient check passes".
*   **Debugging at full size.** Every check here ran in about a second because the problem was small. Shrink first.

You know the procedure is working when a fault you plant on purpose is caught by the check you expected. That is worth doing once in any new codebase: break something deliberately and see whether your checks notice.

What we did by hand is routine at any scale, with adjustments. Large projects rarely run gradient checks on whole models, because autograd is trusted; they run them on new hand-written operations. The loss-at-start test and the overfit-one-batch test are run as they are, as a smoke test before an expensive job. Update ratios, gradient norms and activation statistics are logged per layer and watched as charts, which is the subject of the next lesson. And the cost of skipping the checks grows: a bug that costs two seconds here costs days of machine time there.

## Where this leads

Our explorer can now tell a broken network from a merely unlucky one, and has an order in which to look. Once a network works, a new question arrives: is this version better than that one? Lesson 58 is about answering it honestly: seeds, the spread between identical runs, changing one thing at a time, and keeping a record of every run.

---

*"When the stove will not light, the beginner changes everything; the old hand changes one thing and watches the flame."*

**End of Lesson 57**

---
