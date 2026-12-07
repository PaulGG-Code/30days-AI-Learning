
# Lesson 36: Training well: optimisers, regularisation and knowing when to stop

## From a Network That Works to a Network That Works Well

In Lesson 35 our explorer built a network by hand and watched its loss fall. It was a first ascent on a calm day: a clean dataset, a learning rate that happened to suit it, and thirty quiet epochs. Real training is rarely that polite. The loss refuses to move, or it moves for the training data and not for anything else, and the explorer has to work out which of a dozen dials to turn.

This lesson is about those dials. We keep the same network (64 inputs, one hidden ReLU layer, 10 outputs, written in numpy) and the same digits, and add the tools every practitioner reaches for: input scaling, a sensible learning rate, the momentum and Adam optimisers, a learning-rate schedule, and three defences against memorising, namely early stopping, weight decay and dropout. Every claim below is tied to a number that today's example prints, so you can check each one yourself.

There are two separate jobs. The first is **optimisation**: getting the training loss to go down at all, and quickly. The second is **generalisation**: making sure that what the network learned also holds for data it has not seen. Different tools serve each job, and mixing them up is the most common mistake in this lesson.

## Three sets of data, three purposes

Day 25 introduced the idea of a validation set. Today we lean on it constantly, so the example splits the 1,797 digits three ways:

```text
train 1149, validation 288, test 360 images; raw pixel values run from 0 to 16
```

The **training set** is what gradient descent sees. The **validation set** is what *we* look at to make decisions: which learning rate, which optimiser, when to stop. The **test set** stays closed until the very end and is opened once.

Each experiment is one call to a single `train()` function with different switches, and each is summarised by three numbers: training loss, validation loss and validation accuracy.

## Scale the inputs first

The raw pixels run from 0 to 16. Lesson 35 divided them by 16 without much comment. Here is what happens if you skip that step and change nothing else:

```text
1. Input scaling (SGD, learning rate 0.1, 15 epochs)
   raw pixels 0..16 : train loss 1.702   val loss 1.771   val accuracy 0.410
   scaled to 0..1   : train loss 0.136   val loss 0.198   val accuracy 0.955
```

Same network, same learning rate, same data: 41% against 95.5%. The reason is in the backward pass. The first layer's gradient is `X.T @ dz1`, so inputs 16 times larger produce gradients 16 times larger, and the initial weighted sums are 16 times larger as well. The learning rate that was comfortable becomes far too big, and training thrashes about instead of settling.

When every feature shares one scale, as pixels do, a smaller learning rate can make up for it. When features have very different scales (Day 25's wine measurements ran from below 2 to above 1,500), no single learning rate suits them all, and scaling stops being optional. The habit to build: bring inputs to a small, similar range, such as 0 to 1 or mean 0 and standard deviation 1, before training any network, and compute the scaling numbers from the training set only.

## The learning rate matters most

If you can tune only one thing, tune the learning rate. The example tries four values, each ten times the last:

```text
2. Learning rate (SGD on scaled inputs, 15 epochs)
   lr 0.001 : train loss 2.161   val loss 2.156   val accuracy 0.267
   lr 0.01  : train loss 1.183   val loss 1.181   val accuracy 0.792
   lr 0.1   : train loss 0.136   val loss 0.198   val accuracy 0.955
   lr 1.0   : train loss 0.030   val loss 0.155   val accuracy 0.958
```

At 0.001 the network has barely left its starting loss of 2.30 after 15 epochs. Nothing is broken; it is simply walking downhill in tiny steps. Each tenfold increase helps, until it does not: Lesson 35 showed that 3.0 destroys this network within a few epochs. The useful range is wide but it has a cliff at the top.

This is why the standard advice is to search learning rates on a **logarithmic** grid (0.001, 0.01, 0.1, 1), not a linear one. Find the largest value that trains stably, then step back a little from the edge.

## Better steps: momentum and Adam

Plain gradient descent, usually called **SGD** (stochastic gradient descent, "stochastic" because each mini-batch is a random sample), uses only the current batch's gradient. That gradient is noisy, and a step that follows noise wastes effort. Two widely used improvements change the step, not the gradient.

**Momentum** keeps a running **velocity**: a decaying sum of past gradients. Directions that successive batches agree on build up speed; directions where they disagree cancel out.

**Adam** keeps two running averages per parameter: one of the gradient (like momentum) and one of the *squared* gradient. It divides the first by the square root of the second, so every parameter gets its own step size: parameters with consistently small gradients take relatively larger steps, and those with large gradients take smaller ones.

```python
                if optimiser == "sgd":         # plain step downhill
                    params[k] -= lr_now * grads[k]
                elif optimiser == "momentum":  # keep a velocity: past gradients still push
                    m[k] = 0.9 * m[k] + grads[k]
                    params[k] -= lr_now * m[k]
                elif optimiser == "adam":      # momentum + a separate step size per parameter
                    m[k] = 0.9 * m[k] + 0.1 * grads[k]
                    v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                    m_hat = m[k] / (1 - 0.9 ** step)       # correct the averages' slow start
                    v_hat = v[k] / (1 - 0.999 ** step)
                    params[k] -= lr_now * m_hat / (np.sqrt(v_hat) + 1e-8)
```

The two `_hat` lines are a small correction: the averages start at zero, so early on they underestimate, and dividing by `1 - 0.9 ** step` undoes that. Now the same network with all three, at the same learning rate of 0.01, the value that was too small for plain SGD:

```text
3. Optimisers, all with the SAME learning rate 0.01
   sgd      : train loss after epoch 1: 2.201, epoch 5: 1.904, epoch 15: 1.183   val accuracy 0.792
   momentum : train loss after epoch 1: 1.764, epoch 5: 0.387, epoch 15: 0.133   val accuracy 0.955
   adam     : train loss after epoch 1: 0.563, epoch 5: 0.101, epoch 15: 0.017   val accuracy 0.962
```

Two things to notice. First, momentum at 0.01 ends almost exactly where plain SGD ended at 0.1 (training loss 0.133 against 0.136, validation accuracy 0.955 in both). That is no accident: with a decay of 0.9, a gradient that keeps pointing the same way is eventually counted about ten times, so momentum behaves like a learning rate ten times larger in the directions that are consistent. Second, Adam is fastest here, but the comparison flatters it: plain SGD with a well-chosen rate of 1.0 reached 0.958. Adam's real advantage is that it works acceptably over a wide range of learning rates with little tuning, which is why it is the usual first choice. It is not a guarantee of a better final model.

## A schedule: big steps first, small steps last

A large learning rate makes fast progress but cannot settle: near the bottom of the valley each step overshoots a little. A **learning-rate schedule** changes the rate during training, large at the start and small at the end. The example uses **cosine decay**, which slides the rate smoothly from its starting value to nearly zero:

```python
        lr_now = lr * 0.5 * (1 + np.cos(np.pi * epoch / epochs)) if cosine else lr
```

```text
4. A schedule: SGD starting at lr 1.0, constant vs cosine decay
   constant : train loss 0.030   val loss 0.155   val accuracy 0.958   val loss over the last 5 epochs: 0.126 to 0.166
   cosine   : train loss 0.024   val loss 0.130   val accuracy 0.969   val loss over the last 5 epochs: 0.128 to 0.131
```

With a constant rate the validation loss is still bouncing between 0.126 and 0.166 in the last five epochs; which value you end on is luck. With the schedule it settles into a narrow band, 0.128 to 0.131. The gain in accuracy is small (three validation images); the gain in steadiness is the point.

## Reading the curves: underfitting and overfitting

So far the training set was large and clean, and training loss and validation loss moved together. To see the second job, generalisation, the example makes life harder in a realistic way: only 400 training images, and about one label in six is wrong. Mislabelled data is common in practice, and a flexible network can memorise wrong labels just as easily as right ones.

Trained for 60 epochs with Adam and no protection:

```text
   Without regularisation the validation loss was lowest at epoch 11 (0.408) and then rose to 0.803,
   while the training loss kept falling to 0.049: the network was memorising.
```

This is the picture to learn (the example plots it). Compare the two curves and ask two questions:

- **Are both losses high?** That is **underfitting**: the model has not captured the pattern even on the data it studied. The run with learning rate 0.001 above is an example (2.161 and 2.156). The cure is on the optimisation side: train longer, raise the learning rate, use a better optimiser, or use a larger model. Regularisation would only make it worse.
- **Is training loss low while validation loss is clearly higher, or rising?** That is **overfitting**: the model is learning details of the training set that do not carry over. Here the gap is 0.049 against 0.803. The cure is on the generalisation side: stop earlier, regularise, or get more (and cleaner) data.

A training loss of 0.049 on data where 17% of the labels are wrong is itself a warning. A model that had learned only the true pattern could not fit the wrong labels, so its training loss would stay well above zero.

## Three ways to stop memorising

**Early stopping.** The simplest cure: watch the validation loss, keep a copy of the weights whenever it reaches a new low, and stop when it has not improved for a set number of epochs (the **patience**).

```python
        if val_loss < best_val:                # remember the best weights seen so far
            best_val, run["best_epoch"] = val_loss, epoch + 1
            run["best_params"] = {k: p.copy() for k, p in params.items()}
        if patience and epoch + 1 - run["best_epoch"] >= patience:
            break                              # early stopping: no improvement for `patience` epochs
```

**Weight decay (L2 regularisation).** Memorising individual examples tends to need large weights. Weight decay adds a small pull towards zero to every weight's gradient, `weight_decay * W`, so a weight only grows if the data keeps insisting on it. It is the gradient of an extra penalty on the loss proportional to the sum of squared weights, which is where the name L2 comes from.

```python
    return {"W1": X.T @ dz1 + weight_decay * params["W1"], "b1": dz1.sum(axis=0),
            "W2": a1.T @ dz2 + weight_decay * params["W2"], "b2": dz2.sum(axis=0)}
```

**Dropout.** During training, switch off each hidden neuron at random with some probability (here 0.5), choosing afresh for every batch. No neuron can rely on a particular partner being present, so the network is pushed to spread what it knows across many neurons.

```python
    if dropout > 0:
        # TRAINING ONLY: switch each hidden unit off with probability `dropout`, and
        # scale the survivors up so the layer's average output stays the same.
        mask = (rng.random(a1.shape) >= dropout) / (1 - dropout)
        a1 = a1 * mask
```

Dropout is the first thing we have met that behaves **differently in training and in evaluation**. When measuring loss or making real predictions, nothing is dropped: every neuron is on. The division by `1 - dropout` during training keeps the average size of the layer's output the same in both modes, so the next layer sees consistent numbers. Forgetting to switch dropout off at evaluation time is a classic bug; frameworks have an explicit "train mode" and "eval mode" for exactly this reason.

The results on the small noisy set:

```text
   setting                 epochs  train loss  val loss  val acc
   no regularisation           60       0.049     0.803    0.816
   early stopping              19       0.559     0.408    0.906
   weight decay 0.01           60       0.668     0.513    0.892
   dropout 0.5                 60       0.248     0.412    0.896
   dropout + weight decay      60       0.734     0.526    0.924
```

Every cure lifts validation accuracy from 0.816 to about 0.9, and every one does it while *raising* the training loss. That trade is the essence of regularisation: fit the training data less perfectly in exchange for fitting new data better. Do not read much into the ordering among the four cures: on 288 validation images, the gap between 0.892 and 0.924 is nine images. The gap between any of them and none is the solid result.

Finally, the validation set picks a setting and the test set is opened once:

```text
6. Chosen on validation accuracy: dropout + weight decay
   test accuracy of that model:        0.911
   (for comparison, no regularisation: 0.792)
```

## Mistakes and limits

- **Regularising an underfitting model.** If both losses are high, dropout and weight decay make things worse. Get the training loss down first, then worry about the gap.
- **Judging by training loss alone.** In the table above, the run with the best training loss is the worst model.
- **Leaving dropout on when evaluating**, or comparing a training loss measured with dropout against a validation loss measured without it.
- **Tuning on the test set.** Every choice in this lesson was made on validation data. Had we chosen by test accuracy, the final number would no longer be an honest estimate.
- **Expecting early stopping to work with a tiny or unrepresentative validation set.** The "best epoch" is then mostly noise.

One caution about combining tools: with Adam, adding `weight_decay * W` to the gradient, as we did, is not quite the same as shrinking the weights directly, because Adam rescales the gradient. Frameworks offer a variant that applies the decay to the weights separately; it is worth knowing the two exist.

## Where this leads

Our explorer now has a routine for any training run: scale the inputs, search the learning rate on a log grid, start with Adam, add a schedule, and watch two curves instead of one. When the curves part, reach for early stopping first, because it costs nothing, and then for weight decay and dropout.

The network itself has not changed since Lesson 35: it still treats an image as 64 unrelated numbers. The next lesson fixes that, with layers designed to see.

---

*"A falling training loss tells you the network is learning something; only held-back data tells you whether it is the right thing."*

**End of Lesson 36**

---
