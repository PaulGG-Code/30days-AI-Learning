
# Lesson 80: Smaller and cheaper: distillation and quantisation in practice

## Packing lighter

Before a long climb our explorer empties the pack onto the ground and asks two questions of every item. Could a lighter thing do the same job? And could this thing itself be made lighter? A good expedition does both: it swaps the heavy lantern for a small one that gives nearly the same light, and it trims what is left.

Lesson 79 made a fixed model run faster. This lesson makes the model itself cheaper, by the same two routes. **Distillation** trains a small model to do the job of a large one. **Quantisation** stores the numbers of a model, whatever its size, in fewer bits; lesson 42 introduced it, and here we take it as far as it is used in practice. Both are forms of **compression**, and both come with the same obligation: measure what was lost.

One worked example runs through the lesson: the 8 by 8 handwritten digits that ship with scikit-learn, 1,000 images for training and 797 held back for testing. There are two example files, `distillation_on_digits.py` and `quantisation_calibration_and_sensitivity.py`.

## Distillation: a small model that copies a large one

A small network trained on its own usually ends up worse than a large one. **Knowledge distillation** asks whether the small network, the **student**, does better if a trained large network, the **teacher**, shows it what to aim for. The idea was set out in a 2015 paper by Geoffrey Hinton, Oriol Vinyals and Jeff Dean.

Ordinary training gives the student a **hard label** for each example: this image is a 9, written as a one-hot list with a single 1. Distillation gives it the teacher's whole output distribution instead: a list of ten probabilities. These are called **soft targets**.

Our teacher is the kind of network lesson 35 built: 64 inputs, 64 hidden units, 10 outputs, trained in numpy.

```text
1. Teacher: 64 hidden units, 4,810 parameters
   accuracy on 1000 training images 1.000, on 797 test images 0.966
```

## What a soft target says that a label does not

A label says which answer is right. A soft target also says which wrong answers are nearly right, and that is information about how the classes relate to each other.

There is a practical obstacle. A well-trained teacher is confident, so its output is close to one-hot and the interesting small probabilities are almost invisible. The fix is the **temperature** of lesson 41: divide the logits by a number `T` before the softmax. A temperature above 1 flattens the distribution and brings the runners-up into view.

```text
2. One training image of a 9, as three kinds of target (columns = digits 0 to 9)
   true label (one-hot)   [0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
   teacher, T = 1         [0.   0.   0.   0.04 0.   0.   0.   0.   0.07 0.89]
   teacher, T = 4         [0.01 0.09 0.03 0.18 0.   0.07 0.01 0.   0.21 0.4 ]
   Average teacher output at T = 4 over all images of each digit: the two runners-up
     images of 1: 0.70 on 1, then 0.08 on 8 and 0.06 on 4
     images of 4: 0.83 on 4, then 0.04 on 6 and 0.04 on 1
     images of 9: 0.72 on 9, then 0.06 on 8 and 0.06 on 5
```

The label for this image carries one fact. The softened teacher output says: a 9, but one that could be taken for an 8 or a 3, a little like a 1, and nothing like a 4 or a 7. Every training image now teaches the student something about all ten classes, not one. That is why soft targets carry more information per example, and it suggests when they should help most: when examples are scarce.

## The distillation loss

The student is trained on a mixture of two losses:

```python
def distillation_loss(logits, onehot, soft, alpha, T):
    """(1 - alpha) * cross-entropy with the true labels          (ordinary softmax)
       + alpha * T*T * cross-entropy with the teacher's soft targets (both at temperature T)"""
    hard = -(onehot * np.log(softmax(logits) + 1e-12)).sum(axis=1).mean()
    soft_part = -(soft * np.log(softmax(logits, T) + 1e-12)).sum(axis=1).mean()
    return (1 - alpha) * hard + alpha * T * T * soft_part
```

The first part is the cross-entropy of lesson 35: `-log` of the probability the student gives the correct class. The second part is the same formula with the teacher's softened probabilities in place of the one-hot label, and with the student's logits softened by the same `T`. The number `alpha`, between 0 and 1, sets the mixture: 0 is ordinary training, 1 ignores the labels altogether.

Three details are worth knowing.

*   **Cross-entropy or KL divergence?** Descriptions of distillation often speak of minimising the **KL divergence** between teacher and student, a standard measure of how far one probability distribution is from another. It equals the cross-entropy above minus a term that depends only on the teacher. The student cannot change that term, so both give the same gradients.
*   **Why `T * T`?** Dividing logits by `T` shrinks the gradients of the soft part by about `T * T`. Multiplying by `T * T` restores them, so that changing the temperature does not silently change the balance between the two parts.
*   **Temperature is for training only.** Once trained, the student is used at temperature 1 like any other model.

In the training loop the gradient with respect to the logits is two short lines, and the example checks them against the loss numerically, the habit of lesson 35:

```python
        if labels is not None:                           # hard part: the usual "probabilities minus one-hot"
            grad += (1 - alpha) * (softmax(logits) - onehot)
        if soft is not None:                             # soft part: T*T from the loss, 1/T from logits / T
            grad += alpha * T * (softmax(logits, T) - soft)
```

```text
4. Gradient check on one logit: formula -0.003772, measured slope -0.003772
```

## Students, measured

The student has 10 hidden units instead of 64. It is trained five ways, each from three different random starting points, because a single run of a small network proves little.

```text
3. Students: 10 hidden units, 760 parameters (6.3 times fewer). Test accuracy over 3 starting points; T = 4, alpha = 0.9
                                        mean    lowest  highest   agrees with teacher
   trained on all 1000 training images
     A. labels only                     0.933   0.920   0.954          0.941
     B. labels + teacher (distilled)    0.952   0.937   0.962          0.958
     C. teacher only, no labels         0.952   0.940   0.962          0.958
   trained on only 100 training images
     D. labels only                     0.836   0.818   0.870          0.839
     E. labels + teacher (distilled)    0.896   0.885   0.906          0.903
   (teacher's own test accuracy: 0.966)
```

Read it honestly. With all 1,000 images, distillation lifts the student from 93.3% to 95.2%: about two points, and the ranges of the three runs overlap, so this is a modest gain, though it held up when we trained longer. It closes more than half of the gap to the teacher. With only 100 images the gain is six points, which fits the argument above: the fewer the examples, the more each one's extra information is worth.

Row C is the one to remember. That student never saw a true label, only the teacher's outputs, and it did as well as the student that had both. So a teacher can supply targets for inputs nobody has labelled. Someone with 100 labelled images and 900 unlabelled ones could run the teacher over all 1,000 and get row C's result instead of row D's.

The last column measures something accuracy does not: how often the student gives the same answer as the teacher, right or wrong. Distilled students agree with the teacher more. That cuts both ways. A student copies its teacher's mistakes along with its skill, and it will not normally surpass the teacher on the teacher's own task.

Some of the gain is also plain regularisation (lesson 5): soft targets stop a small network from pushing its outputs to extremes on the training set. Student A gets 97% of its own training images right and 93% of the test images, and training it longer widens that gap without raising the test score.

## Distilling language models

The same idea is applied to language models in two published forms, described here in general terms.

The first trains the student on text the teacher generated. Collect many prompts, let the teacher answer them, and train the student on those prompt and answer pairs with the ordinary next-token loss of lesson 41. This needs nothing from the teacher but its output text, and it is row C at scale: the teacher supplies targets where no human-written ones exist.

The second matches distributions. At every position the teacher's next-token probabilities are the soft target for the student's, using the loss above with thousands of classes instead of ten. This carries far more information per token, and it needs access to the teacher's probabilities, not only its text.

Either way the lessons of the digit example carry over. The student learns the teacher's behaviour only on the kinds of input it was shown, so the choice of prompts decides what is transferred (exercise 1). The student inherits the teacher's errors. And a student that agrees closely with a teacher is exactly what the draft model of lesson 79 needs to be. Whether you are permitted to train on another model's output is a contractual and legal question, separate from whether it works.

At scale the differences from our toy are size and care: the student is still a large network, the set of prompts is large and deliberately varied, and the result is judged with a full evaluation suite (lesson 44), not one accuracy.

## Quantisation: one scale per channel

Lesson 42 mapped each weight matrix onto 256 integers with a single scale. The first refinement is to stop using one scale for a whole matrix. Each output unit of a layer has its own column of weights (its own **channel**), and those columns differ in size:

```python
def quantise_weights(W, bits, per_channel=False):
    """Symmetric quantisation: integers from -levels to +levels, 0.0 stays exactly 0.
    per_channel=True gives every output unit (column of W) its own scale."""
    levels = 2 ** (bits - 1) - 1                                  # 127 for 8 bits, 7 for 4 bits
    largest = np.abs(W).max(axis=0, keepdims=True) if per_channel else np.abs(W).max()
    scale = largest / levels
    return np.round(W / scale) * scale                            # rounded, then back to floats
```

```text
1. Weights. Largest |weight| per output unit in layer 1: from 0.15 to 1.67
   bits   one scale per matrix   one scale per channel
      8                  0.971                   0.970
      4                  0.962                   0.962
      3                  0.788                   0.931
```

The network here has two hidden layers (32 and 16 units). With a single scale set by the largest weight, 1.67, a unit whose weights all lie within 0.15 of zero sees almost all of them rounded to zero at 3 bits. Giving each channel its own scale costs one extra number per unit and recovers most of the loss. At 8 bits there is nothing to recover, which is the usual pattern: refinements matter at low bit widths.

## Activations need calibration data

To run a network in integer arithmetic from end to end, the **activations** (the values flowing between layers) must be quantised too. Weights are known in advance, so their range can be read off. Activations depend on the input, so their range is unknown until data flows through.

**Post-training quantisation** therefore includes a **calibration** step: run a few hundred representative inputs through the trained model, with no labels and no training, and record the range each layer's activations cover.

```text
2. Activations quantised (weights left alone). Range of each hidden layer from calibration:
   how the range was chosen        range layer 1, 2    8 bits   4 bits   3 bits
   largest value seen               7.21, 23.18      0.971    0.965    0.947
   99th percentile                  5.30, 16.06      0.971    0.971    0.966
   largest value, faint images      2.38,  7.52      0.923    0.923    0.918
```

Two things show. Using the largest value ever seen is wasteful: a few rare large activations stretch the range, and the steps become coarse for the ordinary values. Clipping at the 99th percentile gives up those few and keeps 3-bit accuracy within half a point of full precision. And calibration data must look like real use. The third row calibrated on faint versions of the images, the range came out far too small, real activations were clipped, and five points of accuracy were lost at every bit width, 8 bits included. No error is raised when this happens.

Many published recipes for large language models quantise only the weights and leave activations in floating point. They still use calibration data, to decide which way to round each weight so that the layer's output on real inputs changes least.

## Sensitive layers, mixed precision and re-evaluation

Layers do not suffer equally. The way to find out which ones matter is to measure: change one piece at a time.

```text
3. Sensitivity. All weights at 4 bits: accuracy 0.962. Now lower one matrix to 3 bits:
   matrix lowered     its share of all weights   average bits saved   accuracy   lost
   layer 1 weights                        75%                 0.75      0.941   0.021
   layer 2 weights                        19%                 0.19      0.936   0.026
   layer 3 weights                         6%                 0.06      0.925   0.038
   (797 test images: a difference of 0.010 is 8 images, so read small gaps with care)
```

Lowering the output layer saves almost nothing, because it holds 6% of the weights, and costs the most. Lowering the first layer saves the most and costs the least. So a sensible recipe spends bits unevenly, which is called **mixed precision**:

```text
4. Weight recipes, re-evaluated against the full-precision network
   bits for layers 1, 2, 3   average bits   accuracy   predictions changed   worst digit
   [8, 8, 8]                         8.00      0.970        1 of 797       digit 3: 0.99 -> 0.97
   [4, 4, 4]                         4.00      0.962       22 of 797       digit 8: 0.96 -> 0.90
   [3, 4, 8]                         3.48      0.952       25 of 797       digit 3: 0.99 -> 0.92
   [3, 3, 3]                         3.00      0.931       40 of 797       digit 6: 0.99 -> 0.86
```

The last two columns are the lesson within the lesson. At 4 bits the headline accuracy falls by one point, yet 22 predictions changed (some for the better, which hides the rest), and the digit 8 lost six points on its own. A compressed model is a different model. Re-run the whole evaluation, broken down by category (lesson 44), and do not settle for the average.

**Quantisation-aware training** goes beyond all of this. During training, the forward pass uses the rounded weights, while the update is applied to full-precision copies, treating the rounding step as if it had slope 1. The network learns weights that still work after rounding. It costs a training run, and exercise 4 shows what it buys at 3 bits.

**Pruning** is the third form of compression: remove the weights that matter least, typically those closest to zero, and fine-tune what remains. Scattered zeros save time only on software and hardware built to skip them, so removing whole units or layers, which simply makes the matrices smaller, is often the more practical form.

## Common mistakes, and when not to compress

*   **Evaluating a student on the teacher's home ground only.** Agreement on the prompts used for distillation says little about anything else.
*   **Calibrating on convenient data.** A handful of clean samples is not what users will send.
*   **Reporting only the average.** Count changed predictions and look at the worst category.
*   **Assuming a saving.** Fewer bits mean a smaller file. Whether the model also runs faster depends on the hardware and software computing on those integers directly. Measure memory and speed as well as quality.
*   **Stacking compressions untested.** A distilled, quantised, pruned model has three sources of loss. Evaluate after each step.

You know compression worked when the full evaluation, per category, stays within a tolerance you chose before looking, and the memory or latency you wanted is actually achieved on the target machine.

When not to compress: when the model already fits and meets its speed target; when the task has rare, high-stakes cases, which are what compression loses first; or when a smaller model at full precision does as well as a larger one squeezed hard. Compare those two directly before choosing.

## Where this leads

Our explorer's pack is lighter, and the list of what was left behind has been written down, not guessed. The model can now answer quickly and cheaply. The next question is whether a program can use what it says. Lesson 81 turns to structured output: grammars, schemas and constrained decoding, which make a model's output valid by construction.

---

*"Pack lighter by all means, then weigh what you left behind."*

**End of Lesson 80**

---
