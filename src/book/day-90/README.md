
# Lesson 90: Steering and editing: changing behaviour from the inside

## A hand on the tiller

Crossing the lake, our explorer does not rebuild the boat every time the wind shifts. They lean on the tiller. A small, steady push changes where the boat goes, and when they let go the boat is the boat it always was. Push too hard and it turns side-on to the waves.

The last three lessons were about finding out what is inside a network: reading a property with a probe (Lesson 87), taking a layer apart into features (Lesson 88), and tracing a computation by intervening (Lesson 89). This lesson uses the same knowledge to change what a model does. If a property is a direction in a layer's activations, then pushing the activations along that direction during a forward pass should change the model's behaviour, with no retraining. That is called **steering**. We build it on a small network, measure exactly what it does and what it breaks, and then close the stage with an honest account of what interpretability can and cannot yet establish.

## From reading a direction to writing one

Lesson 87 found a direction in a hidden layer along which images of 0 to 4 sat on one side and images of 5 to 9 on the other. Reading it took one dot product. But Lesson 87 also warned that readable is not the same as used.

Steering is the test of "used". Take an input, run the network, and at the chosen layer **add** a multiple of the direction to the activations before the next layer sees them:

`new_activations = activations + strength * direction`

If the rest of the network really reads that direction, its output should move. This is the linear representation hypothesis again, used in the writing direction, and it is a hypothesis each time: for a given property, layer and model, it may hold well, partly, or not at all.

## The worked example: one network, two questions

We need a model with a behaviour to steer and a second, unrelated behaviour that we can watch for damage. So one small network (64 pixels, hidden layers of 32 and 16 units) answers two yes/no questions about a handwritten digit at once: **is it greater than 4?** and **is it odd?**

```text
Accuracy on held-out images:  greater than 4: 97.7%   odd or even: 98.0%
```

The plan is to steer the first answer and see what happens to the second. As in Lesson 89, the forward pass takes an `edit`: a function applied to one layer's activations on the way through.

## Building a steering vector

The simplest published recipe needs no training at all. Take two sets of inputs that differ in the property you care about. Average the layer's activations over each set. Subtract.

```python
hidden = forward(net, X[train])[LAYER]                           # 1200 images x 32 units
is_high = Y[train][:, 0] == 1
steer = hidden[is_high].mean(axis=0) - hidden[~is_high].mean(axis=0)
```

The result, `steer`, is one vector with 32 entries: the step that takes the average "not greater than 4" image to the average "greater than 4" image in this layer. It is called a **steering vector**, and this recipe is the **difference of means**.

```text
1. Steering vector: length 1.65. A typical activation vector in this layer has length 6.76.
```

Adding it is one line:

```python
def steered_answers(images, direction, strength):
    out = forward(net, images, {LAYER: lambda a: a + strength * direction})[-1]
    return out > 0
```

## Turning the dial: effect, damage and a control

We apply the vector to 309 held-out images of the digits 0 to 4, which the unsteered network almost always answers "no" for, and raise the strength step by step. At each strength we record two things: how many images now get the answer "greater than 4" (the effect we wanted), and how many still get odd/even right (the behaviour we did not mean to touch). The right-hand columns repeat the experiment with a **control**: a random direction scaled to exactly the same length.

```text
2. Adding the vector to the hidden layer, on 309 held-out images of digits 0 to 4
              steering vector                      random direction, same length
   strength   says 'greater than 4'   odd/even right   says 'greater than 4'   odd/even right
     0.0            1.9%               97.4%                1.9%               97.4%
    0.25           17.5%               96.1%                1.9%               97.1%
     0.5           48.2%               93.5%                1.6%               97.1%
    0.75           81.2%               87.4%                1.6%               97.1%
     1.0           96.4%               81.2%                1.6%               97.4%
     1.5          100.0%               64.4%                1.3%               97.1%
     2.0          100.0%               47.9%                0.6%               96.1%
     4.0          100.0%               37.2%                0.6%               90.0%
```

Three things to read from it.

**Steering works.** At strength 1.0, 96.4% of images of small digits are answered "greater than 4". Not a single weight was changed. The network's own later layers read the direction we wrote, which is causal evidence, of the kind Lesson 87 could not give, that this direction is used.

**The control shows it is the direction, not the size of the push.** A random vector of the same length changes almost nothing, on either answer, until it is four times as long. Without this column we could not tell "we found the right direction" from "any shove this big scrambles the layer".

**The damage grows with the effect.** At strength 1.0 the odd/even answers have fallen from 97.4% to 81.2% correct. At 2.0 they are at 47.9%, no better than a coin. There is no strength that gets the full effect for free. Choosing a strength is a trade, and it has to be measured, on the target behaviour and on everything else you care about.

## Why the damage? The vector carries more than you named

The steering vector was built from two groups of images that we labelled by one property. But the groups differ in other ways too. Of the digits 5 to 9, three are odd. Of 0 to 4, only two are. So "average of 5 to 9 minus average of 0 to 4" also contains some of the difference between odd and even, along with everything else that happens to differ between those sets of shapes. **A difference of means captures everything that differs between your two sets, not just the property you had in mind.**

Exercise 3 measures this and repairs part of it: a vector built from balanced groups (even against even, odd against odd) has almost no overlap with the odd/even direction, gives nearly the same effect at strength 1.0, and leaves odd/even at 93.2% instead of 81.2%. On real models this is why published steering methods build their two sets from matched pairs of prompts that differ in one thing only.

The same strength also does not suit every input:

```text
   At strength 0.5, share of each digit's images that now get 'greater than 4':
   digit 0: 21%   digit 1: 81%   digit 2: 56%   digit 3: 42%   digit 4: 40%
   The other way (strength -1.0 on digits 5 to 9): 3.1% still say 'greater than 4', odd/even right 90.3%
```

A strength that flips four in five images of 1 flips one in five images of 0. The vector is an average, and individual inputs start at different distances from the boundary. The second line shows that a negative strength steers the other way, as you would expect of a direction.

## Removing a direction

The opposite operation is to **remove** a direction: change the activations so that every input has the same position along it, and nothing about that direction distinguishes one input from another.

```python
def remove(direction):
    """Give every input the SAME position along `direction` (the average one)."""
    return lambda a: a - ((a - centre) @ direction)[:, None] * direction
```

This is Lesson 51's projection: subtract from each vector its component along the direction (measured from the average, `centre`).

```text
3. Removing a direction from the hidden layer (all held-out images)
                                  the network's own answers       can 'greater than 4' still be read from the layer?
                                  greater than 4   odd or even    by a new linear probe   by a new small network
   nothing removed                    97.7%          98.0%               97.2%                   98.0%
   steering direction removed         49.4%          92.3%               48.2%                   98.0%
   random direction removed           97.7%          98.3%               97.2%                   98.2%
```

The first two columns are the behaviour. With the steering direction removed, the network's "greater than 4" answers fall to 49.4%, the level of guessing, while odd/even drops only to 92.3%. Removing a random direction does nothing. One direction out of 32 was carrying the behaviour.

The last two columns ask a different question: is the information gone from the layer? A new linear probe, trained from scratch on the edited activations, scores 48.2%. That is expected: once the two groups have the same average, a linear probe of this kind has nothing left to hold on to. But a small new network (one hidden layer of 16 units) trained on the same edited activations reads "greater than 4" at 98.0%, as well as before.

So removing the direction disabled this network's use of the information and hid it from linear readers. It did not delete it. The information is still in the layer in a form the existing later layers do not use, and a little training recovers it. Keep the two claims apart: **"the model no longer does X" is not "the model no longer contains what is needed to do X".**

## Editing weights

Steering and removal as shown are run-time interventions. Take the `edit` away and the model is unchanged. The same change can be made permanent by rewriting weights. For removal this is exact: the next layer is the only reader of the hidden layer, so multiplying its weight matrix by the projection gives a network that behaves identically with no edit at all. Exercise 4 does it, and finds that the change to the matrix has rank one (Lesson 51): a single direction's worth.

Published work on large language models uses the same family of ideas at much greater scale, and it is worth knowing in outline:

*   **Removing a behaviour's direction.** Studies of chat models have reported that some broad behaviours, including whether the model refuses a request, are governed to a large degree by one direction, which can be added to induce the behaviour or removed, in activations or in weights, to suppress it. That is useful for understanding a model, and it is also a warning: a safeguard that lives in one direction can be taken out by anyone who has the weights.
*   **Editing a fact.** Published methods change one specific association (which city a landmark is in, say) by first locating layers that matter for recalling it, with the patching of Lesson 89, and then applying a small, targeted, low-rank change to one weight matrix. Evaluations of such edits report recurring problems: the new fact may not carry over to rephrased questions or to things that follow from it, neighbouring facts can be disturbed, and many edits to one model accumulate damage. Later work also found that where patching says a fact is located is a poor guide to where editing works best.
*   **Steering with dictionary features.** Instead of a difference of means, the direction can be one unit of a sparse autoencoder (Lesson 88), turned up or down.

## What it is for, its limits, and common mistakes

**Testing causal hypotheses.** This is the firmest use. "This direction represents X and the model uses it" becomes a prediction: add it and X-behaviour should rise, remove it and it should fall, and a random direction should do neither.

**Monitoring.** A direction can be read during normal operation as well as written, to flag when some internal feature of concern is active:

```text
4. As a monitor: 'projection above the threshold' agrees with the true label on 93.8% of held-out images
```

Note that 93.8% is not 100%. A monitor built on a direction has false alarms and misses, and it only watches for what someone thought to look for.

**Adjusting behaviour**, as one safety or product tool among several, next to training, system prompts, filters on inputs and outputs, and evaluation.

The limits follow from everything measured above:

*   **Side effects.** The vector carries more than the named property, and the damage is only visible if you measure unrelated behaviour.
*   **Strength must be tuned**, and the right strength differs from input to input.
*   **No guarantee on unseen inputs.** The vector is an average over the examples used to build it. Inputs unlike those may respond weakly, strongly, or strangely.
*   **A steered model is not a retrained model.** Training adjusts all the weights so that the new behaviour fits with everything else. Steering forces one layer into states the later layers were never trained on. Our network at strength 2.0 gives the answer we asked for and has lost the ability to tell odd from even.
*   **Suppression is not erasure**, as the small network in the last table showed.

The common mistakes are the measurements left out: no random-direction control; reporting the effect without the damage; choosing the strength on the same examples used to report results; unbalanced sets for the difference of means; and describing a suppressed behaviour as a removed capability.

You know steering is working when the effect rises smoothly with strength, a random direction of the same length does nothing, unrelated behaviour holds up at the strength you chose, and all of that is still true on inputs that played no part in building the vector.

At scale the recipe is the same: collect activations at a chosen layer and token position for two sets of prompts, subtract the averages, and add the result during generation. What changes is that the "output" is free text, so both the effect and the damage are far harder to measure than our two percentages, and too much strength shows up as repetitive or incoherent writing. The layer matters, and has to be found by trying.

## What interpretability can and cannot yet establish

This stage built four tools, each on a network where the truth was known. That is the right way to learn them and the wrong way to judge the field, so here is the state of things as plainly as we can put it.

**What these methods can establish, with care.** That a piece of information is linearly readable at a layer, beyond what the input and an untrained model give (probing with controls). That a layer's activations decompose into sparse features, many of which a person can describe (dictionary learning). That, for a narrow behaviour on a defined family of inputs, particular components carry the information that decides the answer (ablation and patching). That pushing along a direction changes behaviour in a predicted way (steering). Each kind of result has been reported by more than one research group on real models.

**What they cannot yet establish.** A complete account of how a large model produces an arbitrary answer. That a model does **not** have some capability or tendency: every method here finds things, and none proves absence. That a feature's human description is everything the feature does. That an edit holds on inputs nobody tested. And nothing here certifies a model as safe. Every result also depends on choices (which layer, which probe, which dictionary size, which corrupted input, which strength) that the model does not make for us.

Interpretability today is best treated as one source of evidence about a model, strongest when its findings are confirmed by intervention and checked against behaviour.

## Where this leads

Our explorer can now lean on the tiller, and knows what the boat does when they push too hard. The other source of evidence about a model is what it does when asked. Lesson 91 turns to that: evaluating capable models, with benchmarks, what happens when benchmarks saturate, and tests of models acting as agents.

---

*"A steady hand on the tiller will turn the boat; only the wake will tell you what else it turned."*

**End of Lesson 90**

---
