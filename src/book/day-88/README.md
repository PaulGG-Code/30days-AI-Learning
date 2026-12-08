
# Lesson 88: Features and superposition: sparse autoencoders

## Four pegs, twelve coats

The mountain hut where our explorer shelters has four coat pegs by the door and a logbook showing twelve regular visitors. It works, because the visitors are almost never there on the same night. When one coat hangs on a peg, you know whose it is. On the rare night when three turn up at once, coats get piled on top of each other and somebody leaves with the wrong one.

A layer of a neural network is in the hut's position. It has a fixed number of neurons, and the world has far more things worth representing than that. Lesson 87 read properties from whole layers with a probe, which works only for properties we thought to name. This lesson asks what the layer's own parts are. The obvious answer, "the neurons", turns out to be wrong, and the hut explains why.

## Why a single neuron is the wrong unit

A **feature**, in this field, is a property of the input that the network represents and uses: "this is a curve", "this text is in French", "the digit is greater than 4". The hope of early interpretability work was one neuron per feature, so that you could label neurons one at a time.

In practice, a single neuron in a trained network often responds to several unrelated things. Such a neuron is called **polysemantic** (many meanings). A unit that responds to one thing is **monosemantic**.

Lesson 87 gave one reason this happens: a feature may be a **direction** in activation space, and a direction does not have to line up with any one neuron's axis. There is a second, stronger reason. A layer with 4 neurons has room for 4 directions that do not overlap at all (Lesson 51: 4 mutually perpendicular directions). But nothing stops a network from using 12 directions in the same 4-dimensional space, as long as it tolerates some overlap between them. Representing more features than there are neurons, using directions that overlap slightly, is called **superposition**.

With 12 features in 4 neurons, the neurons cannot each have a single meaning. There are not enough of them. The question is when a network finds this trade worthwhile, and the answer is the hut's: when features are **sparse**, meaning each one is absent (zero) for most inputs.

## The toy setting: twelve features, four neurons

We use the standard small experiment from the published work on this subject ("Toy Models of Superposition", 2022), written in numpy. The data is synthetic. Each input is a list of 12 numbers, the features. Each feature is switched on with some probability, and when on it takes a random value between 0 and 1. Feature 0 counts most in the loss and feature 11 least (`importance = 0.9 ** np.arange(N_FEATURES)`), so the model has a reason to prefer some features when it cannot keep them all.

The model squeezes the 12 numbers into 4 hidden neurons with a weight matrix `W`, then has to rebuild all 12 from those 4 using the same matrix turned around, a bias, and a ReLU:

```python
def toy_loss_and_grads(p, x):
    """hidden = x @ W.T (12 -> 4);  output = ReLU(hidden @ W + b) (4 -> 12);  weighted squared error."""
    hidden = x @ p["W"].T
    z = hidden @ p["W"] + p["b"]
    out = np.maximum(z, 0)
    loss = (importance * (out - x) ** 2).sum(axis=1).mean()
    dz = 2 * importance * (out - x) / len(x) * (z > 0)
    # W is used twice (down to 4 numbers, back up to 12), so its gradient has two terms.
    return loss, {"W": hidden.T @ dz + (dz @ p["W"].T).T @ x, "b": dz.sum(axis=0)}
```

Column `i` of `W` is four numbers: the direction that feature `i` is written to in the hidden layer. If that column has length near zero, the model has dropped the feature. If two columns point in similar directions, those two features **interfere**: switching one on looks, to the output, partly like the other. We measure overlap with the cosine of the angle between two columns, which is 0 for perpendicular directions and 1 or -1 for the same line.

The gradients are hand-written, so, following Lesson 57, the example checks them numerically before trusting anything else:

```text
Gradient check, toy model:          6.5e-10
Gradient check, sparse autoencoder: 6.0e-09
```

## Sparsity decides how many features fit

We train the same model four times. The only thing that changes is how often each feature is on.

```python
    W = model["W"]                                   # column i is feature i's direction in the 4 neurons
    lengths = np.linalg.norm(W, axis=0)
    kept = lengths > 0.5                             # a dropped feature has a direction of length near 0
    cosines = (W / lengths).T @ (W / lengths)
    np.fill_diagonal(cosines, 0)
    cosines = cosines[kept][:, kept]
```

```text
PART 1. 12 features, 4 hidden neurons. How many features does the model keep?
  chance a feature    features   largest overlap (cosine) between two kept features
  is on (per input)     kept        same side (+)     opposite sides (-)
       1.0                4             0.01              -0.00
       0.3                8             0.05              -1.00
       0.1               11             0.36              -0.89
       0.03              12             0.34              -0.82
```

**Always on (1.0).** The model keeps exactly 4 features, the four most important, and gives each its own direction with no overlap (cosine 0.01). The other eight are dropped: for those, it outputs their average value and accepts the error. No superposition. With dense features, sharing a direction would corrupt every single input.

**On 30% of the time.** Eight features are kept in four neurons. The overlaps explain how: the largest positive cosine is still about zero, but the most negative is -1.00. The features have paired up, two to a line, pointing in exactly opposite directions. When one of a pair is on, it pushes the other's output negative, and the ReLU at the output clips that to zero. Negative overlap is nearly free. The only cost comes when both features of a pair are on together, and at 30% that is uncommon enough to be worth it.

**On 10% and 3% of the time.** Eleven features fit, then all twelve. Now there is positive overlap too (cosine about 0.35), which the ReLU cannot remove on its own. The model copes by learning negative biases, which swallow small amounts of interference.

So the same architecture, on data with the same 12 features, represents 4 or 12 of them depending only on sparsity. That is the central published result of the toy setting, reproduced here at toy scale.

## The price: interference

Superposition is a bet that features rarely coincide. Test the most crowded model on inputs where exactly `k` features are on:

```text
The most crowded model (features on 3% of the time), tested with exactly k features on:
  k = 1: share of the input lost in reconstruction   5.1%
  k = 2: share of the input lost in reconstruction  28.5%
  k = 3: share of the input lost in reconstruction  42.4%
  k = 4: share of the input lost in reconstruction  49.7%
```

One coat on the pegs: fine. Four coats: half the information is gone. In training this hardly mattered, because with 12 features each on 3% of the time, two or more are on together in only about one input in twenty.

And here is what superposition does to the neurons themselves:

```text
The same model. Which features move each neuron?
  neuron 0: weight above 0.3 in size for 12 features: 0 1 2 3 4 5 6 7 8 9 10 11
  neuron 1: weight above 0.3 in size for  8 features: 2 3 5 6 7 8 9 10
  neuron 2: weight above 0.3 in size for  7 features: 0 1 2 4 8 9 11
  neuron 3: weight above 0.3 in size for 11 features: 1 2 3 4 5 6 7 8 9 10 11
```

Every neuron responds to at least seven features. Anyone studying this layer one neuron at a time would find four units with no clear meaning, and might conclude the layer is a mess. It is not. It holds twelve clean features. They are just not where the neurons are.

## Dictionary learning with a sparse autoencoder

If the features are directions that the neurons do not show, we need a method that finds the directions. Suppose we did not know `W`. All we have is what an interpretability researcher has: a large pile of activation vectors, here 8,192 lists of 4 numbers.

The assumption that makes the problem solvable is the one that created it: sparsity. Each activation vector should be a sum of only a few feature directions, out of a larger set. Finding that set is called **dictionary learning**: the set of directions is the **dictionary**, and each activation is to be written using a few of its entries.

A widely used tool for this is a **sparse autoencoder**. An **autoencoder** is a network trained to output its own input after passing it through a hidden layer. Usually the hidden layer is narrow, to force compression. Here it is the opposite: the hidden layer is **wider** than the input (24 units for 4 neurons), and a penalty on the units' total activity forces most of them to be zero on any one input.

```python
def sae_loss_and_grads(p, h, penalty):
    """units = ReLU(h @ We + be) (4 -> K);  rebuilt = units @ Wd + bd (K -> 4).
    loss = squared reconstruction error + penalty * (sum of unit activations)."""
    pre = h @ p["We"] + p["be"]
    units = np.maximum(pre, 0)
    error = units @ p["Wd"] + p["bd"] - h
    loss = (error ** 2).sum(axis=1).mean() + penalty * units.sum(axis=1).mean()
    derror = 2 * error / len(h)
    dpre = (derror @ p["Wd"].T + penalty / len(h)) * (pre > 0)
    return loss, {"We": h.T @ dpre, "be": dpre.sum(axis=0), "Wd": units.T @ derror, "bd": derror.sum(axis=0)}
```

The two terms of the loss pull against each other. The first wants the 4 numbers rebuilt exactly. The second wants as little unit activity as possible. The cheapest way to satisfy both is to give each real feature one unit that fires only when that feature is present. Row `j` of the decoder matrix `Wd` is then the direction of unit `j`: an entry in the learned dictionary.

One detail is needed to make the penalty mean anything:

```python
def keep_unit_length(p):
    """Without this, the model could dodge the penalty: tiny activations, long directions."""
    p["Wd"] /= np.linalg.norm(p["Wd"], axis=1, keepdims=True)
```

## Did it find the features?

Because we generated the data, we can do what nobody can do on a real model: compare the learned dictionary with the true features. For each true feature we find the closest dictionary direction and report two things: the cosine between them, and the correlation between that unit's activity and the feature's true value across all inputs. We count a feature as recovered when the cosine is above 0.9 and the correlation above 0.8. The thresholds are our choice.

```text
PART 2. Sparse autoencoders trained on the 4 hidden numbers.
  True features active per input: 0.36 on average, out of 12.
  units  penalty   error left   units active   dead    features recovered   closest unit:   its activity vs
                   (share)      per input      units   (cos>0.9, corr>0.8)  mean cosine     true value (corr)
    24   0.003        0.0%         2.91         0         1 of 12           0.881            0.60
    24   0.3         11.0%         0.73         0        12 of 12           0.997            0.93
     6   0.3         23.0%         0.50         0         1 of 12           0.758            0.59
    48   0.3         11.4%         0.95        16        12 of 12           0.997            0.93

  Control, the 4 neurons themselves:  mean cosine 0.720, mean correlation 0.42
  Control, 24 random directions:      mean cosine 0.850  (4 dimensions are easy to cover)
```

The second row is the result. With 24 units and a penalty of 0.3, the dictionary contains a direction within cosine 0.997 of every one of the 12 true features, and the matching unit's activity tracks the feature's value with correlation 0.93. The four neurons manage 0.42. The sparse autoencoder has turned 4 polysemantic neurons into units that each stand for one feature.

The controls matter. Twenty-four random directions already reach a mean cosine of 0.850, because a 4-dimensional space is small and easy to cover. So in this toy, cosine alone would flatter any dictionary, which is why we also require the activity to match. Always ask what a metric scores for a dictionary that learned nothing.

## Practical issues: penalty, size, dead units, error

The other three rows are the ways it goes wrong, and each is a real problem at scale.

**Penalty too small (row 1).** Reconstruction is perfect (0.0% error) and the dictionary is useless: 1 feature of 12 recovered, cosine 0.881, barely above random directions. With almost no pressure to be sparse, about 3 units fire per input in arbitrary mixtures. This row is the most important one in the table: **low reconstruction error does not mean the features were found.**

**Penalty about right (row 2).** All features recovered, at a cost of 11.0% reconstruction error. Some of that is a known side effect of the penalty: it charges for every bit of activity, so the units report a little less than the truth. Exercise 4 sweeps the penalty.

**Dictionary too small (row 3).** Six units cannot hold twelve features. The units blend several features each, and we are back to polysemantic units.

**Dictionary too large (row 4).** Forty-eight units recover everything, but 16 of them are **dead units**: they never fire on any input, so they receive no gradient and never recover. Dead units waste capacity, and at scale they can be a large share of a dictionary; published methods re-initialise them or change the training recipe to reduce them.

Also notice the "units active" column in row 2: 0.73 per input, when only 0.36 true features are active. With 24 units for 12 features, each feature has ended up with about two units. On real models the related effect is that a bigger dictionary splits a feature into several finer ones. There is no single correct dictionary size, and different sizes give different, equally defensible sets of features.

## What changes at scale, and the missing ground truth

On a large language model the recipe is the same in outline: collect activations from one layer over a very large amount of text, and train a sparse autoencoder many times wider than the layer. Published dictionaries range from thousands of units to millions. The work reports many units whose strongest activations share a recognisable meaning, which single neurons mostly do not.

What does not carry over is our right-hand columns. **On a real model there is no list of true features to check against.** Nobody knows how many features there are, or whether the model's own features are what the dictionary found. Researchers fall back on indirect evidence: reconstruction error; how much the model's own loss gets worse when the rebuilt activations are put back in place of the real ones; how sparse the units are; how many are dead; and whether a person, or another model, can describe what a unit's top-activating examples have in common and use that description to predict where it fires. Each can look good while the dictionary is wrong, as row 1 showed for reconstruction error. The honest position is that a sparse autoencoder gives a useful, imperfect decomposition, and that the features it reports are partly a product of the method and its settings.

Our toy also flatters the method. Its features really are sparse and really are directions, exactly as the method assumes. A real network is under no obligation to match those assumptions everywhere.

## Common mistakes, when not to use it, and how to know it is working

*   **Judging a dictionary by reconstruction alone.** Report sparsity and dead units beside it, every time.
*   **Trusting top-activating examples.** A unit's strongest few inputs can look clean while its weaker activations are a mixture. Exercise 3 shows this on the neurons.
*   **Treating one dictionary as the truth.** Change the size, the penalty or the random seed, and see which features persist.
*   **Forgetting the error.** Whatever the dictionary fails to reconstruct is behaviour your explanation does not cover.

Do not reach for a sparse autoencoder when a probe answers your question (you know the property and have labels), or when you cannot afford the activations and training it needs. It is working, as far as anyone can tell without ground truth, when error is low at a small number of active units, few units are dead, the units survive a change of seed, and, the strongest test, intervening on a unit changes the model's behaviour in the way its description predicts.

## Where this leads

Our explorer can now name what hangs on the pegs, even when the coats are piled up. But a list of features is still a description of what a layer holds. It does not say how the network gets from input to answer. Lesson 89 stops observing and starts intervening: switching parts off, swapping activations between runs, and tracing the path a computation takes.

---

*"Four pegs will hold twelve coats, provided the owners seldom meet; to learn whose is whose, stop counting pegs and look at the coats."*

**End of Lesson 88**

---
