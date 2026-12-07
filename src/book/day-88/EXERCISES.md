These exercises practise reasoning about features that do not sit in single neurons: what follows from superposition in a real investigation, how to judge a dictionary when there is no ground truth, and how the standard checks behave when the truth is known.

## Exercise 1: The dog neuron

A colleague studying a language model lists the 20 pieces of text that most strongly activate neuron 412 in one layer. All 20 are about dogs. They propose two things: label the neuron "dogs" in the team's documentation, and, to stop the model bringing up dogs in a pet-free product, set that neuron's output to zero permanently. Using what this lesson showed, say what is likely to be wrong with each proposal, and what you would measure before agreeing to either.

<details>
<summary>Show answer</summary>

**The label.** Twenty top-activating examples describe the neuron's strongest responses only. In the lesson's crowded model every neuron had sizeable weights for at least seven features, and exercise 3 shows that such a neuron can still look clean in its top examples: the strongest inputs are dominated by whichever feature has the largest weight. Neuron 412 may respond at half strength to cooking, to legal text and to the colour brown. Before labelling it, look across the whole range of its activations: sample inputs where it is weakly and moderately active, not just the top 20, and count how many are about dogs. Also ask the question in reverse: of all text about dogs, on what share does the neuron fire? A unit that is all-dogs at the top but silent on most dog text is not "the dog neuron".

**The deletion.** Two separate problems follow from superposition.

*   If the layer holds more features than neurons, the "dogs" feature is probably a direction spread across many neurons, of which 412 is one. Zeroing one neuron removes only part of that direction, so the model may keep talking about dogs.
*   The neuron also carries a share of other features. Zeroing it damages all of them, so unrelated behaviour may get worse.

What to measure: after zeroing the neuron, the change in how often the model mentions dogs on prompts that invite it (the intended effect), and the change in quality on a broad set of unrelated prompts (the side effect). If the aim is really to remove a concept, the better object to act on is a direction (found with a probe, as in Lesson 87, or as a dictionary unit from a sparse autoencoder), and Lesson 90 covers what that can and cannot guarantee.

</details>

## Exercise 2: Three dictionaries, no answer key

A team trains three sparse autoencoders on one layer of a real model. The layer has 1,000 activations.

*   **A**: 8,000 units, 99.9% of the variance reconstructed, about 400 units active per token, no dead units.
*   **B**: 8,000 units, 92% reconstructed, about 40 units active per token, 3% dead.
*   **C**: 8,000 units, 60% reconstructed, about 3 units active per token, 70% dead.

There is no ground truth. Which would you carry forward, what is wrong with the other two, and what further checks would you run on your choice? Refer to the rows of the lesson's table.

<details>
<summary>Show answer</summary>

**A is the lesson's first row.** Near-perfect reconstruction with hundreds of units active at once means the penalty is doing almost nothing. With 400 units firing per token, each activation is being rebuilt from a dense mixture, and the units are free to be arbitrary blends. In the lesson that setting scored 0.0% error and recovered 1 feature of 12. Its excellent reconstruction is exactly what makes it tempting and it is not evidence of good features.

**C is over-penalised.** Forty per cent of the layer's variance is unexplained, so any account of the model built on C leaves out a large part of what the layer does. Seventy per cent dead units means most of the dictionary is unused. The few live units may well be clean, but they describe a fraction of the layer.

**B is the one to carry forward**: most of the variance explained with few units active, and few dead units. That is the pattern of the lesson's second row. But "carry forward" is not "believe". Checks to run:

*   Substitute B's reconstruction for the real activations inside the model and measure how much the model's own loss gets worse. Variance explained can be high while the lost 8% is the part that mattered.
*   For a random sample of units (not hand-picked ones), look at examples across the whole range of activation and see whether one description fits.
*   Retrain with a different seed and a different size. Features that appear every time deserve more trust than features that appear once.
*   Intervene: change a unit's activation and see whether the model's output changes as the unit's description predicts.

Also say plainly in any report that the choice between settings like B and its neighbours was a judgement. In the lesson's toy, the right-hand columns made the decision. Here those columns do not exist.

</details>

## Exercise 3: Top-activating examples, for neurons and for dictionary units

Open the "Run it" tab and pick `exercise_3_top_activating_examples.py` from the file list. It trains the lesson's crowded model (12 features in 4 neurons) and a 24-unit sparse autoencoder on it, then tries to describe each neuron and each unit by its top-activating inputs. Complete the three TODOs in `top_examples()`: find the 30 inputs that drive a unit hardest, find the strongest true feature in each, and return the commonest feature with its share (the purity). You are done when the script prints a purity for every neuron and unit, and the two summary lines show the autoencoder's units well above the neurons. Then compare the neurons' purities with the lesson's list of how many features move each neuron.

<details>
<summary>Show answer</summary>

```python
import numpy as np

# --- The lesson's toy model and sparse autoencoder, in compact form -----------------
N_FEATURES, N_HIDDEN, BATCH = 12, 4, 128
importance = 0.9 ** np.arange(N_FEATURES)


def toy_loss_and_grads(p, x):
    hidden = x @ p["W"].T
    z = hidden @ p["W"] + p["b"]
    out = np.maximum(z, 0)
    dz = 2 * importance * (out - x) / len(x) * (z > 0)
    return (importance * (out - x) ** 2).sum(axis=1).mean(), {"W": hidden.T @ dz + (dz @ p["W"].T).T @ x, "b": dz.sum(axis=0)}


def sae_loss_and_grads(p, h, penalty):
    pre = h @ p["We"] + p["be"]
    units = np.maximum(pre, 0)
    error = units @ p["Wd"] + p["bd"] - h
    derror = 2 * error / len(h)
    dpre = (derror @ p["Wd"].T + penalty / len(h)) * (pre > 0)
    loss = (error ** 2).sum(axis=1).mean() + penalty * units.sum(axis=1).mean()
    return loss, {"We": h.T @ dpre, "be": dpre.sum(axis=0), "Wd": units.T @ derror, "bd": derror.sum(axis=0)}


def adam(p, loss_and_grads, data, steps, lr, after_step=None):
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    for t in range(1, steps + 1):
        start = (t * BATCH) % (len(data) - BATCH)
        _, grads = loss_and_grads(p, data[start:start + BATCH])
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * grads[k]
            v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
            p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        if after_step:
            after_step(p)


def keep_unit_length(p):
    p["Wd"] /= np.linalg.norm(p["Wd"], axis=1, keepdims=True)


def train_sae(hidden, n_units, penalty, steps=1500):
    """Train a sparse autoencoder on `hidden`. Returns its parameters and its unit activations."""
    rng = np.random.default_rng(5)
    Wd = rng.normal(0, 1, (n_units, N_HIDDEN))
    Wd /= np.linalg.norm(Wd, axis=1, keepdims=True)
    sae = {"We": 0.5 * Wd.T.copy(), "be": np.zeros(n_units), "Wd": Wd, "bd": np.zeros(N_HIDDEN)}
    adam(sae, lambda p, h: sae_loss_and_grads(p, h, penalty), hidden, steps, 0.01, keep_unit_length)
    return sae, np.maximum(hidden @ sae["We"] + sae["be"], 0)


# The crowded toy model: 12 features, each on 3% of the time, squeezed into 4 neurons.
rng = np.random.default_rng(1)
data = rng.uniform(0, 1, (8192, N_FEATURES)) * (rng.random((8192, N_FEATURES)) < 0.03)
model = {"W": rng.normal(0, 0.3, (N_HIDDEN, N_FEATURES)), "b": np.zeros(N_FEATURES)}
adam(model, toy_loss_and_grads, data, steps=1500, lr=0.02)
W = model["W"]
hidden = data @ W.T                                   # 8192 inputs x 4 neurons

sae, units = train_sae(hidden, n_units=24, penalty=0.3)


def top_examples(activity, top=30):
    """Look at the `top` inputs that drive this unit hardest. Which true feature is strongest in each?
    Returns the commonest such feature and the share of the top inputs it accounts for (the purity)."""
    strongest_inputs = np.argsort(-activity, kind="stable")[:top]
    main_feature = data[strongest_inputs].argmax(axis=1)          # strongest true feature in each input
    counts = np.bincount(main_feature.astype(int), minlength=N_FEATURES)
    return int(counts.argmax()), counts.max() / top


print("The 4 neurons (each read in both directions, up and down):")
neuron_purity = []
for neuron in range(N_HIDDEN):
    for sign, name in ((1, "up"), (-1, "down")):
        feature, purity = top_examples(sign * hidden[:, neuron])
        neuron_purity.append(purity)
        print(f"  neuron {neuron} {name:<4}: commonest feature in its top 30 inputs is {feature:>2}, in {purity:.0%} of them")

print("\nThe sparse autoencoder's units (dead units skipped):")
unit_purity, features_found = [], set()
for unit in range(units.shape[1]):
    if units[:, unit].max() < 1e-6:
        continue
    feature, purity = top_examples(units[:, unit])
    unit_purity.append(purity)
    features_found.add(feature)
    if unit < 8:
        print(f"  unit {unit:>2}: commonest feature in its top 30 inputs is {feature:>2}, in {purity:.0%} of them")
print("  ...")
print(f"\nmean purity over the top 30 inputs:  neurons {np.mean(neuron_purity):.0%}, autoencoder units {np.mean(unit_purity):.0%}")
wide_neurons = [top_examples(sign * hidden[:, n], top=150)[1] for n in range(N_HIDDEN) for sign in (1, -1)]
wide_units = [top_examples(units[:, u], top=150)[1] for u in range(units.shape[1]) if units[:, u].max() > 1e-6]
print(f"mean purity over the top 150 inputs: neurons {np.mean(wide_neurons):.0%}, autoencoder units {np.mean(wide_units):.0%}")
print(f"different features that some unit is devoted to: {len(features_found)} of {N_FEATURES}")
```

```text
The 4 neurons (each read in both directions, up and down):
  neuron 0 up  : commonest feature in its top 30 inputs is  2, in 37% of them
  neuron 0 down: commonest feature in its top 30 inputs is  8, in 33% of them
  neuron 1 up  : commonest feature in its top 30 inputs is  5, in 83% of them
  neuron 1 down: commonest feature in its top 30 inputs is  6, in 43% of them
  neuron 2 up  : commonest feature in its top 30 inputs is  4, in 90% of them
  neuron 2 down: commonest feature in its top 30 inputs is  0, in 87% of them
  neuron 3 up  : commonest feature in its top 30 inputs is  3, in 30% of them
  neuron 3 down: commonest feature in its top 30 inputs is  1, in 60% of them

The sparse autoencoder's units (dead units skipped):
  unit  0: commonest feature in its top 30 inputs is 10, in 93% of them
  unit  1: commonest feature in its top 30 inputs is  2, in 90% of them
  unit  2: commonest feature in its top 30 inputs is  2, in 90% of them
  unit  3: commonest feature in its top 30 inputs is  5, in 90% of them
  unit  4: commonest feature in its top 30 inputs is  6, in 97% of them
  unit  5: commonest feature in its top 30 inputs is  8, in 97% of them
  unit  6: commonest feature in its top 30 inputs is  0, in 97% of them
  unit  7: commonest feature in its top 30 inputs is 11, in 93% of them
  ...

mean purity over the top 30 inputs:  neurons 58%, autoencoder units 93%
mean purity over the top 150 inputs: neurons 48%, autoencoder units 86%
different features that some unit is devoted to: 12 of 12
```

The dictionary units are far purer than the neurons, and between them they cover all 12 features. (Units 1 and 2 are both devoted to feature 2: with 24 units for 12 features, features get about two units each.)

Now look at the neurons one by one. Neuron 2 scores 90% read upwards and 87% read downwards. Judged by its top 30 inputs, it looks like a clean detector of feature 4. Yet the lesson's listing showed neuron 2 has sizeable weights for seven features. Both are true: its strongest responses come from the feature with the largest weight, and the other six appear lower down. Widening the window from 30 to 150 inputs drops the neurons' mean purity from 58% to 48%. (The units fall as well, mostly because a feature is only on in about 250 of the 8,192 inputs and a unit does not fire on all of them, so a top 150 starts to run out of genuine cases.)

The practical lesson is the one in exercise 1: top-activating examples show what a unit responds to most strongly, not everything it responds to. Purity at the top is necessary for a clean unit and is not sufficient.

</details>

## Exercise 4: Choosing the sparsity penalty without knowing the answer

Open the "Run it" tab and pick `exercise_4_choose_the_penalty.py` from the file list. It trains one sparse autoencoder with penalty 0.3 and prints its reconstruction error. Complete the TODOs to sweep six penalties from 0.003 to 3.0 and print a table with two halves: on the left what can be measured on any model (error left, units active per input, dead units), on the right what only the toy's ground truth reveals (features recovered, mean correlation). You are done when the table has six rows. Then cover the right half with your hand and decide: from the left half alone, which penalty would you have chosen?

<details>
<summary>Show answer</summary>

```python
import numpy as np

# --- The lesson's toy model and sparse autoencoder, in compact form -----------------
N_FEATURES, N_HIDDEN, BATCH = 12, 4, 128
importance = 0.9 ** np.arange(N_FEATURES)


def toy_loss_and_grads(p, x):
    hidden = x @ p["W"].T
    z = hidden @ p["W"] + p["b"]
    out = np.maximum(z, 0)
    dz = 2 * importance * (out - x) / len(x) * (z > 0)
    return (importance * (out - x) ** 2).sum(axis=1).mean(), {"W": hidden.T @ dz + (dz @ p["W"].T).T @ x, "b": dz.sum(axis=0)}


def sae_loss_and_grads(p, h, penalty):
    pre = h @ p["We"] + p["be"]
    units = np.maximum(pre, 0)
    error = units @ p["Wd"] + p["bd"] - h
    derror = 2 * error / len(h)
    dpre = (derror @ p["Wd"].T + penalty / len(h)) * (pre > 0)
    loss = (error ** 2).sum(axis=1).mean() + penalty * units.sum(axis=1).mean()
    return loss, {"We": h.T @ dpre, "be": dpre.sum(axis=0), "Wd": units.T @ derror, "bd": derror.sum(axis=0)}


def adam(p, loss_and_grads, data, steps, lr, after_step=None):
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    for t in range(1, steps + 1):
        start = (t * BATCH) % (len(data) - BATCH)
        _, grads = loss_and_grads(p, data[start:start + BATCH])
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * grads[k]
            v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
            p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        if after_step:
            after_step(p)


def keep_unit_length(p):
    p["Wd"] /= np.linalg.norm(p["Wd"], axis=1, keepdims=True)


def train_sae(hidden, n_units, penalty, steps=1500):
    """Train a sparse autoencoder on `hidden`. Returns its parameters and its unit activations."""
    rng = np.random.default_rng(5)
    Wd = rng.normal(0, 1, (n_units, N_HIDDEN))
    Wd /= np.linalg.norm(Wd, axis=1, keepdims=True)
    sae = {"We": 0.5 * Wd.T.copy(), "be": np.zeros(n_units), "Wd": Wd, "bd": np.zeros(N_HIDDEN)}
    adam(sae, lambda p, h: sae_loss_and_grads(p, h, penalty), hidden, steps, 0.01, keep_unit_length)
    return sae, np.maximum(hidden @ sae["We"] + sae["be"], 0)


# The crowded toy model: 12 features, each on 3% of the time, squeezed into 4 neurons.
rng = np.random.default_rng(1)
data = rng.uniform(0, 1, (8192, N_FEATURES)) * (rng.random((8192, N_FEATURES)) < 0.03)
model = {"W": rng.normal(0, 0.3, (N_HIDDEN, N_FEATURES)), "b": np.zeros(N_FEATURES)}
adam(model, toy_loss_and_grads, data, steps=1500, lr=0.02)
W = model["W"]
hidden = data @ W.T                                   # 8192 inputs x 4 neurons

true_directions = (W / np.linalg.norm(W, axis=0)).T    # one unit vector per true feature

print("What you can measure on any model           | What only ground truth can tell you")
print("penalty   error left   active/input   dead   | features recovered   mean correlation")
for penalty in (0.003, 0.03, 0.1, 0.3, 1.0, 3.0):
    sae, units = train_sae(hidden, n_units=24, penalty=penalty, steps=1000)
    rebuilt = units @ sae["Wd"] + sae["bd"]
    error_share = ((rebuilt - hidden) ** 2).sum() / ((hidden - hidden.mean(axis=0)) ** 2).sum()
    active = (units > 1e-6).sum(axis=1).mean()
    dead = (units.max(axis=0) < 1e-6).sum()

    cos = true_directions @ sae["Wd"].T                # 12 features x 24 units
    best = cos.argmax(axis=1)                          # the closest unit to each feature
    corr = np.array([np.corrcoef(units[:, best[i]], data[:, i])[0, 1] if units[:, best[i]].std() > 0 else 0.0
                     for i in range(N_FEATURES)])
    recovered = ((cos.max(axis=1) > 0.9) & (corr > 0.8)).sum()
    print(f"{penalty:<7}   {error_share:>8.1%}   {active:>10.2f}   {dead:>6}   |      {recovered:>2} of {N_FEATURES}          {corr.mean():>6.2f}")
```

```text
What you can measure on any model           | What only ground truth can tell you
penalty   error left   active/input   dead   | features recovered   mean correlation
0.003         0.0%         2.92        0   |       1 of 12            0.61
0.03          0.3%         2.33        0   |       2 of 12            0.77
0.1           2.6%         1.58        2   |      10 of 12            0.91
0.3          10.6%         0.76        0   |      12 of 12            0.93
1.0          46.2%         0.35        1   |      12 of 12            0.88
3.0         100.1%         0.00       24   |       0 of 12            0.00
```

Reading the left half alone, two rows can be ruled out with confidence. At 3.0 every unit is dead and nothing is reconstructed: the penalty costs more than any activity is worth. At 1.0 nearly half the variance is lost. At the other end, 0.003 has almost three units active for a 4-number input, which is hardly sparse.

That leaves 0.03, 0.1 and 0.3, and the left half cannot choose between them. Penalty 0.03 looks excellent: 0.3% error, no dead units, about 2 of 24 units active. The right half says it recovered 2 features of 12. Penalty 0.3 has thirty times the error and is the only setting in that group that recovers everything.

Two things to take away. First, the measurable columns narrow the range and do not pick the winner; the trade-off between error and sparsity is a curve, and where to stand on it is a judgement that needs other evidence (do the units survive a change of seed, do their top and middling examples agree, does intervening on them behave as described). Second, look at the 1.0 row: by direction, all 12 features are still found, while 46.2% of the layer's variance is thrown away. A dictionary can contain the right directions and still be a poor account of the activations. Which failure matters more depends on what you want the dictionary for.

</details>
