These exercises practise the judgement that steering needs: what to measure before trusting a steering vector, what a direction can and cannot promise as a safeguard, and how the choice of examples and the choice between run-time and weight edits change the result.

## Exercise 1: The formal-tone vector

A team wants their support assistant to write more formally. They collect the model's activations at one layer for 200 formal replies and 200 casual replies, subtract the averages, and add the resulting vector during generation. At strength 4 the replies are clearly more formal, and the team ships it. A week later, users report three things: answers to long questions sometimes trail off into repeated phrases; the assistant has become worse at questions about refunds; and replies to very short messages ("thanks!") are oddly stiff. Explain each report using what the lesson measured, and list what the team should have measured before shipping.

<details>
<summary>Show answer</summary>

**Repeated phrases on long questions: too much strength, off-distribution.** In the lesson, strength 1.0 gave nearly the full effect and strength 4.0 gave no more effect and far more damage (odd/even fell to 37.2%). Steering pushes a layer into states the later layers never saw in training. In a language model the visible symptom of that is incoherent or repetitive text. The team chose a strength by looking at the effect alone.

**Worse at refunds: the vector carries more than "formal".** A difference of means captures everything that differs between the two sets. If the 200 formal replies came mostly from, say, billing and legal conversations and the casual ones from general chat, the vector also encodes topic. Adding it pushes the model about in topic space, which can damage exactly the subjects that were unevenly represented. This is the lesson's odd/even damage: the two groups of digits differed in parity as well as in size. The repair is the one in exercise 3: build the sets from matched pairs, the same content written formally and casually.

**Stiff replies to short messages: one strength does not suit every input.** At strength 0.5 the lesson's vector flipped 81% of images of 1 and 21% of images of 0. Inputs start at different distances from the boundary. A strength tuned on typical support questions over-steers inputs that were already near the formal side or that have little content to carry.

What to measure before shipping:

*   The effect and the damage together, across a range of strengths: formality, and separately answer quality on a broad set of ordinary tasks including each product area.
*   A random vector of the same length at the same layer, to confirm the effect is the direction and to see how much damage any push of that size does.
*   Results on held-out prompts that were not used to build the vector, including unusual ones (very short, very long, other topics).
*   A comparison with the plain alternatives: an instruction in the system prompt, or fine-tuning. A steered model is not a retrained model, and for a tone change the simpler tools may do better.

</details>

## Exercise 2: A direction as the only safeguard

A team finds a direction in their model's activations that separates, on their test set of 1,000 conversations, cases where the model states something it has been shown to be false from cases where it does not, with 94% accuracy. They propose two uses: (1) monitor the projection onto this direction in production and block any reply where it exceeds a threshold, as the product's only protection against the model misleading users; (2) remove the direction from the weights, "so the model can no longer deceive". Assess each proposal.

<details>
<summary>Show answer</summary>

**The monitor.** It is a reasonable thing to build and an unreasonable thing to rely on alone.

*   94% on the team's own test set means 6% errors there, in both directions: blocked honest replies and missed false ones. The lesson's monitor agreed with the label on 93.8% of held-out images, and that was with a property as clean as "greater than 4".
*   The direction was found with one set of examples. It is an average over them. Production conversations will include kinds of text the set did not, and nothing guarantees the direction means the same thing there. Lesson 87's warning applies too: the direction may be tracking something correlated with the labelled cases (a topic, a style, the presence of a correction earlier in the conversation) and not the thing itself.
*   It only detects what was looked for. The same outward behaviour could arise by a route that does not pass through this direction.

So: useful as one signal among several (alongside output checks, evaluation and human review), with its false-alarm and miss rates measured on realistic data and re-measured over time. Not a sole protection.

**Removing the direction.** The lesson's last table is the answer. Removing a direction made the network's own "greater than 4" answers fall to guessing, and a linear probe could no longer read the property, yet a small network trained on the edited layer read it at 98.0%. Suppression is not erasure. Applied here:

*   The claim "can no longer" is a claim of absence, which none of these methods can support. At most the team can say the behaviour dropped on the cases they tested.
*   The information needed for the behaviour is probably still present in other forms, and further training, or a differently worded prompt, may bring the behaviour back.
*   Removal has side effects (odd/even fell from 98.0% to 92.3% in the lesson) and here the direction may also be used for something desirable, such as recognising that a statement is false in order to correct it. That has to be measured.

A defensible plan: use the direction first as a research tool (does adding and removing it change the behaviour as predicted, against a random-direction control?), deploy the monitor as one layer of several, and treat removal as an experiment to be evaluated on behaviour, not as a guarantee.

</details>

## Exercise 3: A cleaner steering vector from balanced examples

Open the "Run it" tab and pick `exercise_3_balanced_steering_vector.py` from the file list. It rebuilds the lesson's network and steering vector and prints a comparison table in which the "balanced vector" is, for now, a copy of the lesson's vector. Complete the three TODOs to build a balanced vector: the step from low even digits to high even digits, averaged with the step from low odd digits to high odd digits. You are done when the first printed line shows the balanced vector's cosine with the parity direction close to zero, and the table's two halves differ. Before you run it, predict which column will change and which will stay the same.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

# --- The lesson's data and two-question network, in compact form --------------------
digits = load_digits()
rng = np.random.default_rng(0)
X = digits.data / 16.0
digit = digits.target
Y = np.column_stack([digit > 4, digit % 2 == 1]).astype(float)    # greater than 4? odd?
order = rng.permutation(len(digit))
train, test = order[:1200], order[1200:]
sizes = [64, 32, 16, 2]
LAYER = 1                                                         # we work on the first hidden layer


def forward(net, x, edit=None):
    """Every layer's activations. `edit` maps a layer number to a function that changes that layer."""
    acts = [x]
    for i, (W, b) in enumerate(net):
        z = acts[-1] @ W + b
        a = z if i == len(net) - 1 else np.maximum(z, 0)
        if edit and i + 1 in edit:
            a = edit[i + 1](a)
        acts.append(a)
    return acts


def train_network(x, y, steps=800, lr=0.01):
    r = np.random.default_rng(0)
    net = [[r.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)] for a, b in zip(sizes[:-1], sizes[1:])]
    m = [[np.zeros_like(p) for p in layer] for layer in net]
    v = [[np.zeros_like(p) for p in layer] for layer in net]
    r = np.random.default_rng(1)
    for step in range(1, steps + 1):
        idx = r.integers(0, len(x), 64)
        acts = forward(net, x[idx])
        delta = (1 / (1 + np.exp(-acts[-1])) - y[idx]) / len(idx)
        for i in reversed(range(len(net))):
            grads = [acts[i].T @ delta, delta.sum(axis=0)]
            if i > 0:
                delta = (delta @ net[i][0].T) * (acts[i] > 0)
            for j in range(2):
                m[i][j] = 0.9 * m[i][j] + 0.1 * grads[j]
                v[i][j] = 0.999 * v[i][j] + 0.001 * grads[j] ** 2
                net[i][j] -= lr * (m[i][j] / (1 - 0.9 ** step)) / (np.sqrt(v[i][j] / (1 - 0.999 ** step)) + 1e-8)
    return net


net = train_network(X[train], Y[train])
hidden = forward(net, X[train])[LAYER]                             # 1200 images x 32 units
is_high = Y[train][:, 0] == 1
steer = hidden[is_high].mean(axis=0) - hidden[~is_high].mean(axis=0)   # the lesson's steering vector

# The parity direction: odd images minus even images. Steering along THIS would flip odd/even.
is_odd = Y[train][:, 1] == 1
parity_dir = hidden[is_odd].mean(axis=0) - hidden[~is_odd].mean(axis=0)


def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


# A balanced steering vector: compare like with like, so that odd/even cancels out.
digit_mean = np.array([hidden[digit[train] == d].mean(axis=0) for d in range(10)])   # 10 digits x 32 units
even_part = digit_mean[[6, 8]].mean(axis=0) - digit_mean[[0, 2, 4]].mean(axis=0)     # even, high minus low
odd_part = digit_mean[[5, 7, 9]].mean(axis=0) - digit_mean[[1, 3]].mean(axis=0)      # odd, high minus low
balanced = 0.5 * even_part + 0.5 * odd_part

print(f"cosine with the parity direction:  lesson's vector {cosine(steer, parity_dir):+.2f},  "
      f"balanced vector {cosine(balanced, parity_dir):+.2f}")
print(f"lengths:  lesson's vector {np.linalg.norm(steer):.2f},  balanced vector {np.linalg.norm(balanced):.2f}")

low = test[digit[test] <= 4]
print(f"\non {len(low)} held-out images of digits 0 to 4")
print("             lesson's vector                        balanced vector")
print("strength   says 'greater than 4'   odd/even right   says 'greater than 4'   odd/even right")
for strength in (0.5, 1.0, 1.5, 2.0):
    cells = ""
    for direction in (steer, balanced):
        said = forward(net, X[low], {LAYER: lambda a: a + strength * direction})[-1] > 0
        cells += f"{said[:, 0].mean():>14.1%}{(said[:, 1] == Y[low][:, 1]).mean():>20.1%}      "
    print(f"{strength:>6}   {cells.rstrip()}")
```

```text
cosine with the parity direction:  lesson's vector +0.25,  balanced vector -0.03
lengths:  lesson's vector 1.65,  balanced vector 1.66

on 309 held-out images of digits 0 to 4
             lesson's vector                        balanced vector
strength   says 'greater than 4'   odd/even right   says 'greater than 4'   odd/even right
   0.5            48.2%               93.5%               47.2%               96.4%
   1.0            96.4%               81.2%               96.1%               93.2%
   1.5           100.0%               64.4%               99.7%               88.7%
   2.0           100.0%               47.9%              100.0%               81.9%
```

The lesson's vector has a cosine of +0.25 with the odd/even direction: a quarter of it, in that sense, points towards "odd". The balanced vector's cosine is -0.03. The two vectors have almost the same length and almost the same effect on the target (96.4% and 96.1% at strength 1.0). The difference is in the damage: at strength 1.0, odd/even stays at 93.2% instead of 81.2%, and at 2.0 it is 81.9% instead of 47.9%.

Two things to notice. Balancing fixed the confound we knew about and could label. The damage that remains (93.2% is still below the unsteered 97.4%) comes from differences between the groups that we did not balance, and on a real model you cannot list them all. And the improvement was only visible because we measured an unrelated behaviour. Judged by the target effect alone, the two vectors look identical.

</details>

## Exercise 4: From a run-time edit to a weight edit

Open the "Run it" tab and pick `exercise_4_edit_the_weights.py` from the file list. It removes the steering direction at run time, as in the lesson, and then runs an "edited" network whose weights are, for now, unchanged copies. Complete the three TODOs to write the removal into the weights of the next layer. You are done when the two removals give the same accuracies and the largest difference between their outputs is below one millionth. Then read the last two lines: how many weights changed, and what is the rank of the change?

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

# --- The lesson's data and two-question network, in compact form --------------------
digits = load_digits()
rng = np.random.default_rng(0)
X = digits.data / 16.0
digit = digits.target
Y = np.column_stack([digit > 4, digit % 2 == 1]).astype(float)    # greater than 4? odd?
order = rng.permutation(len(digit))
train, test = order[:1200], order[1200:]
sizes = [64, 32, 16, 2]
LAYER = 1                                                         # we work on the first hidden layer


def forward(net, x, edit=None):
    """Every layer's activations. `edit` maps a layer number to a function that changes that layer."""
    acts = [x]
    for i, (W, b) in enumerate(net):
        z = acts[-1] @ W + b
        a = z if i == len(net) - 1 else np.maximum(z, 0)
        if edit and i + 1 in edit:
            a = edit[i + 1](a)
        acts.append(a)
    return acts


def train_network(x, y, steps=800, lr=0.01):
    r = np.random.default_rng(0)
    net = [[r.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)] for a, b in zip(sizes[:-1], sizes[1:])]
    m = [[np.zeros_like(p) for p in layer] for layer in net]
    v = [[np.zeros_like(p) for p in layer] for layer in net]
    r = np.random.default_rng(1)
    for step in range(1, steps + 1):
        idx = r.integers(0, len(x), 64)
        acts = forward(net, x[idx])
        delta = (1 / (1 + np.exp(-acts[-1])) - y[idx]) / len(idx)
        for i in reversed(range(len(net))):
            grads = [acts[i].T @ delta, delta.sum(axis=0)]
            if i > 0:
                delta = (delta @ net[i][0].T) * (acts[i] > 0)
            for j in range(2):
                m[i][j] = 0.9 * m[i][j] + 0.1 * grads[j]
                v[i][j] = 0.999 * v[i][j] + 0.001 * grads[j] ** 2
                net[i][j] -= lr * (m[i][j] / (1 - 0.9 ** step)) / (np.sqrt(v[i][j] / (1 - 0.999 ** step)) + 1e-8)
    return net


net = train_network(X[train], Y[train])
hidden = forward(net, X[train])[LAYER]                             # 1200 images x 32 units
is_high = Y[train][:, 0] == 1
steer = hidden[is_high].mean(axis=0) - hidden[~is_high].mean(axis=0)   # the lesson's steering vector

unit = steer / np.linalg.norm(steer)
centre = hidden.mean(axis=0)


def report(name, outputs):
    right = (outputs > 0) == Y[test]
    print(f"{name:<34} greater than 4: {right[:, 0].mean():.1%}   odd or even: {right[:, 1].mean():.1%}")


# (a) Removal at run time, as in the lesson: an edit applied during the forward pass.
remove = lambda a: a - ((a - centre) @ unit)[:, None] * unit
hooked = forward(net, X[test], {LAYER: remove})[-1]

# (b) The same removal written into the weights of the NEXT layer, which is the only
#     reader of the hidden layer. That layer computes  a @ W + b.  After removal it would see
#         a - ((a - centre) @ unit) * unit   =   a @ P + (centre @ unit) * unit,
#     where P = I - outer(unit, unit) is the projection that deletes the direction. So:
W, b = net[LAYER]
P = np.eye(len(unit)) - np.outer(unit, unit)
W_edited = P @ W
b_edited = b + (centre @ unit) * (unit @ W)
edited_net = [net[0], [W_edited, b_edited], net[2]]
edited = forward(edited_net, X[test])[-1]                        # an ordinary forward pass, no edit

report("original network", forward(net, X[test])[-1])
report("direction removed at run time", hooked)
report("direction removed in the weights", edited)
print(f"\nlargest difference between the two removals: {np.abs(hooked - edited).max():.1e}")
change = W_edited - W
print(f"weights changed: {(np.abs(change) > 1e-12).sum()} of {W.size} entries of one matrix, "
      f"and the change has rank {np.linalg.matrix_rank(change)}")
print(f"size of the change relative to the matrix: {np.linalg.norm(change) / np.linalg.norm(W):.1%}")
```

```text
original network                   greater than 4: 97.7%   odd or even: 98.0%
direction removed at run time      greater than 4: 49.4%   odd or even: 92.3%
direction removed in the weights   greater than 4: 49.4%   odd or even: 92.3%

largest difference between the two removals: 1.8e-14
weights changed: 352 of 512 entries of one matrix, and the change has rank 1
size of the change relative to the matrix: 57.1%
```

The edited network needs no hook: an ordinary forward pass now gives the same outputs as the run-time removal, to within rounding (1.8e-14). The behaviour change has become part of the model.

The change to the weight matrix has **rank 1**. In Lesson 51's terms it is a single direction's worth of change: every edited row moved along one shared pattern. Published methods that edit facts or remove behaviours in large models also work with low-rank changes to chosen weight matrices, which is why they can be applied without retraining.

Rank one does not mean small. The change is 57.1% of the size of the matrix, because the direction we removed was one the next layer leaned on heavily. And everything the lesson said about removal still applies to the edited weights: "greater than 4" has fallen to guessing, odd/even has lost a few points as a side effect, and the information is still in the hidden layer for anything that is trained to read it. A weight edit is permanent in a way a hook is not, so it deserves more testing before use, not less.

</details>
