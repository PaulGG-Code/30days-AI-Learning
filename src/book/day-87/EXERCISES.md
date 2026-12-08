These exercises practise judging what a probing result is worth: which comparisons it needs, what the right baseline is, and what happens to a network's insides when the task changes.

## Exercise 1: The sports feature

A team records the activations of layer 12 of a language model on 2,000 sentences, half about sport and half not. A linear probe trained on 1,600 of them predicts "about sport" with 94% accuracy on the other 400. The layer has 4,096 activations per sentence. The team's report says: "The model has learned a sports feature at layer 12 and uses it to write about sport." List what is missing before either half of that sentence can be accepted, and say what result from each missing check would weaken the claim.

<details>
<summary>Show answer</summary>

The 94% supports one statement only: whether a sentence is about sport can be read linearly from layer 12. Everything else in the report needs more.

**"Has learned"** needs baselines, because the probe may be doing the work or the input may already contain the answer:

*   **The input baseline.** Sport sentences contain words like "goal", "match" and "league". Train the same probe on the model's input embeddings, or on a plain bag of words. If that also scores about 94%, the layer has merely not destroyed what was in the words.
*   **A randomly initialised model.** In the lesson, random weights left the digit readable at 83%. If a never-trained copy gives a similar score, training did not build this.
*   **A control for the probe's capacity.** The probe has 4,096 weights per class and 1,600 examples: more weights than examples. Such a probe can fit arbitrary labels on its training set. Scoring on 400 held-out sentences helps, but a control task (labels that are random but memorisable, such as a random label per topic word) shows how much a probe of this size gets without any real structure. High control accuracy means low selectivity.
*   **Other layers.** If every layer from the first gives 94%, layer 12 is not special.
*   **Tangled properties.** Sport sentences may be shorter, more often in the present tense, or from different sources. The probe may be reading one of those.

**"Uses it"** cannot be supported by any probe. Reading is observation. The lesson's stamp was readable at 81% and changing it altered 1.8% of answers. To claim use, the team must intervene: remove or shift that direction in layer 12 during a forward pass and show that the model's writing about sport changes while other writing does not. That is the subject of Lessons 89 and 90.

</details>

## Exercise 2: Twenty-five per cent, against a chance of ten

In the lesson's table, a probe on the trained network's **output** (a single number) reads the digit with 24.8% accuracy. Guessing one of ten digits scores 10%. A colleague says: "Even the output neuron knows which digit it is, at two and a half times chance." Work out what a probe could score on the digit if the output carried the yes/no answer and nothing else, and then judge the claim. Use the untrained network's output row as well.

<details>
<summary>Show answer</summary>

Suppose the output told you only "greater than 4" or "not". Each answer rules out five of the ten digits. The best strategy is then to name the most common digit on the indicated side, which is right about one time in five: roughly **20%**, since the ten digits are about equally common. So a probe can reach about 20% on the digit from a number that contains nothing except the task's answer. Chance for ten classes is the wrong baseline, because the task label and the digit are tied together.

The remaining few points have an ordinary explanation too. The output is not just a yes or a no: it is a number whose size varies. If the network is typically more confident about 0s than about 4s, the size of the output separates those digits a little, and a probe can use that.

The untrained network settles it. Its output is one random weighted sum of the image, it has learned nothing, and the probe still reads the digit from it at 23.6%. Any single number computed from the image tends to differ between digits. So 24.8% shows that the output is correlated with the digit, which it must be, since the digit determines the right answer. It does not show a representation of digit identity at the output.

The general habit: before being impressed by a probe score, ask what score the probe would get from the things you already know are there.

</details>

## Exercise 3: A property of your own, and a control for it

Open the "Run it" tab and pick `exercise_3_loop_and_control.py` from the file list. It trains the lesson's network and prints a table with placeholder zeros. Complete the TODOs: build the labels for a new property, "the digit's shape contains a closed loop" (0, 6, 8 and 9), probe every layer for it, and then probe every layer for five meaningless control properties, each "is the digit in this random set of four?". You are done when the table shows the loop accuracy, the average control accuracy and their difference (the selectivity) for all five layers. Before you run it, predict: will "loop" be easier to read than a random set of four digits?

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

# --- The lesson's data, network and probe, in compact form --------------------------
digits = load_digits()
rng = np.random.default_rng(0)
n = len(digits.target)
stamp = rng.integers(0, 2, n)                        # the extra 65th pixel: a random corner mark
X = np.column_stack([digits.data / 16.0, stamp])
digit = digits.target
task = (digit > 4).astype(int)
order = rng.permutation(n)
train, test = order[:1200], order[1200:]
sizes = [65, 32, 16, 8, 1]
layer_names = ["input", "hidden 1", "hidden 2", "hidden 3", "output"]


def init_network(seed):
    r = np.random.default_rng(seed)
    return [[r.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)] for a, b in zip(sizes[:-1], sizes[1:])]


def forward(net, x):
    acts = [x]
    for i, (W, b) in enumerate(net):
        z = acts[-1] @ W + b
        acts.append(z if i == len(net) - 1 else np.maximum(z, 0))
    return acts


def train_network(net, x, y, steps=600, lr=0.01):
    m = [[np.zeros_like(p) for p in layer] for layer in net]
    v = [[np.zeros_like(p) for p in layer] for layer in net]
    r = np.random.default_rng(1)
    for step in range(1, steps + 1):
        idx = r.integers(0, len(x), 64)
        acts = forward(net, x[idx])
        p = 1 / (1 + np.exp(-acts[-1][:, 0]))
        delta = ((p - y[idx]) / len(idx))[:, None]
        for i in reversed(range(len(net))):
            grads = [acts[i].T @ delta, delta.sum(axis=0)]
            if i > 0:
                delta = (delta @ net[i][0].T) * (acts[i] > 0)
            for j in range(2):
                m[i][j] = 0.9 * m[i][j] + 0.1 * grads[j]
                v[i][j] = 0.999 * v[i][j] + 0.001 * grads[j] ** 2
                net[i][j] -= lr * (m[i][j] / (1 - 0.9 ** step)) / (np.sqrt(v[i][j] / (1 - 0.999 ** step)) + 1e-8)
    return net


def probe_accuracy(acts_train, acts_test, labels, steps=150, lr=1.0, l2=1e-3):
    """Fit a linear probe on the training images, return its accuracy on the held-out images."""
    mean, std = acts_train.mean(axis=0), acts_train.std(axis=0) + 1e-6
    a, a_test = (acts_train - mean) / std, (acts_test - mean) / std
    n_classes = labels.max() + 1
    W, b = np.zeros((a.shape[1], n_classes)), np.zeros(n_classes)
    onehot = np.eye(n_classes)[labels[train]]
    for _ in range(steps):
        scores = a @ W + b
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        g = (p - onehot) / len(a)
        W -= lr * (a.T @ g + l2 * W)
        b -= lr * g.sum(axis=0)
    return ((a_test @ W + b).argmax(axis=1) == labels[test]).mean()


trained = train_network(init_network(0), X[train], task[train].astype(float))
acts_train, acts_test = forward(trained, X[train]), forward(trained, X[test])

# The property: digits whose shape contains a closed loop.
loop = np.isin(digit, [0, 6, 8, 9]).astype(int)

# The control: five properties with the same structure and no meaning,
# each one "is the digit in this random set of four?".
control_sets = [np.random.default_rng(k).choice(10, 4, replace=False) for k in range(5)]
print("control sets:", [sorted(int(d) for d in s) for s in control_sets])

print(f"\n{'layer':<10}{'loop':>8}{'control':>9}{'selectivity':>13}")
for layer in range(len(sizes)):
    loop_acc = probe_accuracy(acts_train[layer], acts_test[layer], loop)
    control_acc = np.mean([probe_accuracy(acts_train[layer], acts_test[layer], np.isin(digit, s).astype(int))
                           for s in control_sets])
    print(f"{layer_names[layer]:<10}{loop_acc:>8.1%}{control_acc:>9.1%}{loop_acc - control_acc:>+13.1%}")
```

```text
control sets: [[2, 4, 5, 7], [3, 4, 6, 9], [0, 2, 5, 9], [0, 1, 2, 5], [5, 7, 8, 9]]

layer         loop  control  selectivity
input        92.8%    91.2%        +1.6%
hidden 1     93.1%    91.5%        +1.6%
hidden 2     89.4%    87.2%        +2.2%
hidden 3     76.7%    78.1%        -1.4%
output       66.2%    65.6%        +0.6%
```

A probe reads "has a loop" from hidden 1 at 93.1%, which sounds like a finding. The control removes it: five arbitrary sets of four digits are read at 91.5% on average, and the selectivity stays within about two points of zero at every layer. The probe is not detecting loops. It is separating clusters of digits, and any grouping of those clusters can be read about equally well. A property that is a function of something the layer already separates will always be "found", whether or not it means anything to the network.

</details>

## Exercise 4: Change the task, and watch what the network keeps

Open the "Run it" tab and pick `exercise_4_task_decides_what_is_kept.py` from the file list. It trains the lesson's network (network A) and prints how readable the stamp and "greater than 4" are at each layer. Complete the TODOs to train network B on a task that needs the stamp: the label is "greater than 4", flipped whenever the image is stamped. Then extend the table to show both networks and three probes: the stamp, "greater than 4", and the flipped label. You are done when network B scores above 95% on its own task and the table has six columns of numbers. Look for three things: how far the stamp survives in each network, where the flipped label first becomes readable, and what happens to "greater than 4" at the end of network B.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

# --- The lesson's data, network and probe, in compact form --------------------------
digits = load_digits()
rng = np.random.default_rng(0)
n = len(digits.target)
stamp = rng.integers(0, 2, n)                        # the extra 65th pixel: a random corner mark
X = np.column_stack([digits.data / 16.0, stamp])
digit = digits.target
task = (digit > 4).astype(int)
order = rng.permutation(n)
train, test = order[:1200], order[1200:]
sizes = [65, 32, 16, 8, 1]
layer_names = ["input", "hidden 1", "hidden 2", "hidden 3", "output"]


def init_network(seed):
    r = np.random.default_rng(seed)
    return [[r.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)] for a, b in zip(sizes[:-1], sizes[1:])]


def forward(net, x):
    acts = [x]
    for i, (W, b) in enumerate(net):
        z = acts[-1] @ W + b
        acts.append(z if i == len(net) - 1 else np.maximum(z, 0))
    return acts


def train_network(net, x, y, steps=600, lr=0.01):
    m = [[np.zeros_like(p) for p in layer] for layer in net]
    v = [[np.zeros_like(p) for p in layer] for layer in net]
    r = np.random.default_rng(1)
    for step in range(1, steps + 1):
        idx = r.integers(0, len(x), 64)
        acts = forward(net, x[idx])
        p = 1 / (1 + np.exp(-acts[-1][:, 0]))
        delta = ((p - y[idx]) / len(idx))[:, None]
        for i in reversed(range(len(net))):
            grads = [acts[i].T @ delta, delta.sum(axis=0)]
            if i > 0:
                delta = (delta @ net[i][0].T) * (acts[i] > 0)
            for j in range(2):
                m[i][j] = 0.9 * m[i][j] + 0.1 * grads[j]
                v[i][j] = 0.999 * v[i][j] + 0.001 * grads[j] ** 2
                net[i][j] -= lr * (m[i][j] / (1 - 0.9 ** step)) / (np.sqrt(v[i][j] / (1 - 0.999 ** step)) + 1e-8)
    return net


def probe_accuracy(acts_train, acts_test, labels, steps=150, lr=1.0, l2=1e-3):
    """Fit a linear probe on the training images, return its accuracy on the held-out images."""
    mean, std = acts_train.mean(axis=0), acts_train.std(axis=0) + 1e-6
    a, a_test = (acts_train - mean) / std, (acts_test - mean) / std
    n_classes = labels.max() + 1
    W, b = np.zeros((a.shape[1], n_classes)), np.zeros(n_classes)
    onehot = np.eye(n_classes)[labels[train]]
    for _ in range(steps):
        scores = a @ W + b
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        g = (p - onehot) / len(a)
        W -= lr * (a.T @ g + l2 * W)
        b -= lr * g.sum(axis=0)
    return ((a_test @ W + b).argmax(axis=1) == labels[test]).mean()


# Network A: the lesson's task. The stamp is irrelevant to it.
net_a = train_network(init_network(0), X[train], task[train].astype(float))

# Network B: same data, same shape, same starting weights, but the label is
# "greater than 4" XOR "stamped". Now the answer cannot be given without the stamp.
flipped_task = task ^ stamp
net_b = train_network(init_network(0), X[train], flipped_task[train].astype(float), steps=1500)

for name, net, labels in (("A (greater than 4)", net_a, task), ("B (greater than 4, flipped by the stamp)", net_b, flipped_task)):
    guess = forward(net, X[test])[-1][:, 0] > 0
    print(f"network {name}: accuracy on its own task {(guess == labels[test]).mean():.1%}")

print(f"\n{'':<10}{'--- network A ---':>28}{'--- network B ---':>30}")
print(f"{'layer':<10}{'stamp':>9}{'gt4':>9}{'flipped':>10}{'stamp':>12}{'gt4':>9}{'flipped':>9}")
activations = [(forward(net, X[train]), forward(net, X[test])) for net in (net_a, net_b)]
for layer in range(len(sizes)):
    row = f"{layer_names[layer]:<10}"
    for acts_train, acts_test in activations:
        scores = [probe_accuracy(acts_train[layer], acts_test[layer], labels) for labels in (stamp, task, flipped_task)]
        row += "".join(f"{s:>9.1%}" for s in scores) + "   "
    print(row.rstrip())
```

```text
network A (greater than 4): accuracy on its own task 97.7%
network B (greater than 4, flipped by the stamp): accuracy on its own task 97.3%

                     --- network A ---             --- network B ---
layer         stamp      gt4   flipped       stamp      gt4  flipped
input        100.0%    89.8%    51.4%      100.0%    89.8%    51.4%
hidden 1      81.2%    96.6%    53.6%      100.0%    95.8%    81.9%
hidden 2      61.5%    97.8%    47.1%      100.0%    95.3%    97.3%
hidden 3      53.1%    97.5%    47.6%       91.0%    86.4%    97.5%
output        46.9%    97.8%    49.6%       49.7%    54.3%    97.3%
```

Three things to read off:

*   **The task decides what is kept.** In network A the stamp fades to guessing by hidden 3. In network B, with the same data, shape and starting weights, it is perfectly readable through hidden 2 and still at 91.0% in hidden 3, because the answer cannot be computed without it.
*   **You can watch a computation happen.** The flipped label is unreadable from the input (51.4%): no straight cut through pixel space separates it, because it depends on two things jointly. It becomes readable at hidden 1 (81.9%) and fully so at hidden 2 (97.3%). Somewhere in those two layers network B combines its two ingredients.
*   **Ingredients are dropped once used.** In network B, "greater than 4" is readable at about 95% up to hidden 2, falls to 86.4% at hidden 3 and to 54.3% at the output. Once the combined answer exists, the layers stop carrying its parts.

Note what the probes did and did not show. They located where information appears and disappears. They did not show which units compute the combination or how. For that you have to intervene, which is Lesson 89.

</details>
