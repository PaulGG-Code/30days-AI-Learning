These exercises practise designing and reading interventions: what a negative ablation result does and does not show, how the choice of corrupted input decides what patching can find, and tracing the circuit in a model you have not seen.

## Exercise 1: "No head matters"

A team studies how a 12-layer model with 12 attention heads per layer does a date-arithmetic task. They zero-ablate each of the 144 heads in turn and measure accuracy on 500 prompts. No single ablation lowers accuracy by more than one percentage point. Their draft says: "Attention heads are not involved in this task; the computation must happen in the MLP layers." Give three reasons, each grounded in this lesson's results, why the evidence does not support that, and say what experiments you would run instead.

<details>
<summary>Show answer</summary>

**Redundancy.** In the lesson, removing head 0 left accuracy at 100.0% and removing head 1 cost a few points, yet removing both dropped it to 17.1%. If two or more heads each carry enough to get the answer right, single ablations show nothing. With 144 heads the chance of that is higher, and large models have also been reported to contain backup components that take over when a main one is removed. "No single head matters" and "heads do not matter" are different statements.

**The measure saturates.** Accuracy only changes when an answer flips. In the lesson, head 0 carried about 41% of the logit gap and its removal changed no answers; only the probability of the right answer (0.972) hinted at it. A head could be supplying a large share of the model's confidence without any ablation moving accuracy by a point.

**Zero-ablation is a blunt instrument, in both directions.** A zero may be a value later layers never see, so effects can come from strangeness, and absences of effect are no easier to interpret. Mean-ablation, or replacing the head's output with its output on a different prompt, is cleaner.

And the conclusion does not follow even if heads were cleared: showing that A is not necessary is not evidence that B is responsible. The MLP claim needs its own experiment.

What to run instead:

*   Activation patching with a logit-gap measure: pair each prompt with a corrupted version whose correct answer differs (for example, one date changed), patch each head's output from the clean run into the corrupted run, and rank heads by the share restored. This gives each head a share even when it is redundant.
*   Group ablations: remove the top few heads from that ranking together, and all heads in a layer together.
*   The same patching on the MLP layers, so that the positive claim is tested and not assumed.
*   A second kind of corruption, to see whether the ranking survives.

</details>

## Exercise 2: Choosing the corrupted prompt

You want to understand how a language model completes "The capital of France is" with "Paris". You will patch activations from this clean prompt into a corrupted run. Three corrupted prompts are proposed:

*   (a) "The capital of Germany is"
*   (b) the clean prompt with every token's embedding replaced by random noise
*   (c) "The language of France is"

For each, say what the patching experiment would and would not be able to localise, using the two corruptions in the lesson as your guide. Which would you run first?

<details>
<summary>Show answer</summary>

Patching finds the components that carry the **difference** between the clean and corrupted inputs. So ask of each proposal: what differs?

**(a) changes the country and keeps the question.** Clean and corrupted runs agree on "we are being asked for a capital" and differ on which country. Patching will highlight the places where the identity of the country, and what follows from it, is carried: the country token's position in early layers, and whatever moves that information to the final position. It will not highlight components that work out that a capital is wanted, because those behave the same in both runs. This is the analogue of the lesson's corruption A (same pointer, different letter), where patching attention patterns restored 0.3%: the machinery that was the same in both runs was invisible.

**(c) changes the question and keeps the country.** Now the runs agree on France and differ on what is being asked about it. Patching highlights where "capital" as opposed to "language" is carried and how it selects which fact about France to produce. Components that simply represent France will not show up. This is the analogue of corruption B (same letters, pointer moved).

**(b) changes everything.** Every component differs between the runs, so nearly every early patch restores something and the result localises little. Worse, noise embeddings are unlike anything the model saw in training, so the corrupted run is partly a measurement of how the model behaves on nonsense. It can still be useful as a coarse first map of which layers and positions matter at all, and published work has used corruptions of this kind, but its results are the hardest to interpret.

Run (a) first: it is the cleanest test of the most specific question (where does the fact come from?), the corrupted prompt is an ordinary sentence, and the correct answers ("Paris" against "Berlin") give a natural logit gap to measure. Then run (c), and expect it to implicate different components. If you report only one, say which, because a reader who assumes the other will misread your circuit.

</details>

## Exercise 3: Find the circuit in a model you have not seen

Open the "Run it" tab and pick `exercise_3_find_the_circuit.py` from the file list. It trains a new model on the pointer task, with four heads and a different seed, and prints each head's average attention on the pointed-to letter. Its `mean_ablate()` is a placeholder that removes nothing. Complete the TODOs: write the mean-ablation, then remove every pair of heads and find the most damaging pair. You can tell your `mean_ablate()` works when "all four removed" falls from 100.0% to about guessing. You are done when the script names the most damaging pair and shows the accuracy with only that pair left in place. Before running the pairs, write down which heads you expect to matter from the attention figures alone.

<details>
<summary>Show answer</summary>

```python
import numpy as np

# --- The lesson's pointer task and attention model, in compact form -----------------
letters = "abcdefgh"
N = 6                          # letters per sequence
T = N + 1                      # 6 letters, then one pointer token
n_letters = len(letters)
vocab_size = n_letters + N     # 8 letters + 6 pointer tokens ("1" .. "6")
d_model, n_heads, d_key = 16, 4, 8            # FOUR heads this time


def make_batch(rng, batch_size):
    """Six random letters, then a pointer. The answer is the letter the pointer points to."""
    seq = rng.integers(0, n_letters, (batch_size, N))
    pointer = rng.integers(0, N, batch_size)
    return np.concatenate([seq, n_letters + pointer[:, None]], axis=1), seq[np.arange(batch_size), pointer]


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def init_params(rng):
    scale = d_model ** -0.5
    return {
        "tok": rng.normal(0, 0.5, (vocab_size, d_model)),
        "pos": rng.normal(0, 0.5, (T, d_model)),
        "Wq": rng.normal(0, scale, (n_heads, d_model, d_key)),
        "Wk": rng.normal(0, scale, (n_heads, d_model, d_key)),
        "Wv": rng.normal(0, scale, (n_heads, d_model, d_model)),
        "Wout": rng.normal(0, scale, (d_model, n_letters)),
    }


def forward(p, x, edit=None):
    """Logits and a cache. `edit` maps a site name ("embed", "pattern", "head_out") to a function
    that replaces that activation in the middle of the forward pass."""
    cache = {}

    def site(name, value):
        if edit and name in edit:
            value = edit[name](value)
        cache[name] = value
        return value

    X = site("embed", p["tok"][x] + p["pos"])                    # (batch, 7, d_model)
    last = X[:, -1]                                              # the pointer position asks the question
    q = last @ p["Wq"]                                           # (heads, batch, d_key)
    K = X @ p["Wk"][:, None]                                     # (heads, batch, 7, d_key)
    A = site("pattern", softmax((K @ q[..., None])[..., 0] / np.sqrt(d_key)))   # (heads, batch, 7)
    mix = (A[:, :, None, :] @ X)[:, :, 0]                        # attention-weighted average of X
    out = site("head_out", mix @ p["Wv"])                        # (heads, batch, d_model)
    resid = last + out.sum(axis=0)
    cache.update(X=X, last=last, q=q, K=K, A=A, mix=mix, resid=resid)
    return resid @ p["Wout"], cache


def loss_and_grads(p, x, y):
    logits, c = forward(p, x)
    rows = np.arange(len(x))
    probs = softmax(logits)
    loss = -np.log(probs[rows, y]).mean()
    probs[rows, y] -= 1
    dlogits = probs / len(x)
    g = {"Wout": c["resid"].T @ dlogits}
    dresid = dlogits @ p["Wout"].T
    g["Wv"] = c["mix"].transpose(0, 2, 1) @ dresid
    dmix = dresid @ p["Wv"].transpose(0, 2, 1)
    dA = (c["X"] @ dmix[..., None])[..., 0]
    dX = (c["A"][..., None] * dmix[:, :, None, :]).sum(axis=0)
    dscores = c["A"] * (dA - (dA * c["A"]).sum(axis=-1, keepdims=True)) / np.sqrt(d_key)
    dq = (dscores[:, :, None, :] @ c["K"])[:, :, 0]
    dK = dscores[..., None] * c["q"][:, :, None, :]
    g["Wq"] = c["last"].T @ dq
    g["Wk"] = (c["X"].transpose(0, 2, 1) @ dK).sum(axis=1)
    dX += (dK @ p["Wk"][:, None].transpose(0, 1, 3, 2)).sum(axis=0)
    dX[:, -1] += dresid + (dq @ p["Wq"].transpose(0, 2, 1)).sum(axis=0)
    g["pos"] = dX.sum(axis=0)
    g["tok"] = np.zeros_like(p["tok"])
    np.add.at(g["tok"], x, dX)
    return loss, g


# --- Train a NEW model: four heads and a different random seed from the lesson ------
rng = np.random.default_rng(7)
params = init_params(rng)
for step in range(800):
    xb, yb = make_batch(rng, 32)
    _, grads = loss_and_grads(params, xb, yb)
    for name in params:
        params[name] -= 1.0 * grads[name]

# 1,000 test sequences with six different letters each
test_rng = np.random.default_rng(99)
n_test = 1000
rows = np.arange(n_test)
seq = np.argsort(test_rng.random((n_test, n_letters)), axis=1)[:, :N]
pointer = test_rng.integers(0, N, n_test)
x = np.concatenate([seq, n_letters + pointer[:, None]], axis=1)
y = seq[rows, pointer]
logits, clean = forward(params, x)
print(f"accuracy with nothing removed: {(logits.argmax(axis=1) == y).mean():.1%}")
on_target = clean["pattern"][:, rows, pointer].mean(axis=1)
print("average attention on the pointed-to letter: " + ", ".join(f"head {h}: {on_target[h]:.2f}" for h in range(n_heads)))


def mean_ablate(heads):
    """Replace the output of each head in `heads` by its average over the test inputs. Return the accuracy."""
    def edit(out):
        out = out.copy()
        for h in heads:
            out[h] = out[h].mean(axis=0)
        return out
    ablated, _ = forward(params, x, {"head_out": edit})
    return (ablated.argmax(axis=1) == y).mean()


print("\none head removed:")
single = [mean_ablate([h]) for h in range(n_heads)]
for h in range(n_heads):
    print(f"  head {h}: accuracy {single[h]:.1%}")
print(f"all four removed: accuracy {mean_ablate(range(n_heads)):.1%}  (guessing: 12.5%)")

print("\ntwo heads removed:")
worst_pair, worst_acc = None, 1.0
for a in range(n_heads):
    for b in range(a + 1, n_heads):
        acc = mean_ablate([a, b])
        print(f"  heads {a} and {b}: accuracy {acc:.1%}")
        if acc < worst_acc:
            worst_pair, worst_acc = (a, b), acc

print(f"\nmost damaging pair: heads {worst_pair[0]} and {worst_pair[1]} ({worst_acc:.1%})")
others = [h for h in range(n_heads) if h not in worst_pair]
print(f"only heads {others[0]} and {others[1]} left: accuracy {worst_acc:.1%};  "
      f"only heads {worst_pair[0]} and {worst_pair[1]} left: accuracy {mean_ablate(others):.1%}")
```

```text
accuracy with nothing removed: 100.0%
average attention on the pointed-to letter: head 0: 0.92, head 1: 0.24, head 2: 0.87, head 3: 0.57

one head removed:
  head 0: accuracy 100.0%
  head 1: accuracy 100.0%
  head 2: accuracy 100.0%
  head 3: accuracy 100.0%
all four removed: accuracy 12.8%  (guessing: 12.5%)

two heads removed:
  heads 0 and 1: accuracy 99.7%
  heads 0 and 2: accuracy 47.2%
  heads 0 and 3: accuracy 96.8%
  heads 1 and 2: accuracy 100.0%
  heads 1 and 3: accuracy 100.0%
  heads 2 and 3: accuracy 96.9%

most damaging pair: heads 0 and 2 (47.2%)
only heads 1 and 3 left: accuracy 47.2%;  only heads 0 and 2 left: accuracy 100.0%
```

Removed one at a time, no head matters at all: four results of 100.0%. Had the experiment stopped there, it would have "shown" that the model does not need its attention heads, while removing all four leaves it guessing.

The pairs tell the story. Removing heads 0 and 2 together drops accuracy to 47.2%; every other pair leaves it above 96%. Heads 0 and 2 are the main route and each fully covers for the other. With only those two in place, accuracy is 100.0%.

Notice also that 47.2% is far above guessing. With heads 0 and 2 gone, heads 1 and 3 still get nearly half the answers right. Head 3 puts 0.57 of its attention on the right letter and is a partial third route. So the honest description is not "the circuit is heads 0 and 2" but "heads 0 and 2 are each sufficient, and head 3 carries a weaker copy". Real circuits are usually like this: a main path and a fringe, with the boundary a matter of how much of the behaviour you want to account for.

</details>

## Exercise 4: Measure each head's share with activation patching

Open the "Run it" tab and pick `exercise_4_patch_each_head.py` from the file list. It trains the same four-head model as exercise 3 and builds the lesson's two corruptions. Its `restored()` is a placeholder that returns 0. Complete the TODOs: write the patch, extend the table to four columns (each head's output and each head's attention pattern, under corruption A and under corruption B), and rank the heads by share and by attention. You are done when the four output shares under corruption A add up to 100%, and you can say how much of the answer head 3 carries.

<details>
<summary>Show answer</summary>

```python
import numpy as np

# --- The lesson's pointer task and attention model, in compact form -----------------
letters = "abcdefgh"
N = 6                          # letters per sequence
T = N + 1                      # 6 letters, then one pointer token
n_letters = len(letters)
vocab_size = n_letters + N     # 8 letters + 6 pointer tokens ("1" .. "6")
d_model, n_heads, d_key = 16, 4, 8            # FOUR heads this time


def make_batch(rng, batch_size):
    """Six random letters, then a pointer. The answer is the letter the pointer points to."""
    seq = rng.integers(0, n_letters, (batch_size, N))
    pointer = rng.integers(0, N, batch_size)
    return np.concatenate([seq, n_letters + pointer[:, None]], axis=1), seq[np.arange(batch_size), pointer]


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def init_params(rng):
    scale = d_model ** -0.5
    return {
        "tok": rng.normal(0, 0.5, (vocab_size, d_model)),
        "pos": rng.normal(0, 0.5, (T, d_model)),
        "Wq": rng.normal(0, scale, (n_heads, d_model, d_key)),
        "Wk": rng.normal(0, scale, (n_heads, d_model, d_key)),
        "Wv": rng.normal(0, scale, (n_heads, d_model, d_model)),
        "Wout": rng.normal(0, scale, (d_model, n_letters)),
    }


def forward(p, x, edit=None):
    """Logits and a cache. `edit` maps a site name ("embed", "pattern", "head_out") to a function
    that replaces that activation in the middle of the forward pass."""
    cache = {}

    def site(name, value):
        if edit and name in edit:
            value = edit[name](value)
        cache[name] = value
        return value

    X = site("embed", p["tok"][x] + p["pos"])                    # (batch, 7, d_model)
    last = X[:, -1]                                              # the pointer position asks the question
    q = last @ p["Wq"]                                           # (heads, batch, d_key)
    K = X @ p["Wk"][:, None]                                     # (heads, batch, 7, d_key)
    A = site("pattern", softmax((K @ q[..., None])[..., 0] / np.sqrt(d_key)))   # (heads, batch, 7)
    mix = (A[:, :, None, :] @ X)[:, :, 0]                        # attention-weighted average of X
    out = site("head_out", mix @ p["Wv"])                        # (heads, batch, d_model)
    resid = last + out.sum(axis=0)
    cache.update(X=X, last=last, q=q, K=K, A=A, mix=mix, resid=resid)
    return resid @ p["Wout"], cache


def loss_and_grads(p, x, y):
    logits, c = forward(p, x)
    rows = np.arange(len(x))
    probs = softmax(logits)
    loss = -np.log(probs[rows, y]).mean()
    probs[rows, y] -= 1
    dlogits = probs / len(x)
    g = {"Wout": c["resid"].T @ dlogits}
    dresid = dlogits @ p["Wout"].T
    g["Wv"] = c["mix"].transpose(0, 2, 1) @ dresid
    dmix = dresid @ p["Wv"].transpose(0, 2, 1)
    dA = (c["X"] @ dmix[..., None])[..., 0]
    dX = (c["A"][..., None] * dmix[:, :, None, :]).sum(axis=0)
    dscores = c["A"] * (dA - (dA * c["A"]).sum(axis=-1, keepdims=True)) / np.sqrt(d_key)
    dq = (dscores[:, :, None, :] @ c["K"])[:, :, 0]
    dK = dscores[..., None] * c["q"][:, :, None, :]
    g["Wq"] = c["last"].T @ dq
    g["Wk"] = (c["X"].transpose(0, 2, 1) @ dK).sum(axis=1)
    dX += (dK @ p["Wk"][:, None].transpose(0, 1, 3, 2)).sum(axis=0)
    dX[:, -1] += dresid + (dq @ p["Wq"].transpose(0, 2, 1)).sum(axis=0)
    g["pos"] = dX.sum(axis=0)
    g["tok"] = np.zeros_like(p["tok"])
    np.add.at(g["tok"], x, dX)
    return loss, g


# --- Train a NEW model: four heads and a different random seed from the lesson ------
rng = np.random.default_rng(7)
params = init_params(rng)
for step in range(800):
    xb, yb = make_batch(rng, 32)
    _, grads = loss_and_grads(params, xb, yb)
    for name in params:
        params[name] -= 1.0 * grads[name]

# 1,000 test sequences with six different letters each
test_rng = np.random.default_rng(99)
n_test = 1000
rows = np.arange(n_test)
seq = np.argsort(test_rng.random((n_test, n_letters)), axis=1)[:, :N]
pointer = test_rng.integers(0, N, n_test)
x = np.concatenate([seq, n_letters + pointer[:, None]], axis=1)
y = seq[rows, pointer]
logits, clean = forward(params, x)
print(f"accuracy with nothing removed: {(logits.argmax(axis=1) == y).mean():.1%}")
on_target = clean["pattern"][:, rows, pointer].mean(axis=1)
print("average attention on the pointed-to letter: " + ", ".join(f"head {h}: {on_target[h]:.2f}" for h in range(n_heads)))

# Corruption A: same pointer, a different letter at the pointed-to position.
x_a = x.copy()
x_a[rows, pointer] = (y + test_rng.integers(1, n_letters, n_test)) % n_letters
# Corruption B: same letters, the pointer moved somewhere else.
x_b = x.copy()
x_b[:, -1] = n_letters + (pointer + test_rng.integers(1, N, n_test)) % N


def restored(x_corrupt, site, heads):
    """Run the corrupted input with the clean activation of `heads` at `site` patched in.
    Return the share of the clean behaviour that comes back (0 = corrupted run, 1 = clean run)."""
    y_corrupt = x_corrupt[rows, x_corrupt[:, -1] - n_letters]
    gap = lambda lg: (lg[rows, y] - lg[rows, y_corrupt]).mean()
    low, high = gap(forward(params, x_corrupt)[0]), gap(logits)

    def edit(value):
        value = value.copy()
        value[heads] = clean[site][heads]
        return value
    return (gap(forward(params, x_corrupt, {site: edit})[0]) - low) / (high - low)


print("\n         corruption A (letter changed)      corruption B (pointer changed)")
print("         output patched   pattern patched   output patched   pattern patched")
total = 0.0
for h in range(n_heads):
    scores = [restored(xc, site, [h]) for xc in (x_a, x_b) for site in ("head_out", "pattern")]
    total += scores[0]
    print(f"head {h}  " + "".join(f"{s:>12.1%}      " for s in scores).rstrip())
print(f"\nthe four output shares under corruption A add up to {total:.1%}")
ranking = np.argsort(-np.array([restored(x_a, "head_out", [h]) for h in range(n_heads)]), kind="stable")
print("heads ranked by share of the answer carried:", " > ".join(str(h) for h in ranking))
print("heads ranked by attention on the target:    ", " > ".join(str(h) for h in np.argsort(-on_target, kind="stable")))
```

```text
accuracy with nothing removed: 100.0%
average attention on the pointed-to letter: head 0: 0.92, head 1: 0.24, head 2: 0.87, head 3: 0.57

         corruption A (letter changed)      corruption B (pointer changed)
         output patched   pattern patched   output patched   pattern patched
head 0         46.2%              0.1%             47.5%             47.5%
head 1          2.4%              0.3%              1.3%              1.4%
head 2         37.2%              0.3%             37.7%             37.7%
head 3         14.3%              0.3%             13.0%             13.0%

the four output shares under corruption A add up to 100.0%
heads ranked by share of the answer carried: 0 > 2 > 3 > 1
heads ranked by attention on the target:     0 > 2 > 3 > 1
```

Patching gives what the ablations of exercise 3 could not: a number for each head. Head 0 carries 46.2% of the answer, head 2 carries 37.2%, head 3 carries 14.3% and head 1 almost nothing. That explains every ablation result. Either of heads 0 and 2 alone, with head 3's help, is enough to keep the right letter in front; without both, head 3's 14% wins only about half the time.

The pattern columns repeat the lesson's finding on a new model. Under corruption A, patching a pattern restores nothing, because the heads look in the same place in both runs. Under corruption B, patching a pattern restores exactly as much as patching the output, because where the head looks is the only thing that differs.

Finally, the two rankings agree here: the heads that attend most to the target are the heads that carry most of the answer. In this model, the attention patterns would have pointed you to the right heads. They would not have told you the shares (head 3 gives 0.57 of its attention to the target and carries 14%), and you could not have known the ranking was right without the intervention. A pattern that turns out to be a good guide is still a hypothesis until it has been tested.

</details>
