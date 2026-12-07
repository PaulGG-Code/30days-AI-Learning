These exercises practise the parts of the training recipe you can run without a GPU: reading a training log, choosing how to decode, cutting batches, and writing the optimiser's update by hand.

## Exercise 1: Reading a training log

You train a character-level GPT with a vocabulary of 65 characters and evaluate every 2,000 steps:

| Step | Training loss | Validation loss |
| :--- | :--- | :--- |
| 0 | 4.19 | 4.19 |
| 2,000 | 1.45 | 1.60 |
| 4,000 | 1.10 | 1.52 |
| 6,000 | 0.80 | 1.58 |
| 8,000 | 0.55 | 1.75 |

Is the starting loss what you would expect? Which checkpoint would you use to generate text, and why not the last one? Name two things you could change before the next run.

<details>
<summary>Show answer</summary>

**The start is healthy.** A model that knows nothing should score about `log(65) = 4.17`. A first loss of 4.19 says the model starts out guessing evenly, as it should.

**Use the checkpoint from step 4,000.** It has the lowest validation loss (1.52). After that the training loss keeps falling (1.10, 0.80, 0.55) while the validation loss rises (1.52, 1.58, 1.75): the model is memorising its training text instead of learning patterns that carry over. The last checkpoint has the best training loss and the worst validation loss since step 2,000. This is why the recipe saves a checkpoint whenever the validation loss improves, rather than only at the end.

**For the next run**, the gap says the model has more capacity than the data can fill. Any of these would help: more training text (the most effective, when you can get it); a smaller model (fewer blocks or a smaller vector size); more regularisation (a higher dropout rate or more weight decay); or simply stopping near step 4,000 and saving the compute. Training longer would not help: it is the cause of the problem.

</details>

## Exercise 2: Choosing how to decode

For each situation, choose decoding settings (greedy, temperature, top-k, top-p, or a combination) and justify the choice.

(a) A model reads an invoice and must output the total amount in a fixed format. The same invoice should always give the same output.

(b) A model suggests names for a new bakery. The user will ask for twenty and pick one.

(c) A story generator samples at temperature 1.0 with no other setting. The stories are lively, but every few sentences contain a word that makes no sense. A colleague proposes lowering the temperature to 0.3. What would that cost, and what would you try instead?

<details>
<summary>Show answer</summary>

**(a) Greedy decoding** (or a temperature close to zero, which amounts to the same thing). There is one right answer, variety has no value, and the output must be repeatable. Sampling could only add errors.

**(b) Sampling with a fairly high temperature, plus top-p.** Variety is the whole point: greedy decoding would return the same name twenty times. A temperature around 1 or a little above keeps the choices varied, and a top-p of about 0.9 removes the long tail of very unlikely tokens, which is where the garbled names come from.

**(c) Lowering the temperature to 0.3 would cure the nonsense and the liveliness together.** A low temperature sharpens every distribution, so the model keeps choosing its favourite continuation, and the stories become flat and repetitive. In the lesson's example, temperature 0.5 brought the nonsense rate down from 7.9% to 0.1%, but it also narrowed the sensible choices: after "the", the favourite word rose from 27% to 41% while the least likely sensible word fell from 10% to 5%.

The better fix targets the actual problem, which is the tail: thousands of unlikely tokens that are each improbable but together are picked regularly. Keep the temperature near 1.0 and add top-p (for example 0.9), or top-k. In the lesson's example, top-p alone cut the nonsense rate from 7.9% to 0.5% without sharpening the distribution among the sensible words. If some nonsense remains, lower the temperature a little as well (0.8 with top-p 0.9 gave 0.0% in the example).

</details>

## Exercise 3: Batches of context windows

Open the "Run it" tab and pick `exercise_3_get_batch.py` from the file list. The function `get_batch` should cut random windows out of a token stream: `x` holds `block_size` tokens, and `y` holds the same window moved one token along, so that `y[t]` is the token that follows `x[t]`. The starter returns zeros. Complete the three TODOs.

You are done when all four checks print `True`. Check 4 is the subtle one: it fails if your start positions stop one short of the end of the text.

<details>
<summary>Show answer</summary>

```python
import numpy as np

text = ("the explorer followed the river to the old stone bridge. the apprentice carried "
        "the map and the lantern. they crossed the bridge and walked into the forest.")
chars = sorted(set(text))
char_to_id = {c: i for i, c in enumerate(chars)}
data = np.array([char_to_id[c] for c in text])


def decode(ids):
    return "".join(chars[i] for i in ids)


def get_batch(data, block_size, batch_size, rng):
    # A window needs block_size tokens for x plus one more token for the last target,
    # so the latest possible start is len(data) - block_size - 1.
    starts = rng.integers(0, len(data) - block_size, batch_size)
    x = np.stack([data[s:s + block_size] for s in starts])
    y = np.stack([data[s + 1:s + block_size + 1] for s in starts])
    return x, y


rng = np.random.default_rng(0)
block_size, batch_size = 12, 4
x, y = get_batch(data, block_size, batch_size, rng)

print(f"{len(data)} tokens in the text. One batch: x has shape {x.shape}, y has shape {y.shape}")
for row in range(batch_size):
    print(f"  x: {decode(x[row])!r}   y: {decode(y[row])!r}")

many_x, many_y = get_batch(data, block_size, 2000, rng)
print("\nCheck 1 (shapes):", x.shape == (batch_size, block_size) and y.shape == (batch_size, block_size))
print("Check 2 (every x window is a real piece of the text):", all(decode(row) in text for row in many_x))
print("Check 3 (y is x moved one token along):",
      bool((many_x[:, 1:] == many_y[:, :-1]).all()) and all(decode(row) in text for row in many_y))
print("Check 4 (the very last token of the text can be a target):", bool((many_y[:, -1] == data[-1]).any()))
print(f"\nOne batch holds {batch_size} windows of {block_size} tokens,")
print(f"so one training step makes {batch_size * block_size} next-token predictions.")
print("First window, position by position:")
for t in range(4):
    print(f"  after {decode(x[0, :t + 1])!r:<8} the target is {decode(y[0, t:t + 1])!r}")
```

Output:

```text
156 tokens in the text. One batch: x has shape (4, 12), y has shape (4, 12)
  x: 'bridge and w'   y: 'ridge and wa'
  x: ' the lantern'   y: 'the lantern.'
  x: 'arried the m'   y: 'rried the ma'
  x: ' old stone b'   y: 'old stone br'

Check 1 (shapes): True
Check 2 (every x window is a real piece of the text): True
Check 3 (y is x moved one token along): True
Check 4 (the very last token of the text can be a target): True

One batch holds 4 windows of 12 tokens,
so one training step makes 48 next-token predictions.
First window, position by position:
  after 'b'      the target is 'r'
  after 'br'     the target is 'i'
  after 'bri'    the target is 'd'
  after 'brid'   the target is 'g'
```

The detail to get right is the range of start positions. The last target of a window starting at `s` is the token at index `s + block_size`, which must exist, so the largest start is `len(data) - block_size - 1`. Because the upper bound of `rng.integers` is exclusive, that is `rng.integers(0, len(data) - block_size, ...)`. One more and the last window runs off the end of the text (numpy then complains that the rows have different lengths). One less and nothing breaks, but the final token of the text is never used as a target: a silent bug, which is why check 4 exists.

Look at the last four printed lines. A single window of 12 tokens is 12 training examples, not one: after `'b'` predict `'r'`, after `'br'` predict `'i'`, and so on. With the causal mask from lesson 40, the model makes all 12 predictions in one pass without any of them seeing its own answer.

</details>

## Exercise 4: AdamW by hand

Open the "Run it" tab and pick `exercise_4_adamw_by_hand.py`. It extends the lesson's example by using its warmup-and-cosine schedule to drive an optimiser you write yourself. The problem is a small regression whose three inputs live on very different scales. The script first runs plain gradient descent with four learning rates: watch it crawl or diverge. Then fill in the TODO in `train_adamw` with the five lines of the AdamW update.

You are done when both AdamW rows report a final loss below 0.02 (the starter shows 13.400) and weights close to the true ones, 2, -0.1 and 8.

<details>
<summary>Show answer</summary>

```python
import numpy as np

rng = np.random.default_rng(0)
np.set_printoptions(suppress=True)

# A small regression problem whose three inputs live on very different scales,
# so the three weights receive gradients of very different sizes.
n = 200
X = rng.normal(size=(n, 3)) * np.array([1.0, 30.0, 0.05])
true_w = np.array([2.0, -0.1, 8.0])
y = X @ true_w + rng.normal(0, 0.1, n)

total_steps, warmup_steps = 300, 20


def loss_and_grad(w):
    error = X @ w - y
    return (error ** 2).mean(), 2 * X.T @ error / n


def learning_rate_at(step, max_lr, min_lr):
    """The lesson's schedule: linear warmup, then cosine decay."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + np.cos(np.pi * progress))


def train_sgd(lr):
    w = np.zeros(3)
    with np.errstate(over="ignore", invalid="ignore"):   # a diverging run overflows; keep it quiet
        for step in range(total_steps):
            _, grad = loss_and_grad(w)
            w = w - lr * grad
        return w, loss_and_grad(w)[0]


def train_adamw(max_lr, use_schedule, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01):
    w = np.zeros(3)
    m = np.zeros(3)        # running average of the gradient (its recent direction)
    v = np.zeros(3)        # running average of the squared gradient (its recent size)
    for step in range(total_steps):
        _, grad = loss_and_grad(w)
        lr = learning_rate_at(step, max_lr, max_lr / 10) if use_schedule else max_lr
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad ** 2
        m_hat = m / (1 - beta1 ** (step + 1))      # bias correction: m and v start at zero,
        v_hat = v / (1 - beta2 ** (step + 1))      # so early averages are too small
        w = w - lr * m_hat / (np.sqrt(v_hat) + eps)   # each weight gets its own step size
        w = w - lr * weight_decay * w                 # decoupled weight decay (the W in AdamW)
    return w


print("Gradient at the start, one number per weight:", loss_and_grad(np.zeros(3))[1].round(2))
print(f"Loss with all weights at zero: {loss_and_grad(np.zeros(3))[0]:.3f}\n")

print("Plain gradient descent, one learning rate for every weight:")
for lr in (0.0001, 0.001, 0.002, 0.003):
    w, loss = train_sgd(lr)
    if np.isfinite(loss) and loss < 1e6:
        print(f"  lr {lr:<7} final loss {loss:7.3f}   weights {w.round(2)}")
    else:
        print(f"  lr {lr:<7} diverged (the loss grew without limit)")

print("\nAdamW, constant learning rate 0.3:")
w = train_adamw(0.3, use_schedule=False)
print(f"  final loss {loss_and_grad(w)[0]:7.3f}   weights {w.round(2)}")

print("\nAdamW, warmup + cosine decay from 0.3 down to 0.03:")
w = train_adamw(0.3, use_schedule=True)
print(f"  final loss {loss_and_grad(w)[0]:7.3f}   weights {w.round(2)}")
print(f"\nTrue weights: {true_w}   (the noise in y puts a floor of about 0.01 under the loss)")
```

Output:

```text
Gradient at the start, one number per weight: [ -4.12 182.75  -0.03]
Loss with all weights at zero: 13.400

Plain gradient descent, one learning rate for every weight:
  lr 0.0001  final loss   3.650   weights [ 0.12 -0.1   0.  ]
  lr 0.001   final loss   1.307   weights [ 0.9  -0.1   0.01]
  lr 0.002   diverged (the loss grew without limit)
  lr 0.003   diverged (the loss grew without limit)

AdamW, constant learning rate 0.3:
  final loss   0.010   weights [ 1.99 -0.1   7.99]

AdamW, warmup + cosine decay from 0.3 down to 0.03:
  final loss   0.010   weights [ 1.98 -0.1   7.96]

True weights: [ 2.  -0.1  8. ]   (the noise in y puts a floor of about 0.01 under the loss)
```

The first printed line explains everything. At the start, the gradient for the second weight is 182.75 and the gradient for the third is -0.03: the three weights disagree by a factor of thousands about how large a step should be. Plain gradient descent has one learning rate for all of them. At 0.001 the second weight is fine (it reaches -0.1) but the third has barely left zero after 300 steps. At 0.002 the second weight overshoots further on every step and the run diverges. No single value works.

AdamW divides each weight's step by the recent size of that weight's own gradients (`np.sqrt(v_hat)`), so a weight with huge gradients and a weight with tiny ones both move at a similar, sensible pace. With the same number of steps it reaches the noise floor of the loss, 0.010, and recovers all three weights.

In a transformer the same thing happens on a larger scale: embeddings of rare tokens, layer-norm gains and attention matrices all see gradients of very different sizes. That is the main reason the Adam family, rather than plain gradient descent, is the standard choice for training them.

Notice that the schedule made no difference here: both AdamW runs end at 0.010. This problem is small, smooth and uses all the data at every step. Warmup and decay earn their place when gradients are noisy (mini-batches) and the model is deep, where an over-large early step can do lasting damage and a smaller late step helps the model settle.

</details>
