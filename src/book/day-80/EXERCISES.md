These exercises practise judging compression the way a careful team would: what a student model really learned, whether a smaller file is a safe swap, and how to measure both in code.

## Exercise 1: The student that passed its exam

A company distils its large assistant into a small one. It takes 50,000 prompts from the logs of its travel-booking product, has the large model answer them, and trains the small model on those answers. On 500 further prompts from the same logs, human raters prefer the two models about equally often. The small model is then switched on for every product, including a new expense-claims tool, and complaints arrive from that tool within a week. Explain what happened, what the evaluation did and did not show, and what you would change.

<details>
<summary>Show answer</summary>

Distillation transfers the teacher's behaviour on the inputs the student was shown, and little else. This student saw 50,000 travel-booking prompts. On travel-booking prompts it had 50,000 examples of exactly what the teacher would say, so it imitates well there. It has never seen what the teacher does with an expense claim. The teacher handles those because it is a large general model; the student has a fraction of the capacity and spent all of it on travel.

The evaluation drew its 500 prompts from the same logs as the training prompts. It showed that the student matches the teacher on that distribution. It could not show anything about other products, because it contained none of their prompts. This is lesson 80's first common mistake, evaluating on the teacher's home ground only, and it is the same failure as testing on data too similar to the training data (lesson 5). Two further limits: "raters prefer them equally" on average can hide a category where the student is much worse (lesson 44), and a student inherits the teacher's mistakes, so equal preference does not mean either is right.

What to change:

1.  Decide what the student is for. If it is the travel assistant only, deploy it there only, and keep the large model for everything else.
2.  If it must be general, build the set of distillation prompts to cover every product and kind of request it will meet, including rare and awkward ones, not only the most common traffic.
3.  Evaluate per product and per category, on prompts that were not used for distillation, before each new place it is switched on.
4.  Keep a route back to the teacher: send requests the small model is likely to handle badly (a new product, a low-confidence answer) to the large one, and monitor quality after launch.

</details>

## Exercise 2: Four bits, six tenths of a point

A model stored at 16 bits per weight scores 91.2% on your team's 500-question evaluation. A version quantised to 4 bits per weight scores 90.6% and needs a quarter of the memory. A colleague says: "0.6 points is nothing. Ship it." List what you would check before agreeing, and say what result of each check would change your mind.

<details>
<summary>Show answer</summary>

The colleague may be right, but the single number cannot tell you. Checks, in rough order of cost:

1.  **How many answers changed, not how much the average moved.** 0.6 points of 500 is a net loss of three questions. That could be three answers changing, or forty getting worse and thirty-seven getting better. Compare the two models question by question. The lesson's 4-bit recipe moved its average by one point while changing 22 of 797 predictions. A large number of flips in both directions means the models behave quite differently and the small net change is partly luck.
2.  **Is the difference within noise?** With 500 questions, the uncertainty on a score near 91% is more than a point either way (lesson 44's bootstrap gives the exact figure). So the test cannot distinguish "no loss" from "a loss of two points". If two points would matter, you need more questions, or the paired comparison from check 1, which is more sensitive.
3.  **Break it down.** Score each category separately. Compression tends to cost most on rare and hard cases, the way digit 8 lost six points in the lesson while the average lost one. If one category (long documents, arithmetic, a second language, a safety-relevant behaviour) falls sharply, the average is hiding a regression that some users will meet every time.
4.  **What was it calibrated on?** If the quantisation used calibration data, ask whether that data resembles real requests. Calibration on a few clean samples can pass an evaluation built from similar samples and fail in production.
5.  **Is the benefit real?** A quarter of the memory on disk is certain. Whether it also means lower latency or more requests per machine depends on the hardware and software running it. Measure on the target machine.
6.  **Compare the alternative.** A smaller model at higher precision might fit the same memory. Evaluate it on the same questions before choosing.

I would agree to ship if the flips are few, no category falls by more than a tolerance chosen in advance, and the memory or speed gain is confirmed where it will run. I would refuse if any important category drops sharply, however good the average looks.

</details>

## Exercise 3: Which temperature, and how much teacher?

Open the "Run it" tab and pick `exercise_3_temperature_sweep.py` from the file list. It rebuilds the lesson's teacher and the student that has only 100 training images, and prints a temperature sweep and an alpha sweep. As it stands, `student_accuracy` ignores the teacher, so every row shows the labels-only result of 0.836. Complete the two TODOs. You are done when the table shows how accuracy changes with the temperature, and you can explain the row for `T = 1` using the last column.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 80, Exercise 3: Which temperature, and how much teacher?

The lesson distilled at one setting: T = 4, alpha = 0.9. Here you sweep both
for the student that has only 100 training images, where distillation matters
most. Same teacher (64 hidden units), same student (10 hidden units).
"""
import numpy as np
from sklearn.datasets import load_digits

digits = load_digits()
X, y = digits.data / 16.0, digits.target
order = np.random.default_rng(0).permutation(len(X))
X_train, y_train = X[order[:1000]], y[order[:1000]]
X_test, y_test = X[order[1000:]], y[order[1000:]]

def softmax(logits, T=1.0):
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def forward(params, X):
    hidden = np.maximum(X @ params[0] + params[1], 0)
    return hidden @ params[2] + params[3], hidden

def train(X, n_hidden, seed, labels=None, soft=None, alpha=0.0, T=1.0, steps=150, lr=0.02):
    """The lesson's training loop: full-batch Adam on the distillation loss."""
    rng = np.random.default_rng(seed)
    params = [rng.normal(0, np.sqrt(2 / 64), (64, n_hidden)), np.zeros(n_hidden),
              rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, 10)), np.zeros(10)]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    onehot = np.eye(10)[labels] if labels is not None else None
    for step in range(1, steps + 1):
        logits, hidden = forward(params, X)
        grad = np.zeros_like(logits)
        if labels is not None:
            grad += (1 - alpha) * (softmax(logits) - onehot)
        if soft is not None:
            grad += alpha * T * (softmax(logits, T) - soft)
        grad /= len(X)
        back = (grad @ params[2].T) * (hidden > 0)
        grads = [X.T @ back, back.sum(axis=0), hidden.T @ grad, grad.sum(axis=0)]
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
    return params

def test_accuracy(params):
    return float(np.mean(forward(params, X_test)[0].argmax(axis=1) == y_test))

teacher = train(X_train, 64, seed=0, labels=y_train)
SMALL, SEEDS = 100, (0, 1, 2)
X_small, y_small = X_train[:SMALL], y_train[:SMALL]
teacher_logits = forward(teacher, X_small)[0]            # the teacher's view of the 100 images

def student_accuracy(alpha, T):
    """Mean test accuracy of three students trained on the 100 images with this alpha and T."""
    soft = softmax(teacher_logits, T)                    # soft targets at THIS temperature
    return float(np.mean([test_accuracy(train(X_small, 10, seed, labels=y_small, soft=soft,
                                              alpha=alpha, T=T)) for seed in SEEDS]))

baseline = student_accuracy(0.0, 1.0)                    # alpha = 0: the teacher is ignored
print(f"teacher: {test_accuracy(teacher):.3f}    student on {SMALL} images, labels only: {baseline:.3f}")
print("\nTemperature sweep (alpha = 0.9)")
print("      T   accuracy   teacher's average confidence in its top digit at this T")
results = {}
for T in (1.0, 2.0, 4.0, 8.0):
    results[T] = student_accuracy(0.9, T)
    confidence = softmax(teacher_logits, T).max(axis=1).mean()
    print(f"   {T:4.0f}   {results[T]:8.3f}   {confidence:.2f}")
best_T = max(results, key=results.get)

print(f"\nAlpha sweep at the best temperature (T = {best_T:.0f})")
print("   alpha   accuracy")
print(f"     0.0   {baseline:8.3f}   (labels only)")
print(f"     0.5   {student_accuracy(0.5, best_T):8.3f}")
print(f"     0.9   {results[best_T]:8.3f}")
print(f"     1.0   {student_accuracy(1.0, best_T):8.3f}   (teacher only)")
```

```text
teacher: 0.966    student on 100 images, labels only: 0.836

Temperature sweep (alpha = 0.9)
      T   accuracy   teacher's average confidence in its top digit at this T
      1      0.839   1.00
      2      0.862   0.96
      4      0.896   0.80
      8      0.903   0.48

Alpha sweep at the best temperature (T = 8)
   alpha   accuracy
     0.0      0.836   (labels only)
     0.5      0.901
     0.9      0.903
     1.0      0.901   (teacher only)
```

At `T = 1` distillation does almost nothing (0.839 against 0.836), and the last column says why: the teacher fitted these training images perfectly, so its unsoftened outputs put practically all their probability on one digit. They are the labels again. Raising the temperature brings out the runners-up, and the gain appears: 0.862 at `T = 2`, about 0.90 at 4 and 8. Past that point the targets flatten towards "every digit equally likely" and there is less to learn from them.

The alpha sweep is nearly flat once the teacher is included at all: 0.5, 0.9 and 1.0 are within a few test images of each other. On this task the true labels add nothing the softened teacher does not already say. That will not hold when the teacher is often wrong, where the labels are a useful correction.

One caution about method: this sweep picked the best temperature by looking at test accuracy, which is tuning on the test set (lesson 5). With differences this small, a real project would choose on a separate validation split and report the test score once.

</details>

## Exercise 4: Quantisation-aware training at 3 bits

Open the "Run it" tab and pick `exercise_4_quantisation_aware_training.py` from the file list. It trains a 64-16-10 digit classifier from three starting points and rounds its weights to 3 bits in three ways: as it is, after 100 more ordinary training steps (a control), and after 100 steps of quantisation-aware training. As it stands, `train` ignores `qat_bits`, so the last two columns are identical. Complete the TODO so that the forward and backward passes use the rounded weights while the update is applied to the full-precision ones. You are done when the last column is clearly above the two before it for every starting point.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 80, Exercise 4: Quantisation-aware training at 3 bits

Post-training quantisation rounds a finished network and hopes. Quantisation-
aware training (QAT) lets the network practise being rounded: every forward
pass uses the ROUNDED weights, and the update is applied to full-precision
copies, as if the rounding step had slope 1.

A digit classifier (64 -> 16 -> 10) is trained normally, then three things are
compared at 3 bits per weight, from three random starting points:
  - round it as it is                              (post-training quantisation)
  - train it 100 more steps normally, then round    (a fair control: same extra training)
  - train it 100 more steps with QAT, then round
"""
import numpy as np
from sklearn.datasets import load_digits

digits = load_digits()
X, y = digits.data / 16.0, digits.target
order = np.random.default_rng(0).permutation(len(X))
X_train, y_train = X[order[:1000]], y[order[:1000]]
X_test, y_test = X[order[1000:]], y[order[1000:]]
onehot = np.eye(10)[y_train]

def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def quantise(W, bits):
    """Symmetric, one scale per output channel (the lesson's quantise_weights)."""
    levels = 2 ** (bits - 1) - 1
    scale = np.abs(W).max(axis=0, keepdims=True) / levels
    return np.round(W / scale) * scale

def rounded(params, bits):
    """The network as it would be stored: both weight matrices quantised, biases left alone."""
    return [quantise(params[0], bits), params[1], quantise(params[2], bits), params[3]]

def forward(params, X):
    hidden = np.maximum(X @ params[0] + params[1], 0)
    return hidden @ params[2] + params[3], hidden

def train(params, steps, lr, qat_bits=None):
    """Full-batch Adam on the label loss. With qat_bits set, this is quantisation-aware training."""
    params = [p.copy() for p in params]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for step in range(1, steps + 1):
        # The forward and backward passes use the ROUNDED weights when qat_bits is set...
        used = rounded(params, qat_bits) if qat_bits else params
        logits, hidden = forward(used, X_train)
        grad = (softmax(logits) - onehot) / len(X_train)
        back = (grad @ used[2].T) * (hidden > 0)
        grads = [X_train.T @ back, back.sum(axis=0), hidden.T @ grad, grad.sum(axis=0)]
        # ...but the update goes to the full-precision copies (the straight-through trick).
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
    return params

def test_accuracy(params):
    return float(np.mean(forward(params, X_test)[0].argmax(axis=1) == y_test))

BITS, HIDDEN = 3, 16
print(f"Test accuracy, weights at {BITS} bits (except the first column)")
print("   start   full precision   rounded as it is   100 more steps, rounded   100 QAT steps, rounded")
rows = []
for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    start = [rng.normal(0, np.sqrt(2 / 64), (64, HIDDEN)), np.zeros(HIDDEN),
             rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, 10)), np.zeros(10)]
    trained = train(start, steps=150, lr=0.02)
    more = train(trained, steps=100, lr=0.005)
    qat = train(trained, steps=100, lr=0.005, qat_bits=BITS)
    rows.append([test_accuracy(trained), test_accuracy(rounded(trained, BITS)),
                 test_accuracy(rounded(more, BITS)), test_accuracy(rounded(qat, BITS))])
    print(f"   {seed:5d}   {rows[-1][0]:14.3f}   {rows[-1][1]:16.3f}   {rows[-1][2]:23.3f}   {rows[-1][3]:22.3f}")
mean = np.mean(rows, axis=0)
print(f"    mean   {mean[0]:14.3f}   {mean[1]:16.3f}   {mean[2]:23.3f}   {mean[3]:22.3f}")
```

```text
Test accuracy, weights at 3 bits (except the first column)
   start   full precision   rounded as it is   100 more steps, rounded   100 QAT steps, rounded
       0            0.956              0.859                     0.885                    0.960
       1            0.959              0.811                     0.778                    0.920
       2            0.964              0.890                     0.911                    0.947
    mean            0.959              0.853                     0.858                    0.942
```

Rounding the finished network to 3 bits costs about ten points. A hundred more ordinary steps do not help: the control column is no better on average, so extra training alone is not what matters. A hundred quantisation-aware steps recover almost everything, to within two points of full precision on average.

The whole change is one line. The loss is computed with the rounded weights, so the gradient describes how the rounded network should improve; the update is applied to the full-precision copies, which can move by amounts far smaller than one rounding step and so accumulate small changes until a weight crosses over to the next level. Rounding itself has slope zero almost everywhere, so no gradient could pass through it; treating it as if it had slope 1 is the "straight-through" trick.

What it costs: a training run, with the training data, on a model that may be expensive to train. That is why post-training methods are tried first and quantisation-aware training is kept for bit widths where they fail.

</details>
