These exercises practise deciding when fine-tuning is the right tool, reading the signs of a fine-tuning run that went wrong, and the mechanics of LoRA and of fine-tuning a small network.

## Exercise 1: Prompt, retrieve or fine-tune?

For each situation, choose the first thing you would try (a better prompt, retrieval, or fine-tuning) and give a one-sentence reason.

1. A support chatbot must answer questions about your company's return policy, which changes every few months.
2. A model must turn doctors' free-text notes into a strict, unusual report format. Long prompts with examples get it right about 80% of the time, and you have 5,000 correct examples.
3. You want product descriptions that are shorter and friendlier than what the model writes by default.

<details>
<summary>Show answer</summary>

1. **Retrieval.** The model is missing knowledge, and that knowledge changes. Looking up the current policy text and putting it in the prompt keeps answers up to date without any training; fine-tuning would have to be repeated at every change.
2. **Fine-tuning** (probably with LoRA). The model is missing a behavior, prompting has already been tried, and there are thousands of examples that show the behavior better than instructions can. It also removes the long examples from every prompt.
3. **A better prompt.** Length and tone are exactly what instructions and one or two examples control well. It costs nothing to try and is easy to change. Fine-tuning would only be worth considering if prompting kept failing.

</details>

## Exercise 2: Diagnose a fine-tuning run

A team fine-tunes a model to classify support tickets. They have 60 labelled tickets, use 50 for training and 10 for testing, and train for 40 epochs. Accuracy on the training tickets reaches 100%. On the 10 test tickets it is 60%, and the fine-tuned model has also become worse at general questions it used to answer well.

1. What two problems do these results show?
2. Suggest three changes to the setup.

<details>
<summary>Show answer</summary>

1. **Overfitting:** 100% on the training data against 60% on unseen data means the model memorized the 50 tickets instead of learning the task. **Forgetting:** the many updates on a tiny, narrow dataset overwrote some of what the model had learned in pre-training.
2. Any three of: collect more labelled tickets (the biggest lever); train for far fewer epochs and stop when the test score stops improving; lower the learning rate so the weights move less; use LoRA so the original weights stay frozen, which limits forgetting; use a larger test set, because with 10 tickets each one is worth 10 points and the score is very noisy; and ask whether few-shot prompting with some of the 60 tickets would do the job without any training.

</details>

## Exercise 3: Build a LoRA update

Open the "Run it" tab and pick `exercise_3_lora_update.py` from the file list. It creates a frozen weight matrix `W` with 512 rows and 512 columns. As it stands, the LoRA matrices have the wrong shapes and all the counts are 0.

Create `A` (8 × 512, small random numbers) and `B` (512 × 8, zeros), count the trainable numbers for full fine-tuning and for LoRA, and compute the layer output with the adapter, `(W + B @ A) @ x`. You are done when the script shows that LoRA trains about 3% as many numbers and that, before any training, the adapter leaves the output unchanged.

<details>
<summary>Show answer</summary>

```python
import numpy as np

rng = np.random.default_rng(0)
d = 512   # W has d rows and d columns
r = 8     # the LoRA rank

W = rng.normal(size=(d, d))   # the frozen, pre-trained weights

A = rng.normal(scale=0.01, size=(r, d))   # small random numbers
B = np.zeros((d, r))                      # zeros, so B @ A starts as all zeros

full_parameters = W.size
lora_parameters = A.size + B.size

x = rng.normal(size=d)   # an input vector passing through the layer

output_with_adapter = (W + B @ A) @ x

print("Shapes: A", A.shape, " B", B.shape)
print("Trainable numbers, full fine-tuning:", full_parameters)
print("Trainable numbers, LoRA:            ", lora_parameters)
if full_parameters:
    print(f"LoRA trains {100 * lora_parameters / full_parameters:.1f}% as many numbers")
print("Before training, adapter output equals the original output:",
      np.allclose(output_with_adapter, W @ x))
```

Expected output:

```
Shapes: A (8, 512)  B (512, 8)
Trainable numbers, full fine-tuning: 262144
Trainable numbers, LoRA:             8192
LoRA trains 3.1% as many numbers
Before training, adapter output equals the original output: True
```

Full fine-tuning would adjust all 512 × 512 = 262,144 numbers in `W`. LoRA trains only `A` and `B`: 8 × 512 + 512 × 8 = 8,192. Because `B` starts as zeros, `B @ A` is a matrix of zeros, so the model begins exactly where pre-training left it and only moves away as `A` and `B` are trained. The saving grows with size: for a 4,096 × 4,096 matrix and the same rank, LoRA trains about 0.4%.

</details>

## Exercise 4: Fine-tune or train from scratch?

Open the "Run it" tab and pick `exercise_4_fine_tune_or_scratch.py`. A small network has been pre-trained on clean images of handwritten digits. The new task is the same digits from a dim, noisy scanner, with only a few labelled scans. As it stands, `fine_tune()` returns an unchanged copy and the from-scratch column shows 0.00.

Complete `fine_tune()` so it continues training the copy with `partial_fit()` for 50 passes, and fill in the from-scratch score by training a fresh network on the same small dataset. You are done when the table shows both columns for 20, 40, 80 and 160 examples, and you can say where fine-tuning helps most. The script takes a few seconds to run.

<details>
<summary>Show answer</summary>

```python
import copy
import warnings

import numpy as np
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)
rng = np.random.default_rng(0)

X, y = load_digits(return_X_y=True)
X = X / 16.0
X_general, X_new, y_general, y_new = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
X_new = np.clip(X_new * 0.5 + 0.3 + rng.normal(0, 0.15, X_new.shape), 0, 1)  # the dim, noisy scanner
X_pool, X_test, y_pool, y_test = train_test_split(X_new, y_new, test_size=0.5, random_state=0, stratify=y_new)


def new_network():
    return MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=0)


pretrained = new_network().fit(X_general, y_general)
print(f"Pre-trained model on the new domain, no adaptation: {pretrained.score(X_test, y_test):.2f}\n")


def fine_tune(pretrained, X_small, y_small, passes=50):
    """Return a fine-tuned COPY of the pre-trained model."""
    model = copy.deepcopy(pretrained)   # never change the original
    for _ in range(passes):
        model.partial_fit(X_small, y_small)   # one more pass, weights are kept
    return model


print("examples   from scratch   fine-tuned")
for n in (20, 40, 80, 160):
    X_small, _, y_small, _ = train_test_split(X_pool, y_pool, train_size=n, random_state=0, stratify=y_pool)
    scratch_score = new_network().fit(X_small, y_small).score(X_test, y_test)
    tuned_score = fine_tune(pretrained, X_small, y_small).score(X_test, y_test)
    print(f"{n:8d}   {scratch_score:12.2f}   {tuned_score:10.2f}")
```

Expected output:

```
Pre-trained model on the new domain, no adaptation: 0.49

examples   from scratch   fine-tuned
      20           0.51         0.78
      40           0.62         0.78
      80           0.70         0.81
     160           0.77         0.81
```

Without adaptation the pre-trained model gets 0.49 on the new domain. Fine-tuning on just 20 examples lifts it to 0.78, while a network trained from scratch on those 20 examples reaches only 0.51. The gap is largest when data is scarce and shrinks as examples are added (0.77 against 0.81 at 160): with enough data, training from scratch catches up. That is the case for fine-tuning in one table: it lets a small dataset go a long way by reusing what pre-training already learned.

</details>
