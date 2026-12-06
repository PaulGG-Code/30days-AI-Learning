These exercises practise choosing and combining the ideas from the whole course. The coding exercises chain several days into one small project.

## Exercise 1: Which tool for which job?

For each task, name the approach from the course that fits best and the day it comes from. Give one sentence of reasoning each.

1. A shop has purchase records for 10,000 customers and no labels of any kind. It wants to discover what types of customer it has.
2. A clinic has 5,000 X-ray images, each marked "healthy" or "needs follow-up" by a doctor, and wants a model to mark new ones.
3. A law firm wants a chatbot to answer questions using its own internal documents, which change every week.
4. A travel company wants a system that, given "book me a trip to Lisbon in May", checks flights, compares hotels and makes the bookings.

<details>
<summary>Show answer</summary>

1. **Unsupervised learning, clustering such as K-Means (Day 4).** There are no labels, and the goal is to discover groups rather than predict a known answer.
2. **Supervised learning with a convolutional neural network (Days 3 and 8).** The images come with labels, and CNNs are the networks built for images. It must be evaluated on held-out images with attention to recall (Day 5), because missing a patient who needs follow-up is the costly error.
3. **An LLM with retrieval, so the relevant documents are placed in the prompt (Days 17 to 19).** Fine-tuning would have to be repeated every week as the documents change; retrieval simply looks up the current version.
4. **An AI agent with tools (Days 20 and 21).** The task needs several steps and actions in the outside world (searching, comparing, booking), not just a text answer. Because it spends money, a human should confirm before the final booking (Day 28).

</details>

## Exercise 2: Diagnose the project

A team builds a model that reads customer reviews and labels them positive or negative. They report: "99% accuracy on our 400 training reviews, 63% on 100 new reviews. Also, 85 of the 100 new reviews were positive." Using ideas from at least three different days, say what is going wrong and what the team should try.

<details>
<summary>Show answer</summary>

- **Overfitting (Day 5).** A gap of 99% against 63% means the model memorised its training reviews instead of learning patterns that generalise.
- **The baseline (Day 5).** With 85 of 100 new reviews positive, a "model" that always answers "positive" would score 85%. At 63% the real model is worse than doing nothing clever. Accuracy alone hides this; they should look at precision and recall for each class.
- **Data (Days 2 and 25).** 400 reviews is very little, and the training data may not resemble the new reviews (for example, a different balance of positive and negative). More data, and data that is representative, is the first thing to fix.
- **A simpler model or a pre-trained one (Days 10, 11 and 18).** With so little data, a simple model on word counts, or pre-trained embeddings, or a pre-trained language model fine-tuned on the 400 reviews, will generalise better than a large model trained from scratch.
- **Honest evaluation (Day 25).** Keep the 100 new reviews as a test set, and use cross-validation on the training data to compare the options.

Any three of these, tied to the evidence in the report, is a good answer.

</details>

## Exercise 3: One project, four ideas

Open the "Run it" tab and pick `exercise_3_digits_recap.py` from the file list. It loads 1,797 small images of handwritten digits and draws the first one as text. Complete the four TODOs: split the data, train a scaled logistic regression, compute the test accuracy, and use the confusion matrix to find the single most common mistake. You are done when the script prints a real accuracy and a sentence such as "a 4 read as a 7".

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Day 2: the data
digits = load_digits()
X, y = digits.data, digits.target
print(f"{X.shape[0]} images, {X.shape[1]} pixels each")
print("The first image is a", y[0], "and looks like this:")
for row in digits.images[0]:
    print("  " + "".join("#" if pixel > 4 else "." for pixel in row))

# Day 5: hold back a test set
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=29, stratify=y
)

# Day 3: supervised learning
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Day 5: evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest accuracy: {accuracy:.3f}")

# Day 5: where does it go wrong?
matrix = confusion_matrix(y_test, y_pred)
np.fill_diagonal(matrix, 0)
true_digit, predicted_digit = np.unravel_index(matrix.argmax(), matrix.shape)
print(f"Most common mistake: a {true_digit} read as a {predicted_digit} "
      f"({matrix[true_digit, predicted_digit]} times out of {len(y_test)} test images)")
```

Expected output:

```
1797 images, 64 pixels each
The first image is a 0 and looks like this:
  ..###...
  ..#####.
  ..#..##.
  ..#..##.
  .##..##.
  ..#..##.
  ..####..
  ..###...

Test accuracy: 0.978
Most common mistake: a 4 read as a 7 (2 times out of 450 test images)
```

The accuracy tells you how often the model is right; the confusion matrix tells you how it is wrong. Setting the diagonal to zero removes the correct answers, so the largest remaining number is the most frequent mistake. Even that mistake is rare here: 2 images out of 450.

</details>

## Exercise 4: Know when to ask

Open the "Run it" tab and pick `exercise_4_know_when_to_ask.py`. This extends exercise 3 with the idea from Day 28. The digit reader may pass any image it is unsure about to a person. Complete the TODOs to compute the model's confidence for each test image, fill in the table (how many images are kept at each confidence threshold, and how accurate the model is on those), and find the lowest threshold at which the model is at least 99% accurate on the images it keeps. You are done when the table shows real numbers and a threshold is reported.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data, digits.target, test_size=0.25, random_state=29, stratify=digits.target
)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X_train, y_train)
y_pred = model.predict(X_test)

confidence = model.predict_proba(X_test).max(axis=1)

print("threshold   kept   passed to a person   accuracy on kept")
chosen = None
for threshold in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
    keep = confidence >= threshold
    kept = int(keep.sum())
    kept_accuracy = (y_pred[keep] == y_test[keep]).mean()
    print(f"{threshold:>9.2f}   {kept:>4}   {len(y_test) - kept:>18}   {kept_accuracy:>16.3f}")
    if chosen is None and kept_accuracy >= 0.99:
        chosen = threshold

print(f"\nLowest threshold that reaches 99% on the kept images: {chosen}")
```

Expected output:

```
threshold   kept   passed to a person   accuracy on kept
     0.00    450                    0              0.978
     0.50    446                    4              0.982
     0.60    435                   15              0.989
     0.70    428                   22              0.993
     0.80    419                   31              0.995
     0.90    394                   56              0.995
     0.95    370                   80              0.997
     0.99    290                  160              1.000

Lowest threshold that reaches 99% on the kept images: 0.7
```

By passing just 22 of 450 images (about 5%) to a person, the model's accuracy on the rest rises from 97.8% to 99.3%. Pushing further has a steep price: reaching 100% on this test set means handing over 160 images, more than a third of the work. This is the trade-off behind every human-in-the-loop system, and the right threshold depends on what a mistake costs compared with what a person's time costs.

</details>
