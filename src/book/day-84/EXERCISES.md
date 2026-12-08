These exercises practise using a shared image-text space with judgement: designing a search over it, reading a contrastive loss correctly, and then measuring two things on the lesson's model, how well it retrieves and what the batch size has to do with the details it learns.

## Exercise 1: Searching 200,000 untagged photographs

An outdoor shop has 200,000 product photographs and no tags. It wants a search box where a customer can type "red waterproof hiking jacket" and see matching products. You have a pre-trained contrastive image-text model. (a) Describe the system: what is computed once, what is computed per query, and what is stored. (b) The shop also wants "a jacket with exactly two chest pockets" and "a jacket without a hood" to work. What do you tell them? (c) How would you find out whether the search is good enough to launch?

<details>
<summary>Show answer</summary>

**(a)** Once, in advance: run every photograph through the image encoder and store the resulting vector, scaled to length 1, next to the product's id. That is 200,000 vectors of a few hundred numbers each, a small table. Per query: run the typed sentence through the text encoder, scale it to length 1, take its dot product with all 200,000 stored vectors, and show the products with the highest scores. One matrix-vector product is fast enough at this size. A much larger catalogue would use a vector database with an approximate nearest-neighbour index, which finds almost all of the best matches without comparing against every vector. New products need only their own image embedded. Nothing is retrained.

**(b)** Expect the first kind of query to work and these two to disappoint.

*   "Exactly two chest pockets" asks for counting and for a small detail. The embedding is one vector for the whole image, trained to match captions, and captions rarely count pockets. Jackets with pockets will come up. The number will be ignored.
*   "Without a hood" asks for a negation. To a model that behaves much like a bag of words, the sentence contains "hood", so it will, if anything, prefer jackets with hoods. The lesson's "the digit after two" was the same failure.

For attributes that matter to the business, do not rely on the embedding. Either get them as structured data (a "hood: yes/no" field, filled in by people or by a classifier trained for that one question) and filter on it, or pass the top results to a model that can look at each image in detail and answer the specific question.

**(c)** Build a small test set before launch: perhaps 100 realistic queries, each with the products a person judges to be correct. Measure, for each query, whether a correct product appears in the top 10, and what share of the top 10 is correct. Include the hard kinds of query on purpose, so that the weakness is measured and not discovered by customers. Look at failures by type: wrong colour, wrong product category, ignored attribute. And compare with the baseline the shop would otherwise use, such as keyword search over product titles. If titles exist, combining the two usually beats either alone.

</details>

## Exercise 2: "The loss is stuck, so the model is broken"

A team trains a contrastive model on product photographs and their captions with a batch size of 32. The loss starts near 3.5, falls, and stays at about 2.1 however long they train. They conclude the training is broken. You look at the data and find that 40% of the captions are the identical text "product image". Explain, with a rough number, why the loss cannot approach zero, and say what you would do.

<details>
<summary>Show answer</summary>

First the reference point. With a batch of 32, a model that knows nothing scores `log(32) = 3.47`. So the starting value of 3.5 is what an untrained model should give, and 2.1 means the model has learned a good deal.

Now the floor. Take the half of the loss in which each caption chooses its image. A caption that says "product image" carries no information about which of the 32 photographs it came with. Even a perfect model can only spread its bet over the batch, for a loss of about `log(32) = 3.47` on that pair. Such captions are 40% of the batch, so that half of the loss cannot fall below roughly `0.4 * 3.47 = 1.4`, however good the encoders are. The other half, in which each image chooses its caption, has the same problem from the other side: about 13 captions in the batch are identical, and nothing in a photograph says whether its own caption was the informative kind or the empty kind. So a loss of 2.1 is not far above what this data allows. The training is doing what it was asked. The data is the problem.

What to do:

*   **Remove or repair the empty captions.** Drop the pairs whose caption says nothing, or replace the caption with text that does describe the product (title, category, attributes). Less data that says something beats more data that says nothing: the 40% teach the model only that "product image" goes with everything.
*   **Remove duplicates** more generally (lesson 60). Identical captions for different images are false negatives: the loss punishes the model for matching an image to a caption that fits it.
*   **Stop judging by the loss.** Hold out a few hundred pairs with informative captions and measure retrieval in both directions: for each image, is its own caption in the top 5 of the held-out captions, and the reverse. That number can be compared across data-cleaning choices. The training loss cannot, because cleaning the data changes its floor.

The general lesson is the one from the lesson's own run, where the loss stopped near 2.0 for a similar reason: in contrastive training, work out what loss the data permits before deciding that a plateau is a failure.

</details>

## Exercise 3: Search a pile of images with a sentence

Open the "Run it" tab and pick `exercise_3_search_images_with_text.py` from the file list. It trains the lesson's model and then runs twenty searches over the 397 held-out images, "a bold zero", "a thin zero" and so on, scoring the top five results of each for the right digit and for the right style. As given, `search` ignores the query and both scores are at chance (0.10 and about 0.50). Complete the TODO so that it returns the five images most similar to the query. You are done when the digit score is close to 1.0. Then compare the two columns: which part of the query does the model respect more, and why?

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TEMPLATES = ["a {style} {name}", "the {style} digit {name}", "a handwritten {name}",
             "{style} number {name}", "a picture of a {name}"]
VOCAB = sorted(set(" ".join(TEMPLATES).replace("{style}", "bold thin").replace("{name}", "").split())
               | set(NAMES))
WORD_ID = {word: i for i, word in enumerate(VOCAB)}
DIM, TEMPERATURE = 16, 0.1

# --- The lesson's paired data: every image gets one templated caption ----------------------
digits = load_digits()
pixels = digits.data / 16.0
labels = digits.target
ink = pixels.sum(axis=1)                                  # how heavy the strokes are
style = np.where(ink > np.median(ink), "bold", "thin")
images = np.hstack([pixels, np.ones((len(pixels), 1))])   # 64 pixels and a constant 1 (a bias)
rng = np.random.default_rng(0)
order = rng.permutation(len(images))
train_idx, test_idx = order[:1400], order[1400:]
template_of = rng.integers(0, len(TEMPLATES), len(images))
captions = [TEMPLATES[t].format(style=style[i], name=NAMES[labels[i]]) for i, t in enumerate(template_of)]


def bag_of_words(sentences):
    out = np.zeros((len(sentences), len(VOCAB)))
    for row, sentence in enumerate(sentences):
        for word in sentence.split():
            if word in WORD_ID:
                out[row, WORD_ID[word]] += 1
    return out


caption_vectors = bag_of_words(captions)


# --- The lesson's two linear encoders and the symmetric contrastive loss ---------------------
def unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def softmax(scores, axis):
    exp = np.exp(scores - scores.max(axis=axis, keepdims=True))
    return exp / exp.sum(axis=axis, keepdims=True)


def loss_and_grads(p, x, c):
    batch = len(x)
    raw_i, raw_t = x @ p["W_image"], c @ p["W_text"]
    img, txt = unit(raw_i), unit(raw_t)
    logits = img @ txt.T / TEMPERATURE
    p_rows, p_cols = softmax(logits, axis=1), softmax(logits, axis=0)
    diag = np.arange(batch)
    loss = -0.5 * (np.log(p_rows[diag, diag]).mean() + np.log(p_cols[diag, diag]).mean())
    d_logits = 0.5 * (p_rows + p_cols - 2 * np.eye(batch)) / batch
    d_img, d_txt = d_logits @ txt / TEMPERATURE, d_logits.T @ img / TEMPERATURE
    d_raw_i = (d_img - img * (img * d_img).sum(axis=1, keepdims=True)) / np.linalg.norm(raw_i, axis=1, keepdims=True)
    d_raw_t = (d_txt - txt * (txt * d_txt).sum(axis=1, keepdims=True)) / np.linalg.norm(raw_t, axis=1, keepdims=True)
    return loss, {"W_image": x.T @ d_raw_i, "W_text": c.T @ d_raw_t}


def train(batch=64, steps=400, seed=1):
    """Train both encoders with Adam on random batches of image-caption pairs."""
    r = np.random.default_rng(seed)
    p = {"W_image": r.normal(0, 0.1, (images.shape[1], DIM)), "W_text": r.normal(0, 0.1, (len(VOCAB), DIM))}
    moment = {k: np.zeros_like(v) for k, v in p.items()}
    second = {k: np.zeros_like(v) for k, v in p.items()}
    for step in range(1, steps + 1):
        rows = train_idx[r.integers(0, len(train_idx), batch)]
        loss, grads = loss_and_grads(p, images[rows], caption_vectors[rows])
        for k in p:
            moment[k] = 0.9 * moment[k] + 0.1 * grads[k]
            second[k] = 0.999 * second[k] + 0.001 * grads[k] ** 2
            p[k] -= 0.01 * (moment[k] / (1 - 0.9 ** step)) / (np.sqrt(second[k] / (1 - 0.999 ** step)) + 1e-8)
    return p


def embed_images(p, x):
    return unit(x @ p["W_image"])


def embed_text(p, sentences):
    return unit(bag_of_words(sentences) @ p["W_text"])


params = train()
test_vectors = embed_images(params, images[test_idx])          # (397, 16), one unit vector per image


def search(query, k=5):
    """Return the positions (0..396) of the k held-out images that best match the sentence."""
    scores = (embed_text(params, [query]) @ test_vectors.T)[0]  # one similarity per image
    return np.argsort(-scores, kind="stable")[:k]               # best first


test_digit, test_style = labels[test_idx], style[test_idx]
print("query                 digits of the top 5      right digit   right style")
digit_hits, style_hits = [], []
for name in NAMES:
    for wanted_style in ("bold", "thin"):
        query = f"a {wanted_style} {name}"
        found = search(query)
        right_digit = (test_digit[found] == NAMES.index(name)).mean()
        right_style = (test_style[found] == wanted_style).mean()
        digit_hits.append(right_digit)
        style_hits.append(right_style)
        if name in ("three", "eight"):
            print(f"'{query}'".ljust(22) + f"{test_digit[found]}".ljust(25) + f"{right_digit:.1f}".ljust(14) + f"{right_style:.1f}")
print(f"\nover all 20 queries: right digit {np.mean(digit_hits):.2f}, right style {np.mean(style_hits):.2f}")
print(f"(picking images at random would give about 0.10 and {np.mean(test_style == 'bold'):.2f})")
```

```text
query                 digits of the top 5      right digit   right style
'a bold three'        [3 3 3 3 3]              1.0           1.0
'a thin three'        [3 3 3 3 3]              1.0           1.0
'a bold eight'        [8 8 8 8 8]              1.0           0.8
'a thin eight'        [8 8 8 8 8]              1.0           0.4

over all 20 queries: right digit 1.00, right style 0.92
(picking images at random would give about 0.10 and 0.49)
```

Three lines of work: embed the sentence, take dot products with the stored image vectors, sort. Notice that the image vectors were computed once, before any query was known. That is what makes this kind of search cheap.

The digit is right in every one of the 100 results. The style is right in 92%, well above the 49% of chance, and clearly less reliable than the digit. Look at "a thin eight": all five results are eights, and only two of them are thin. Part of the reason is supply. Eights use a lot of ink, and only 5 of the 32 held-out eights count as thin, so there are few right answers to find. The other part is how the model was trained. Every caption named the digit, and the digit was what told a caption apart from most of the others in a batch, so the digit is learned thoroughly. The style word appeared in three templates out of five and only mattered when another caption in the batch named the same digit. The model learned it, with less force.

A real system has the same character. The main subject of a query is matched well, and the modifiers ("thin", "left-facing", "two of them") are matched less reliably, in proportion to how often captions mentioned them and how often they were needed to tell training pairs apart.

</details>

## Exercise 4: Batch size and the negatives it brings

Open the "Run it" tab and pick `exercise_4_batch_size_and_negatives.py` from the file list. It trains the lesson's model with batches of 64 and reports two zero-shot scores on held-out images: which digit, and bold or thin. Complete the two TODOs: train with batches of 4, 16 and 64, giving each run the same total number of training pairs (so small batches take more steps), and write `same_digit_negatives`, which estimates how many other pairs in a random batch show the same digit as a given pair. You are done when the table has three rows and no `nan`. Which of the two scores depends on the batch size, and how does the third column explain it?

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TEMPLATES = ["a {style} {name}", "the {style} digit {name}", "a handwritten {name}",
             "{style} number {name}", "a picture of a {name}"]
VOCAB = sorted(set(" ".join(TEMPLATES).replace("{style}", "bold thin").replace("{name}", "").split())
               | set(NAMES))
WORD_ID = {word: i for i, word in enumerate(VOCAB)}
DIM, TEMPERATURE = 16, 0.1

# --- The lesson's paired data: every image gets one templated caption ----------------------
digits = load_digits()
pixels = digits.data / 16.0
labels = digits.target
ink = pixels.sum(axis=1)                                  # how heavy the strokes are
style = np.where(ink > np.median(ink), "bold", "thin")
images = np.hstack([pixels, np.ones((len(pixels), 1))])   # 64 pixels and a constant 1 (a bias)
rng = np.random.default_rng(0)
order = rng.permutation(len(images))
train_idx, test_idx = order[:1400], order[1400:]
template_of = rng.integers(0, len(TEMPLATES), len(images))
captions = [TEMPLATES[t].format(style=style[i], name=NAMES[labels[i]]) for i, t in enumerate(template_of)]


def bag_of_words(sentences):
    out = np.zeros((len(sentences), len(VOCAB)))
    for row, sentence in enumerate(sentences):
        for word in sentence.split():
            if word in WORD_ID:
                out[row, WORD_ID[word]] += 1
    return out


caption_vectors = bag_of_words(captions)


# --- The lesson's two linear encoders and the symmetric contrastive loss ---------------------
def unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def softmax(scores, axis):
    exp = np.exp(scores - scores.max(axis=axis, keepdims=True))
    return exp / exp.sum(axis=axis, keepdims=True)


def loss_and_grads(p, x, c):
    batch = len(x)
    raw_i, raw_t = x @ p["W_image"], c @ p["W_text"]
    img, txt = unit(raw_i), unit(raw_t)
    logits = img @ txt.T / TEMPERATURE
    p_rows, p_cols = softmax(logits, axis=1), softmax(logits, axis=0)
    diag = np.arange(batch)
    loss = -0.5 * (np.log(p_rows[diag, diag]).mean() + np.log(p_cols[diag, diag]).mean())
    d_logits = 0.5 * (p_rows + p_cols - 2 * np.eye(batch)) / batch
    d_img, d_txt = d_logits @ txt / TEMPERATURE, d_logits.T @ img / TEMPERATURE
    d_raw_i = (d_img - img * (img * d_img).sum(axis=1, keepdims=True)) / np.linalg.norm(raw_i, axis=1, keepdims=True)
    d_raw_t = (d_txt - txt * (txt * d_txt).sum(axis=1, keepdims=True)) / np.linalg.norm(raw_t, axis=1, keepdims=True)
    return loss, {"W_image": x.T @ d_raw_i, "W_text": c.T @ d_raw_t}


def train(batch=64, steps=400, seed=1):
    """Train both encoders with Adam on random batches of image-caption pairs."""
    r = np.random.default_rng(seed)
    p = {"W_image": r.normal(0, 0.1, (images.shape[1], DIM)), "W_text": r.normal(0, 0.1, (len(VOCAB), DIM))}
    moment = {k: np.zeros_like(v) for k, v in p.items()}
    second = {k: np.zeros_like(v) for k, v in p.items()}
    for step in range(1, steps + 1):
        rows = train_idx[r.integers(0, len(train_idx), batch)]
        loss, grads = loss_and_grads(p, images[rows], caption_vectors[rows])
        for k in p:
            moment[k] = 0.9 * moment[k] + 0.1 * grads[k]
            second[k] = 0.999 * second[k] + 0.001 * grads[k] ** 2
            p[k] -= 0.01 * (moment[k] / (1 - 0.9 ** step)) / (np.sqrt(second[k] / (1 - 0.999 ** step)) + 1e-8)
    return p


def embed_images(p, x):
    return unit(x @ p["W_image"])


def embed_text(p, sentences):
    return unit(bag_of_words(sentences) @ p["W_text"])


def evaluate(p):
    """Zero-shot accuracy on held-out images: which digit, and bold or thin."""
    test_vectors = embed_images(p, images[test_idx])
    digit = (test_vectors @ embed_text(p, [f"a handwritten {n}" for n in NAMES]).T).argmax(axis=1)
    bold = (test_vectors @ embed_text(p, ["a thin digit", "a bold digit"]).T).argmax(axis=1)
    return (digit == labels[test_idx]).mean(), (bold == (style[test_idx] == "bold")).mean()


def same_digit_negatives(batch, trials=2000):
    """Average number of OTHER pairs in a random batch that show the same digit as a given pair."""
    r = np.random.default_rng(5)
    train_labels = labels[train_idx]
    total = 0
    for _ in range(trials):
        drawn = train_labels[r.integers(0, len(train_labels), batch)]
        total += int((drawn[1:] == drawn[0]).sum())
    return total / trials


PAIRS = 25600                       # every run sees this many image-caption pairs in total
print("batch   steps   same-digit negatives   digit accuracy   bold/thin accuracy")
for batch in (4, 16, 64):
    steps = PAIRS // batch
    digit_accuracy, style_accuracy = evaluate(train(batch=batch, steps=steps))
    print(f"{batch:>5} {steps:>7} {same_digit_negatives(batch):>15.1f} {digit_accuracy:>19.3f} {style_accuracy:>16.3f}")
```

```text
batch   steps   same-digit negatives   digit accuracy   bold/thin accuracy
    4    6400             0.3               0.957            0.783
   16    1600             1.5               0.985            0.869
   64     400             6.3               0.990            0.859
```

Every run saw 25,600 pairs. The digit accuracy changes little: 0.957 with batches of 4, and 0.985 and 0.990 with 16 and 64. Repeating the experiment with other random seeds moves each of those by a point or two, so only the gap at batch 4 deserves any attention, and it is small. The bold or thin accuracy is where the batch size shows: 0.783 with batches of 4 against 0.869 and 0.859 with 16 and 64. Over four seeds, batches of 4 gave between 0.72 and 0.84 on that task, and batches of 64 between 0.83 and 0.89.

The third column says why. A caption's style word only matters when another caption in the batch names the same digit. Otherwise the digit's name settles the matter and the loss gives no reason to look at stroke weight. With batches of 4 there is on average 0.3 of a same-digit negative: most batches contain none, and the style words get a training signal only now and then. With batches of 64 there are about six in every batch.

A negative that differs from the right answer only in a detail is called a **hard negative**. Details are learned from hard negatives and from nothing else. In our toy there are ten digits, so a batch of 16 already brings enough of them. In real data there are millions of different things to depict. A small batch then almost never contains two captions about the same kind of object, and the model can get by on a rough idea of each image. That is the reason published contrastive models were trained with very large batches, and why some methods go looking for hard negatives on purpose.

One caution about the method. Giving every run the same number of steps instead would have made the small batches look far worse, but mostly because they would have seen far less data. When you compare batch sizes, decide what is held equal, and say so.

</details>
