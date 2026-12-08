"""
Lesson 84, Exercise 4: Batch size and the negatives it brings

In contrastive training the other pairs in the batch are the wrong answers
(the negatives) that each image must reject. A bigger batch brings more of them,
and more of the difficult kind. Here a difficult negative is a caption that names
the SAME digit and differs only in style: "a bold three" against "a thin three".

The script trains the lesson's model once, with batches of 64, and scores it on
two zero-shot tasks: which digit, and bold or thin. Complete the TODOs to repeat
that for batches of 4 and 16, giving every run the SAME number of training pairs.
"""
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
    """Average number of OTHER pairs in a random batch that show the same digit as a given pair.

    TODO 2: estimate it by sampling. Repeat `trials` times: draw `batch` random training
    labels with labels[train_idx][r.integers(0, 1400, batch)], and count how many of the
    others equal the first one. Return the average count.
    """
    return float("nan")


PAIRS = 25600                       # every run sees this many image-caption pairs in total
print("batch   steps   same-digit negatives   digit accuracy   bold/thin accuracy")
# TODO 1: loop over the batch sizes 4, 16 and 64. For each, the number of steps is
#         PAIRS // batch, so that small batches get more steps and all runs see the same
#         amount of data. Print one row per batch size in the format below.
for batch in (64,):
    steps = PAIRS // batch
    digit_accuracy, style_accuracy = evaluate(train(batch=batch, steps=steps))
    print(f"{batch:>5} {steps:>7} {same_digit_negatives(batch):>15.1f} {digit_accuracy:>19.3f} {style_accuracy:>16.3f}")
