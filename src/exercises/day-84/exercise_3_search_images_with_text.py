"""
Lesson 84, Exercise 3: Search a pile of images with a sentence

The lesson's model puts images and sentences in one space. That makes a search
engine almost free: embed the query sentence, embed every image, and return the
images whose vectors are most similar to the query's.

The script trains the lesson's model (about a second). As given, search() returns
the first five held-out images whatever you ask for, so the scores are poor.
Complete the TODO, then read the two columns: how often are the results the right
DIGIT, and how often the right STYLE (bold or thin)?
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


params = train()
test_vectors = embed_images(params, images[test_idx])          # (397, 16), one unit vector per image


def search(query, k=5):
    """Return the positions (0..396) of the k held-out images that best match the sentence.

    TODO: embed the query with embed_text(params, [query]) (a 1 x 16 array), take its
    dot product with every row of test_vectors, and return the positions of the k
    largest scores, best first. np.argsort(-scores, kind="stable")[:k] does the sorting.
    """
    return np.arange(k)                                         # placeholder: ignores the query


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
