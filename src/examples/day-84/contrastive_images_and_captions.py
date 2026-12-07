"""
Lesson 84 Example: Contrastive learning of images and captions, in numpy

Two encoders, one for images and one for text, are trained so that a picture and
its own caption land close together in a shared space, and a picture and somebody
else's caption land far apart. Nobody tells the model that there are ten classes.

  images    8x8 handwritten digits (scikit-learn), 64 numbers each
  captions  short templated sentences made in this file, e.g. "a bold three",
            "a handwritten seven", turned into bag-of-words vectors (word counts)
  encoders  ONE linear layer each, into a shared space of 16 numbers
  loss      the symmetric contrastive loss, gradients by hand, gradient-checked

After training we look at the similarity matrix, retrieve in both directions, and
classify held-out images "zero-shot": by comparing them with sentences.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TEMPLATES = ["a {style} {name}", "the {style} digit {name}", "a handwritten {name}",
             "{style} number {name}", "a picture of a {name}"]
# Every word the text encoder has a column for. The last four never occur in training.
VOCAB = sorted(set(" ".join(TEMPLATES).replace("{style}", "bold thin").replace("{name}", "").split())
               | set(NAMES)) + ["drawing", "numeral", "after", "photo"]
WORD_ID = {word: i for i, word in enumerate(VOCAB)}
DIM = 16               # size of the shared space
TEMPERATURE = 0.1      # divides the similarities before the softmax

# --- 1. Paired data: every image gets one caption ----------------------------------------
digits = load_digits()
pixels = digits.data / 16.0                               # (1797, 64)
labels = digits.target
ink = pixels.sum(axis=1)                                  # total brightness: how heavy the strokes are
images = np.hstack([pixels, np.ones((len(pixels), 1))])   # a constant 1 gives the encoder a bias
style = np.where(ink > np.median(ink), "bold", "thin")
rng = np.random.default_rng(0)
order = rng.permutation(len(images))
train_idx, test_idx = order[:1400], order[1400:]
template_of = rng.integers(0, len(TEMPLATES), len(images))
captions = [TEMPLATES[t].format(style=style[i], name=NAMES[labels[i]]) for i, t in enumerate(template_of)]


def bag_of_words(sentences):
    """Each sentence -> a vector of word counts over VOCAB. Unknown words are ignored."""
    out = np.zeros((len(sentences), len(VOCAB)))
    for row, sentence in enumerate(sentences):
        for word in sentence.split():
            if word in WORD_ID:
                out[row, WORD_ID[word]] += 1
    return out


caption_vectors = bag_of_words(captions)
print(f"{len(images)} image-caption pairs, vocabulary of {len(VOCAB)} words. Three pairs:")
for i in train_idx[:3]:
    print(f"   image {i:>4} (64 pixels, ink {ink[i]:.1f})  <->  '{captions[i]}'")


# --- 2. Two encoders and the contrastive loss ------------------------------------------------
def unit(v):
    """Scale every row to length 1, so a dot product is a cosine similarity (Day 11)."""
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def softmax(scores, axis):
    exp = np.exp(scores - scores.max(axis=axis, keepdims=True))
    return exp / exp.sum(axis=axis, keepdims=True)


def embed_images(p, x):
    return unit(x @ p["W_image"])


def embed_text(p, sentences):
    return unit(bag_of_words(sentences) @ p["W_text"])


def loss_and_grads(p, x, c):
    """x: (batch, 65) images, c: (batch, vocab) captions; row i of x belongs with row i of c."""
    batch = len(x)
    raw_i, raw_t = x @ p["W_image"], c @ p["W_text"]
    img, txt = unit(raw_i), unit(raw_t)
    logits = img @ txt.T / TEMPERATURE                     # (batch, batch): every image with every caption
    p_rows = softmax(logits, axis=1)                       # each image chooses among the captions
    p_cols = softmax(logits, axis=0)                       # each caption chooses among the images
    diag = np.arange(batch)                                # the right answer for row i is column i
    loss = -0.5 * (np.log(p_rows[diag, diag]).mean() + np.log(p_cols[diag, diag]).mean())
    d_logits = 0.5 * (p_rows + p_cols - 2 * np.eye(batch)) / batch
    d_img, d_txt = d_logits @ txt / TEMPERATURE, d_logits.T @ img / TEMPERATURE
    # Back through the scaling to length 1: remove the part of the gradient along the vector.
    d_raw_i = (d_img - img * (img * d_img).sum(axis=1, keepdims=True)) / np.linalg.norm(raw_i, axis=1, keepdims=True)
    d_raw_t = (d_txt - txt * (txt * d_txt).sum(axis=1, keepdims=True)) / np.linalg.norm(raw_t, axis=1, keepdims=True)
    return loss, {"W_image": x.T @ d_raw_i, "W_text": c.T @ d_raw_t}


def init_params(seed=1):
    r = np.random.default_rng(seed)
    return {"W_image": r.normal(0, 0.1, (images.shape[1], DIM)), "W_text": r.normal(0, 0.1, (len(VOCAB), DIM))}


# --- 3. Gradient check ------------------------------------------------------------------------
params = init_params()
xb, cb = images[train_idx[:6]], caption_vectors[train_idx[:6]]
_, grads = loss_and_grads(params, xb, cb)
worst = 0.0
for name in params:
    values = params[name].reshape(-1)
    for i in np.flatnonzero(grads[name].reshape(-1))[::37][:8]:     # entries that the batch touches
        old = values[i]
        values[i] = old + 1e-6
        up = loss_and_grads(params, xb, cb)[0]
        values[i] = old - 1e-6
        down = loss_and_grads(params, xb, cb)[0]
        values[i] = old
        numeric = (up - down) / 2e-6
        worst = max(worst, abs(numeric - grads[name].reshape(-1)[i]) / (abs(numeric) + 1e-8))
print(f"\nGradient check: largest relative difference = {worst:.1e}")

# --- 4. Train ---------------------------------------------------------------------------------
# Ten held-out images, one of each digit, to watch the similarity matrix.
show = [int(test_idx[labels[test_idx] == d][0]) for d in range(10)]


def similarity(p, rows):
    return embed_images(p, images[rows]) @ embed_text(p, [captions[i] for i in rows]).T


before = similarity(params, show)
BATCH = 64
moment = {k: np.zeros_like(v) for k, v in params.items()}       # Adam (lesson 36)
second = {k: np.zeros_like(v) for k, v in params.items()}
print(f"\nBatch of {BATCH}: a model that cannot tell the pairs apart scores log({BATCH}) = {np.log(BATCH):.2f}")
for step in range(1, 401):
    rows = train_idx[rng.integers(0, len(train_idx), BATCH)]
    loss, grads = loss_and_grads(params, images[rows], caption_vectors[rows])
    for k in params:
        moment[k] = 0.9 * moment[k] + 0.1 * grads[k]
        second[k] = 0.999 * second[k] + 0.001 * grads[k] ** 2
        params[k] -= 0.01 * (moment[k] / (1 - 0.9 ** step)) / (np.sqrt(second[k] / (1 - 0.999 ** step)) + 1e-8)
    if step in (1, 50, 400):
        print(f"   step {step:>3}: loss {loss:.2f}")
after = similarity(params, show)

np.set_printoptions(linewidth=120, formatter={"float": lambda v: f"{v:5.2f}"})
print("\nSimilarity of 10 held-out images (rows) with their own 10 captions (columns), after training:")
print(after)
print(f"mean of the diagonal: before {before.diagonal().mean():.2f}, after {after.diagonal().mean():.2f};"
      f"  mean off the diagonal: before {(before.sum() - before.trace()) / 90:.2f},"
      f" after {(after.sum() - after.trace()) / 90:.2f}")

# --- 5. Retrieval in both directions, on held-out images ----------------------------------
test_images = embed_images(params, images[test_idx])
library = [t.format(style=s, name=n) for n in NAMES for t in TEMPLATES for s in ("bold", "thin")]
library = sorted(set(library))                                # every distinct caption the templates can make
best_caption = (test_images @ embed_text(params, library).T).argmax(axis=1)
hit = [NAMES[labels[i]] in library[j].split() for i, j in zip(test_idx, best_caption)]
print(f"\nImage -> text: the best of {len(library)} captions names the right digit for {np.mean(hit):.3f} of held-out images")
queries = [f"a handwritten {n}" for n in NAMES]
best_image = (embed_text(params, queries) @ test_images.T).argmax(axis=1)
print("Text -> image: digit shown by the best image for 'a handwritten zero' ... 'a handwritten nine':",
      labels[test_idx][best_image])


# --- 6. Zero-shot classification: the classes are sentences ---------------------------------
def zero_shot(sentences):
    """Give each held-out image the label whose sentence it is most similar to."""
    return (test_images @ embed_text(params, sentences).T).argmax(axis=1)


truth = labels[test_idx]
print("\nZero-shot classification of held-out images (no classifier was trained):")
for wording in ("a handwritten {}", "a picture of the handwritten digit {}", "a drawing of the numeral {}"):
    accuracy = (zero_shot([wording.format(n) for n in NAMES]) == truth).mean()
    print(f"   '{wording.format('...')}'".ljust(48) + f"{accuracy:.3f}")
bold = (zero_shot(["a thin digit", "a bold digit"]) == (style[test_idx] == "bold")).mean()
print("   a new task: 'a thin digit' or 'a bold digit'".ljust(48) + f"{bold:.3f}")
after_pred = zero_shot([f"the digit after {NAMES[d - 1]}" for d in range(10)])   # class d = "after d-1"
print("   'the digit after ...' (a relation)".ljust(48) + f"{(after_pred == truth).mean():.3f}"
      f"   (it answers the digit that was named: {(after_pred == (truth + 1) % 10).mean():.3f})")

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, matrix, title in ((axes[0], before, "before training"), (axes[1], after, "after training")):
    ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set(title=f"image-caption similarity, {title}", xlabel="caption", ylabel="image")
plt.tight_layout()
plt.show()
