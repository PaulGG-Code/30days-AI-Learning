These exercises practise choosing between the two ways into a language model, planning how to train and test a model that reads images, and then building the two halves of a vector quantiser and stacking two of them.

## Exercise 1: Which door for which product?

A team is planning three features on top of the same language model. (a) An assistant that answers questions about photographs of engineering drawings, where small dimension labels matter. (b) A voice assistant that should answer aloud, in a consistent voice, and react to the user's tone. (c) A tool that produces a simple icon from a text description. For each, say whether you would bring the modality in as continuous embeddings from an encoder, as discrete tokens from a codebook, or with a separate generator, and give the reason. The lesson's table of error against codebook size is evidence for one of your answers: say which.

<details>
<summary>Show answer</summary>

**(a) Engineering drawings: continuous embeddings.** The model only has to read the image. It never has to produce one, so the main advantage of tokens is not needed, and their main cost is: quantisation is lossy. The lesson's table is the evidence. Even the largest codebook left an error of 0.80 per pixel, and the reconstruction of the 2 gained a stroke that was not in the original. A small dimension label on a drawing is exactly the kind of detail that rounding to the nearest code can damage or invent. An encoder with a projector keeps whatever detail the encoder kept. The work then goes into resolution: tile the drawing so that the labels are legible at the size the encoder sees (lesson 83), and test by asking the model to transcribe labels.

**(b) Voice assistant: discrete audio tokens** (or at least an audio-token output). The model must produce sound, so the sound has to be something its output layer can choose: token ids from an audio codec, decoded to a waveform by the codec's decoder. Reading the user's speech as audio (tokens or encoder vectors) instead of as a transcript is also what lets the model react to tone, because a transcript has thrown the tone away. The cheaper design, a speech recogniser in front and a speech synthesiser behind a text model, is a reasonable first version. It will have a consistent voice. It will not hear how something was said.

**(c) Icons from text: either tokens or a separate generator.** The model must produce an image. Two workable designs: image tokens predicted by the language model and decoded by the tokeniser's decoder, or a text description passed to a separate image generator such as a diffusion model. For a team that already has a language model and wants one feature, the separate generator is usually the smaller project, because nothing about the language model has to be retrained. Image tokens make sense when generation is central enough to justify training the model on interleaved text and image tokens.

The general rule from the lesson's table: if the model only needs to understand a modality, prefer continuous embeddings. If it needs to produce the modality, something discrete or a separate generator is required.

</details>

## Exercise 2: A plan for teaching a model to read charts

You have a good text-only language model, a pre-trained vision encoder, 2 million images with captions, and 80,000 examples of a chart with a question and its answer. A colleague proposes to connect the encoder to the language model with a new projector and train everything at once on the 80,000 chart examples. Write a better plan: what is trained on what, in which order, and why. Then name two checks that would tell you whether the finished model is really reading the charts.

<details>
<summary>Show answer</summary>

**What is wrong with the proposal.** The projector starts random, so at first the language model receives meaningless vectors where the image should be. Training all the weights at that moment sends large, uninformative gradients into a model that was working well. And 80,000 narrow examples are few for a large model: it can fit them, forgetting some of its general language ability along the way, and still not have learned to see.

**A staged plan.**

1.  **Alignment.** Freeze the vision encoder and the language model. Train only the projector on the 2 million captioned images, with the ordinary next-token loss on the caption. This teaches the projector to place image vectors where the language model can use them, and it cannot hurt the language model, whose weights do not change. Stop when the held-out caption loss flattens.
2.  **Joint training on mixed data.** Unfreeze the projector and the language model (fully, or through LoRA adapters if the budget is small) and train on a mixture: the 80,000 chart examples, a share of the captioned images, and text-only examples of the kind the model was already good at. The mixture is there so that the model gains chart reading without losing other skills. Use a low learning rate. The language model is being adjusted, not retrained.
3.  **Hold data back first.** Before either stage, set aside some thousands of chart examples, split by chart and not by question, so that no chart in the test set was seen in training with a different question (a leak between training and test data, of the kind lesson 61 warned about).

**Two checks that it is reading the charts.**

*   **Remove the image.** Run the held-out questions with the chart replaced by a blank image. Many chart questions can be guessed ("which year was highest?" is often the last year). If accuracy with the blank is close to accuracy with the chart, the model has learned the habits of the question writers and not the charts.
*   **Ask about what is not there, and about exact values.** Ask for a series that the chart does not contain, and count how often the model invents a value instead of saying it is absent. Ask it to read specific numbers off axes and compare them with the data the chart was drawn from. Reading small text and exact positions is where these models are weakest, and where a chart reader is most needed.

Also check the resolution the encoder receives. If axis labels are illegible after resizing, no amount of training in stage 2 will fix the answers.

</details>

## Exercise 3: Write the quantiser, and check the codebook

Open the "Run it" tab and pick `exercise_3_quantise_and_codebook_usage.py` from the file list. Write the two halves of vector quantisation yourself: `quantise`, which returns the id of the nearest code for every patch, and `decode`, which turns ids back into patches. Then complete the usage count. The script compares a codebook learned by k-means with a codebook of random values, both with 64 entries, on patches neither has seen. You are done when the learned codebook's error is about 1.2. Then compare the other columns: what is wrong with the random codebook besides its error?

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

# --- The lesson's data: 8x8 digits cut into sixteen 2x2 patches ------------------------------
digits = load_digits()
images = digits.images                                  # (1797, 8, 8), brightness 0..16
order = np.random.default_rng(0).permutation(len(images))
train_idx, test_idx = order[:1400], order[1400:]


def patchify(imgs):
    count = len(imgs)
    return imgs.reshape(count, 4, 2, 4, 2).transpose(0, 1, 3, 2, 4).reshape(count, 16, 4)


train_patches = patchify(images[train_idx[:500]]).reshape(-1, 4)    # 8,000 patches to learn from
test_patches = patchify(images[test_idx]).reshape(-1, 4)            # 6,352 patches to test on


def learn_codebook(points, k, seed=0, rounds=10):
    """k-means, as in the lesson: start from k different points, then assign and average."""
    rng = np.random.default_rng(seed)
    distinct = np.unique(points, axis=0)
    codebook = distinct[rng.permutation(len(distinct))[:k]].astype(float)
    for _ in range(rounds):
        distances = (points ** 2).sum(axis=1, keepdims=True) - 2 * points @ codebook.T + (codebook ** 2).sum(axis=1)
        ids = distances.argmin(axis=1).astype(int)
        chosen = np.bincount(ids, minlength=k)
        sums = np.stack([np.bincount(ids, weights=points[:, j], minlength=k) for j in range(points.shape[1])], axis=1)
        codebook = np.where(chosen[:, None] > 0, sums / np.maximum(chosen, 1)[:, None], codebook)
    return codebook


def quantise(points, codebook):
    """(count, 4) patches -> (count,) ids: the row of the codebook closest to each patch."""
    distances = ((points[:, None, :] - codebook[None, :, :]) ** 2).sum(axis=2)     # (count, K)
    return distances.argmin(axis=1)


def decode(ids, codebook):
    """(count,) ids -> (count, 4) patches: a table lookup."""
    return codebook[ids]


K = 64
codebooks = {
    "learned": learn_codebook(train_patches, K),
    "random": np.random.default_rng(1).uniform(0, 16, (K, 4)),
}
print(f"{len(test_patches)} test patches, codebooks of {K} entries (6 bits per patch)")
print("codebook   error per pixel   codes used < 10 times   share of the top code   effective codes")
for name, codebook in codebooks.items():
    ids = quantise(test_patches, codebook)
    error = np.sqrt(((decode(ids, codebook) - test_patches) ** 2).mean())
    usage = np.bincount(ids.astype(int), minlength=K)        # how often each code is chosen
    share = usage / usage.sum()
    entropy = -(share[share > 0] * np.log2(share[share > 0])).sum()      # bits (lesson 54)
    print(f"{name:<10} {error:>10.2f} {(usage < 10).sum():>18} {share.max():>24.2f} {2 ** entropy:>18.1f}")
```

```text
6352 test patches, codebooks of 64 entries (6 bits per patch)
codebook   error per pixel   codes used < 10 times   share of the top code   effective codes
learned          1.20                  0                     0.33               27.9
random           2.99                 12                     0.41               16.9
```

`quantise` is a nearest-neighbour search and `decode` is one line of indexing. That asymmetry is typical: encoding is a search, decoding is a lookup.

Both codebooks have 64 entries and cost 6 bits per patch. The learned one has an error of 1.20 and the random one 2.99. The other columns say why. Twelve of the random codes are used fewer than ten times in 6,352 patches: they sit at values that real patches almost never take, so they are entries paid for and not used. The effective number of codes, 2 to the power of the entropy of the usage (lesson 54), is 16.9 for the random codebook and 27.9 for the learned one. The random codebook has 64 names and works like a codebook of 17.

Notice that even the learned codebook is far from using its 64 codes equally: a third of all patches go to one code, the empty patch. That is the data's doing. Digits are mostly background, and k-means puts codes where the data is. It also means the real cost of these tokens is below 6 bits each: a code that occurs a third of the time can be written with fewer bits, which is the entropy coding of lesson 54.

In a learned tokeniser at full scale the same check matters more. The codes there start at random and are pulled towards the encoder's outputs during training, and codes that are never chosen never move. Counting how many codes are in use, and restarting the dead ones, is a routine part of training such a model.

</details>

## Exercise 4: Residual quantisation

Open the "Run it" tab and pick `exercise_4_residual_quantisation.py` from the file list. It prints the reconstruction error of a single codebook with 16 entries and with 256. Complete the TODOs to build a two-stage quantiser: a first codebook of 16, then a second codebook of 16 learned on the residuals, which are what is left of each patch after subtracting its first code. Each patch then has two ids and is rebuilt as the sum of two codes. You are done when the third row shows an error. Two ids from codebooks of 16 cost the same 8 bits as one id from a codebook of 256. Which is more accurate, and what does the other one have in its favour?

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

# --- The lesson's data: 8x8 digits cut into sixteen 2x2 patches ------------------------------
digits = load_digits()
images = digits.images                                  # (1797, 8, 8), brightness 0..16
order = np.random.default_rng(0).permutation(len(images))
train_idx, test_idx = order[:1400], order[1400:]


def patchify(imgs):
    count = len(imgs)
    return imgs.reshape(count, 4, 2, 4, 2).transpose(0, 1, 3, 2, 4).reshape(count, 16, 4)


train_patches = patchify(images[train_idx[:500]]).reshape(-1, 4)    # 8,000 patches to learn from
test_patches = patchify(images[test_idx]).reshape(-1, 4)            # 6,352 patches to test on


def learn_codebook(points, k, seed=0, rounds=10):
    """k-means, as in the lesson: start from k different points, then assign and average."""
    rng = np.random.default_rng(seed)
    distinct = np.unique(points, axis=0)
    codebook = distinct[rng.permutation(len(distinct))[:k]].astype(float)
    for _ in range(rounds):
        distances = (points ** 2).sum(axis=1, keepdims=True) - 2 * points @ codebook.T + (codebook ** 2).sum(axis=1)
        ids = distances.argmin(axis=1).astype(int)
        chosen = np.bincount(ids, minlength=k)
        sums = np.stack([np.bincount(ids, weights=points[:, j], minlength=k) for j in range(points.shape[1])], axis=1)
        codebook = np.where(chosen[:, None] > 0, sums / np.maximum(chosen, 1)[:, None], codebook)
    return codebook


def quantise(points, codebook):
    distances = ((points[:, None, :] - codebook[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1)


def rms(a, b):
    return np.sqrt(((a - b) ** 2).mean())


print("method                          ids per patch   bits per patch   codebook rows   error per pixel")
for k in (16, 256):
    book = learn_codebook(train_patches, k)
    error = rms(book[quantise(test_patches, book)], test_patches)
    print(f"one codebook, K = {k:<13} {1:>13} {np.log2(k):>16.0f} {k:>15} {error:>17.2f}")

# Stage 1: an ordinary codebook of 16.
first = learn_codebook(train_patches, 16)
train_residual = train_patches - first[quantise(train_patches, first)]     # what stage 1 got wrong
# Stage 2: a second codebook of 16, learned on the residuals.
second = learn_codebook(train_residual, 16)

# Encode the test patches: two ids each. Decode: add the two codes.
ids1 = quantise(test_patches, first)
ids2 = quantise(test_patches - first[ids1], second)
rebuilt = first[ids1] + second[ids2]
print(f"two codebooks, K = 16 and 16    {2:>13} {8:>16} {32:>15} {rms(rebuilt, test_patches):>17.2f}")
print("\nfirst test patch with ink:", test_patches[5].astype(int), "-> ids", (int(ids1[5]), int(ids2[5])))
print("   stage 1 code:", np.round(first[ids1[5]], 1), "  stage 2 correction:", np.round(second[ids2[5]], 1))
print("   sum:         ", np.round(rebuilt[5], 1))
```

```text
method                          ids per patch   bits per patch   codebook rows   error per pixel
one codebook, K = 16                        1                4              16              1.91
one codebook, K = 256                       1                8             256              0.80
two codebooks, K = 16 and 16                2                8              32              1.07

first test patch with ink: [4 4 0 5] -> ids (7, 10)
   stage 1 code: [0.5 5.5 0.1 1.9]   stage 2 correction: [ 2.5 -1.   1.3  2.9]
   sum:          [3.1 4.5 1.4 4.8]
```

At the same 8 bits per patch, the single codebook of 256 is more accurate (0.80 against 1.07). It is free to put its 256 codes anywhere, while the two-stage quantiser can only reach the 256 points that are sums of one of 16 codes and one of 16 corrections. The second stage still nearly halves the error of the first (1.91 to 1.07).

What the two-stage version has in its favour is the fourth column. It stores and searches 32 codebook rows where the single codebook needs 256. The difference grows quickly. Four stages of 256 codes describe as many combinations as a single codebook with more than four billion rows, which nobody could train or search, and need only 1,024 rows. It is also adjustable: decode with the first stage alone for a rough result, and add stages for more detail.

The printed example shows the mechanism on one patch. The first code is a rough match, the second code is a correction with positive and negative entries, and the sum is closer to the patch than either codebook could get in one step.

This is how the neural audio codecs of lesson 85 work: each short frame of sound is described by several ids, the first carrying the coarse content and the later ones adding detail. A language model that writes sound must then produce several ids per frame, and published systems differ in how they order and predict them.

</details>
