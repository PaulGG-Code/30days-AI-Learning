
# Lesson 86: One model, many senses: training multimodal models

## A traveller who reads, looks and listens

Our explorer has spent three lessons collecting senses. Lesson 83 turned a picture into a row of patch vectors. Lesson 84 trained an image encoder and a text encoder to agree. Lesson 85 turned sound into frames. Each time the journey stopped at the door of the language model.

This lesson goes through the door. A **multimodal** model is one that handles more than one kind of data (a kind of data is called a **modality**: text, images, audio, video). There are two published ways to bring another modality into a language model, and they differ in one consequence that matters a great deal: whether the model can only read the new modality or can also write it. We build the central piece of the second way in numpy, a learned codebook that turns a digit into sixteen token ids, and then look at how such models are trained, how they fail, and why they raise harder questions of safety.

## Two doors into a language model

**Door one: continuous embeddings.** This is lesson 83. An encoder turns the image (or the audio) into a sequence of vectors, a small projector maps them to the language model's width, and they are placed in the input sequence where the embeddings of text tokens would go. The vectors can take any values, which is what "continuous" means here.

**Door two: discrete tokens.** A separate model, a tokeniser for images or audio, turns the input into a sequence of whole numbers from a fixed list, exactly as lesson 59's tokeniser does for text. Those numbers are added to the language model's vocabulary. They get rows in the embedding table like any word, and columns in the output layer.

| | Continuous embeddings | Discrete tokens |
|---|---|---|
| What enters the model | vectors from an encoder, through a projector | ids from a codebook, embedded like words |
| Detail kept | whatever the encoder keeps | limited by the size of the codebook |
| Can the model produce it? | not in the simple design: its output layer only chooses among token ids | yes: an image or sound is predicted token by token, like text |
| Usual role | understanding images and audio | generating them, and models that do both |

The last two rows are the reason both exist. A language model writes by choosing the next id from its vocabulary (lesson 41). If images are ids, the same machinery that writes sentences writes images. The price is in the second row, and the rest of the numpy work in this lesson measures it.

## Vector quantisation: a codebook of typical patches

How do you turn a patch of pixels, which can take a vast number of different values, into one of a few ids? Keep a list of typical patches, and replace each real patch by the number of the list entry closest to it. The list is the **codebook**, its entries are **codes**, and the replacement is **vector quantisation**. (Lesson 42 used "quantisation" for storing weights with fewer bits. The word means the same thing in both places: rounding to the nearest of a limited set of values. There the things rounded were single numbers. Here they are whole vectors.)

The codebook is learned from data. The simplest method is **k-means**, the clustering algorithm of Day 4: start with `K` patches picked from the data, then repeat two steps. Assign every training patch to its nearest code. Move every code to the average of the patches assigned to it.

```python
    for _ in range(rounds):
        ids = nearest_code(points, codebook).astype(int)
        chosen = np.bincount(ids, minlength=k)          # how many points picked each code
        sums = np.stack([np.bincount(ids, weights=points[:, j], minlength=k)
                         for j in range(points.shape[1])], axis=1)
        means = sums / np.maximum(chosen, 1)[:, None]
        codebook = np.where(chosen[:, None] > 0, means, codebook)   # a code nobody chose stays put
```

Our data is that of lesson 83: 8 by 8 digits cut into sixteen 2 by 2 patches. With `K = 16`, encoding an image means finding the nearest code for each of its sixteen patches, and decoding means looking each id up in the codebook and putting the patches back in place:

```python
def encode(imgs, codebook):
    """(count, 8, 8) images -> (count, 16) token ids."""
    p = patchify(imgs)
    return nearest_code(p.reshape(-1, PATCH * PATCH), codebook).reshape(len(imgs), 16)


def decode(ids, codebook):
    """(count, 16) token ids -> (count, 8, 8) images: look every id up in the codebook."""
    return unpatchify(codebook[ids])
```

Here is one held-out image, a handwritten 2, with the original on the left and the image rebuilt from its sixteen ids on the right:

```text
Image 372 (a 2) and its reconstruction from 16 token ids:
    0  3 13 16  9  0  0  0       0  2 14 14 14  2  0  0
    0 10 15 13 15  2  0  0       1 10 15 14 13  2  0  0
    0 15  4  4 16  1  0  0       1 11  1  5 14  2  0  0
    0  0  0  5 16  2  0  0       0  7  0  2 13  2  0  0
    0  0  1 14 13  0  0  0       0  0  5 14 10  1  0  0
    0  0 10 16  5  0  0  0       0  0 14 12  3  0  0  0
    0  4 16 13  8 10  9  1       1  5 14 14  5 14 10  1
    0  2 16 16 14 12  9  1       0  2 15 14 14 12  3  0
its token ids, as the 4x4 grid of patches:
[[ 2 15 10  6]
 [ 3  7 10  6]
 [ 6  1  4  6]
 [ 7 15  1  4]]
```

The shape of the 2 survives. The exact values do not: the bright 16s have become 14s, and one faint stroke at the left of the fourth row has appeared from nowhere, because the nearest code to that patch happened to have ink there. Code 6 appears four times. It is the empty patch, the most common one in any digit.

## What is lost: codebook size, bits and error

A token from a codebook of `K` entries takes `log2(K)` bits to write down (lesson 54), so sixteen tokens from a codebook of 16 take `16 * 4 = 64` bits. The original image has 64 pixels with 17 possible brightness levels each, about 262 bits. The example repeats the experiment for eight codebook sizes and measures the error on held-out images, as the root mean squared difference per pixel on the 0 to 16 scale:

```text
Original image: 64 pixels x log2(17) bits = 262 bits
codebook   bits per   total   smaller   error per pixel   digit accuracy   codes
  size K     token     bits      by       (0..16 scale)    from ids alone    used
      2         1        16     16.3x          4.08             0.650          2
      4         2        32      8.2x          3.12             0.824          4
      8         3        48      5.4x          2.54             0.917          8
     16         4        64      4.1x          1.91             0.935         16
     32         5        80      3.3x          1.52             0.929         32
     64         6        96      2.7x          1.20             0.935         64
    128         7       112      2.3x          0.99             0.924        128
    256         8       128      2.0x          0.80             0.892        254
```

Every doubling of the codebook costs one more bit per token and removes a slice of the error. The error never reaches zero. This is **lossy** compression: what is rounded away is gone. The example's first figure shows the same thing to the eye: rough shapes at `K = 4`, close copies at `K = 64`.

## Do the ids carry the content?

A reconstruction that looks right is one test. The test that matters for a language model is another: is the meaning of the image available from the ids alone? The fifth column answers it with the simplest model over token sequences we can write. For each digit, each of the sixteen positions and each code, it counts how often that code occurred at that position in training images of that digit. A new image is given the digit under which its sixteen tokens are most probable.

```python
def fit_counts(ids, y, k):
    """log P(token | digit, position), from counts with add-one smoothing. Shape (10, 16, k)."""
    counts = np.ones((10, 16, k))
    np.add.at(counts, (y[:, None], np.arange(16)[None, :], ids), 1)
    return np.log(counts / counts.sum(axis=2, keepdims=True))
```

This model never sees a pixel. It treats the ids as arbitrary symbols, as a language model treats token ids. With sixteen codes it identifies 93.5% of held-out digits, against 98% for lesson 83's classifier on raw pixels. Sixteen 4-bit symbols carry most of what the image is.

Now read down that column. It rises quickly, flattens, and then falls: 0.892 at `K = 256`, although the reconstruction there is the best in the table. A bigger vocabulary spreads the same 1,400 training images over more symbols, so each symbol is seen less often, and two patches that look almost alike get different ids that the counting model must learn separately. Nothing tells it that code 17 and code 203 are near neighbours. This is a real trade-off in tokeniser design. A larger codebook is better for reconstruction and harder for the model that has to learn from the tokens.

## Reading and writing images as tokens

To a language model, image tokens are more vocabulary. Give them ids after the text ids, and add two special tokens (lesson 59) that mark where an image begins and ends:

```text
In a vocabulary of 1000 text tokens + 16 image tokens + 2 markers, image 372 is:
   [1016, 1002, 1015, 1010, 1006, 1003, 1007, 1010, 1006, 1006, 1001, 1004, 1006, 1007, 1015, 1001, 1004, 1017]
```

Writing is the same path backwards: produce sixteen ids, then decode them through the codebook. The example does this in the crudest possible way, by taking the most frequent training token at each position for the digit 3:

```text
An image 'written' as token ids for the digit 3: [ 6  8 14  6  6  2  8  6  6  6 12  5  6  9  1  4]
[[ 0  0 12 13 14 13  0  0]
 [ 0  0 14  5  8 15  0  0]
 [ 0  0  0  2 12 13  0  0]
 [ 0  0  1 10 14  5  0  0]
 [ 0  0  0  0 12 14  3  0]
 [ 0  0  0  0  2  8  9  0]
 [ 0  0  3  4  5 14 10  1]
 [ 0  0 12 14 14 12  3  0]]
```

That is a 3, produced by choosing ids and looking them up. A real model replaces the frequency table with a transformer that predicts each image token from the text of the request and all the image tokens before it.

Here is how the toy differs from published image tokenisers. Ours quantises raw pixels in 2 by 2 patches, with a codebook from k-means, and decodes by pasting codes side by side. A published tokeniser has three learned parts trained together: an encoder network that turns the image into a grid of vectors, each summarising a region; the codebook, applied to those vectors; and a decoder network that turns the grid of codes back into a smooth image. Choosing the nearest code is not a differentiable step, so the training uses a workaround: the decoder's gradient is copied straight past the quantisation to the encoder, and the codes are pulled towards the encoder outputs assigned to them, which is k-means running inside the training loop. At that scale an image becomes a few hundred to a few thousand tokens from a codebook of thousands of entries. A known hazard is that many codes end up never being used (exercise 3 shows how to check). Audio codecs (lesson 85) use several codebooks in a row, each quantising what the previous one left over (exercise 4).

Tokens are not the only way to generate. The other published route keeps the language model in text: it writes a description, or produces vectors, which **condition** a separate diffusion model (lesson 46) that makes the image. Token generation gives one model and one training objective for everything. Conditioning a diffusion model keeps two specialised parts and a connection between them. Published systems of both kinds exist, and combinations of them.

## Training in stages

For the first door, encoder plus projector, published recipes usually train in stages, and the reason is worth understanding. At the start the vision encoder is good (it was pre-trained, for instance contrastively as in lesson 84), the language model is good, and the projector between them is random. If everything were trained at once, the language model would receive meaningless vectors and large gradients from them, and could be damaged while the projector was still finding its feet.

1.  **Alignment.** Freeze the encoder and the language model. Train only the projector, on a large set of images with captions, to make the language model's next-token loss on the caption small. The projector learns to put image vectors where the language model can read them. The quantity being trained is tiny, so this stage is cheap.
2.  **Joint training.** Now train more of the system, the projector and all or part of the language model (sometimes through LoRA, lesson 42, and sometimes the encoder too), on mixed data: questions and answers about images, documents and charts, conversations that refer to pictures, and text-only examples, so that the model does not lose its language skills while it gains sight.

The training signal is nothing new. It is cross-entropy on the next text token, with the image vectors sitting in the context. For the second door, the model is trained on sequences in which text tokens and image or audio tokens are interleaved, with the same loss on both kinds.

## How these models are evaluated, and how they fail

Evaluation uses sets of images with questions whose answers are known: describing, reading documents and charts, locating objects, counting. Three failures are characteristic enough to test for by name.

*   **Describing what is not there.** Asked about a kitchen photograph, a model may mention a kettle because kitchens usually have one. The language model's expectations fill in what the image vectors did not settle. A direct test is to ask about objects that are plausible and absent, and count how often the model says yes.
*   **Counting and spatial relations.** "How many chairs?" and "is the cup left of the plate?" are answered far less reliably than "what is this?". Lesson 84 showed where that begins: an encoder trained to match captions learns what is present more than how many or where.
*   **Text in images.** Reading small, rotated or handwritten text depends on the resolution the model actually received (lesson 83) and fails without warning below it.

One check belongs in every evaluation: run the questions with the image removed. If the score barely falls, the test was measuring the language model's guesses, not its sight.

## Why safety and privacy get harder

Everything lesson 45 said about untrusted input applies, with three additions.

Instructions can arrive in a picture. Text inside an image, on a sign or a screenshot or hidden in a corner, reaches the model as content it may follow. Filters that inspect the typed prompt never see it. An image input also varies continuously, so it can be adjusted by tiny amounts that a person cannot see and that steer the model, which a short list of text tokens does not allow in the same way.

Meaning can be split. A harmless picture and a harmless sentence can combine into a harmful request, and a check that looks at each part alone passes both.

Images and audio carry personal information that their owner never typed: faces, voices, home interiors, documents on a desk, the place a photograph was taken. A model that can describe a picture can be asked who is in it and where they are. A model that can write audio tokens can imitate a voice from a sample. These are capabilities to decide about deliberately, in what a system is trained on, what it will do, and what it tells people it has produced.

## Common mistakes, and how to know it works

*   **Judging a tokeniser by reconstruction alone.** Our table had its best reconstruction and one of its worst classification scores in the same row. Measure what the downstream model can learn from the tokens.
*   **Not checking codebook usage.** A codebook in which a handful of codes do all the work is a smaller codebook than you are paying for.
*   **Forgetting the sequence length.** Tokens per image times images per conversation is context spent (lesson 83).
*   **Training everything from the first step.** Align the projector first.
*   **Evaluating without the no-image check.**

You know the pieces work when reconstructions are recognisable, the ids alone support a simple classifier, every code is used, and the full model's score falls sharply when the image is taken away.

When not to build any of this: if the task is reading printed text, extract the text. If it is a fixed classification with labels, train a classifier on a pre-trained encoder. A multimodal language model earns its cost when the questions are open and not known in advance.

## Where this leads

Our explorer's model now has more than one sense, and we have seen both doors, measured what the second one costs, and listed the ways the result goes wrong. Several of those failures share a question we could not answer from outside: when the model says there is a kettle, was a kettle represented somewhere inside it, or did the words arrive from habit? Lesson 87 begins the stage that looks inside. It starts with probing: training a small classifier on a network's internal vectors to find out what they represent.

---

*"Give the reader a second sense and it will describe more of the world, including, now and then, parts of it that are not there."*

**End of Lesson 86**

---
