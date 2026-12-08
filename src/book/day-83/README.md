
# Lesson 83: How language models see: vision transformers and image tokens

## A mosaic for a reader of sequences

Our explorer has spent many lessons building a machine that reads sequences: tokens in, one after another, each turned into a vector, each allowed to look at the others through attention. Now someone hands that machine a photograph. A photograph is not a sequence. It has no first word and no next word. It is a rectangle.

The answer that published models settled on is the one a mosaic maker would give: cut the picture into small square tiles, lay the tiles out in a row, and hand the row to the machine. Nothing inside the transformer has to change. This lesson builds that step in numpy on small images of handwritten digits, trains a one-layer model on the resulting sequence, measures what the order of the tiles is worth, and then follows the same vectors into a language model. The stage that starts here is about everything that is not text: images in this lesson and the next, sound in lesson 85, and one model for all of them in lesson 86.

## An image is a grid of numbers

A greyscale image is a table of brightness values, one per pixel. Our worked example is the first image in scikit-learn's digits collection, a handwritten zero that is 8 pixels high and 8 wide:

```text
One image is a grid of numbers: (8, 8)
[[ 0  0  5 13  9  1  0  0]
 [ 0  0 13 15 10 15  5  0]
 [ 0  3 15  2  0 11  8  0]
 [ 0  4 12  0  0  8  8  0]
 [ 0  5  8  0  0  9  8  0]
 [ 0  4 11  0  1 12  7  0]
 [ 0  2 14  5 10 12  0  0]
 [ 0  0  6 13 10  0  0  0]]
```

A colour image has three such tables (red, green, blue), and a photograph has hundreds or thousands of pixels on each side, but it is the same kind of object. Lesson 37 handled it with convolution: a small filter slid over the grid, so that the network was built around the fact that neighbouring pixels belong together. This lesson takes the other road and turns the grid into something a transformer already accepts.

## Patches: turning the grid into a sequence

Why not make every pixel a token? Because attention compares every token with every other (lesson 40), so its cost grows with the square of the sequence length. A modest photograph of 224 by 224 pixels would be a sequence of 50,176 tokens, and one pixel on its own says almost nothing.

So we cut the image into **patches**: small squares of pixels, all the same size, that do not overlap. With 2 by 2 patches our 8 by 8 digit becomes a 4 by 4 grid of 16 patches. Each patch is then **flattened**: its pixels are written out as one short list. The patches are read like a page, left to right and top to bottom.

```python
def patchify(imgs, patch):
    """(count, 8, 8) images -> (count, number of patches, patch*patch) flattened patches."""
    count, height, width = imgs.shape
    rows, cols = height // patch, width // patch
    grid = imgs.reshape(count, rows, patch, cols, patch)       # split both axes
    grid = grid.transpose(0, 1, 3, 2, 4)                       # (count, rows, cols, patch, patch)
    return grid.reshape(count, rows * cols, patch * patch)     # read patches left to right, top to bottom
```

```text
Cut into 2x2 patches: (1797, 8, 8) -> (1797, 16, 4)   (16 patches of 4 pixels)
patch 5 of image 0 (row 1, column 1 of the patch grid): [15  2 12  0]
```

Check that against the grid above. Patch 5 sits in patch-row 1 and patch-column 1, which is pixel rows 2 to 3 and pixel columns 2 to 3: the values 15, 2 on one line and 12, 0 on the next. The `transpose` in the middle is what makes this come out right. Without it the code still runs and still returns an array of the right shape, but each "patch" is a jumble of pixels from different places. Always print one patch and find it in the image by eye.

Our image is now a sequence of 16 items with 4 numbers each. Published vision transformers do the same thing at a larger size: patches of around 14 or 16 pixels on a side, so that an image a couple of hundred pixels wide becomes a few hundred patches.

## From patch to token: one linear layer and a position

A transformer block expects every item in the sequence to be a vector of the model's width, written `D` here. A text token gets there by looking up a row in an embedding table (Day 11). A patch is not an id, so there is nothing to look up. Instead, one linear layer (a matrix multiplication, lesson 51) maps the patch's pixel values to `D` numbers. This is the **patch embedding**, and it is learned like every other weight.

One more thing is needed. Lesson 64 showed that attention by itself cannot tell in what order its inputs arrived: shuffle the tokens and each one gets the same result. For text that loses word order. For an image it loses the layout, and a 6 and a 9 are built from much the same pieces. So each patch slot gets a **position embedding**: a learned vector of `D` numbers, one per slot, added to whatever patch lands there.

```python
    tokens = x @ p["E"] + p["pos"]                       # (batch, N, D): the image as a sequence
```

That line is the whole idea of the **vision transformer**. `x` holds the flattened patches, `E` is the patch embedding matrix (4 by `D`), and `pos` is the table of position vectors (16 by `D`). After it, the image is a sequence of 16 vectors of width `D`, and from here on the code cannot tell that the vectors came from a picture.

Notice what the position table does not know. Slot 5 is directly below slot 1 in the image, but nothing tells the model so. It has 16 unrelated vectors and must learn from data which slots are neighbours. (Published models also use position schemes that encode the row and the column, including two-dimensional forms of lesson 64's rotations.)

## Attention over patches, then one answer

The rest is lesson 40 with one change: there is no causal mask. A language model must not look at later tokens because its job is to predict them. An image is given all at once, so every patch may attend to every other.

```python
    Q, K, V = tokens @ p["Wq"], tokens @ p["Wk"], tokens @ p["Wv"]
    weights = softmax(Q @ K.transpose(0, 2, 1) / np.sqrt(D))   # (batch, N, N), no mask: every patch sees all
    mixed = tokens + weights @ V                         # residual connection
    hidden = np.maximum(mixed @ p["W1"] + p["b1"], 0)    # ReLU layer, applied to every patch
    pooled = hidden.mean(axis=1)                         # (batch, HIDDEN): average over the patches
    logits = pooled @ p["W2"] + p["b2"]
```

A classifier needs one answer for the whole image, not sixteen. **Pooling** reduces the sequence to a single vector. Here we take the average over the patches (mean pooling). The other common choice is to put one extra learned vector, a **class token**, at the front of the sequence and read the answer from its position after the last block. The heavy example file does that.

The gradients are written by hand in `loss_and_grads`, and before any training the file compares them with finite differences, as lesson 35 taught:

```text
Gradient check: largest relative difference over 9 parameter arrays = 6.6e-07
```

## What position is worth: a measurement

Now the experiment. The same model is trained three times on 1,400 digits and tested on the other 397: once as described, once with the position vectors held at zero, and once on images whose patches were put in a different random order for every image.

```text
Model: 4458 parameters. Accuracy on 397 held-out digits:
   patches in order, with position vectors      0.940
   patches in order, position vectors removed   0.610
   patches shuffled per image                   0.612
   (guessing would score 0.100)
   logistic regression on the raw pixels        0.980
```

Three things to read from this.

First, position matters a great deal. Without it the model sees a bag of patches: which little pieces of stroke occur, not where. That is enough for about 60% and no more. The second and third lines agree because they are the same situation reached from two sides: a model that cannot use position, and an input that has none.

Second, the last line. A plain linear classifier on the 64 raw pixels beats our transformer. That is the honest result at this size and it is not a bug. These images are tiny, centred and all the same size, so "pixel 27 is bright" is already a strong clue, and the simple model has that built in. A baseline like this should be measured every time.

Third, a subtler point that exercise 3 measures. If the patches are scrambled in the same way for every image, the model's accuracy does not change at all. It never knew that slot 5 is below slot 1, so it loses nothing when they are moved apart, as long as the move is consistent.

## Patches against convolution

That third point is the difference from lesson 37 in one sentence. A convolutional network is built on two assumptions about images: nearby pixels belong together, and a pattern means the same thing wherever it appears. Assumptions of this kind, built into the architecture before any data is seen, are called **inductive biases**. A vision transformer has almost none. Inside a patch the pixels are simply four inputs to a linear layer, and between patches every relationship has to be learned.

Fewer assumptions cut both ways. With little data, the convolutional network starts ahead, because it does not have to discover what it was built knowing. With a great deal of data, the transformer can learn those regularities and others that convolution cannot express easily, such as a direct link between two distant parts of an image in a single layer. That is the published finding: vision transformers needed very large training sets, or heavy data augmentation and other training aids, before they matched convolutional networks, and then they did.

The heavy file `tiny_vit_pytorch.py` shows the small-data side. It trains a complete small vision transformer (class token, two blocks, four heads) and a small convolutional network on the same digits, three random seeds each. On the test run for this lesson:

| Model | Parameters | Test accuracy (mean of 3 runs) |
|---|---|---|
| Vision transformer | 69,194 | 0.963 |
| Vision transformer without position embeddings | 69,194 | 0.762 |
| Small convolutional network | 6,090 | 0.974 |

With eleven times fewer parameters, the convolutional network does at least as well. On 1,400 tiny images, that is what to expect.

## How a language model sees

Now give the picture to a language model. In widely used published designs, three parts sit in a row.

1. A **vision encoder**: a vision transformer, trained beforehand, that turns the image into one vector per patch. We do not pool. The language model should receive the whole grid of patch vectors, not a single summary.
2. A **projector**: a small trainable network, often one linear layer or two, that maps each patch vector from the encoder's width to the language model's width. The two models were trained separately and their vector spaces have nothing to do with each other. The projector is the adapter between them.
3. The **language model**, which receives the projected vectors in its input sequence at the place where the image appears, beside the embedded text tokens.

```python
D_LM = 48                                                # width of a (pretend) language model
projector = np.random.default_rng(5).normal(0, 0.1, (D, D_LM))   # untrained: shapes only
patch_vectors = forward(model, x_test[:1])[1][6][0]      # (16, 24): one vector per patch, after attention
image_tokens = patch_vectors @ projector                 # (16, 48): now the language model's width
text_tokens = np.random.default_rng(6).normal(0, 1, (5, D_LM))   # stand-in for 5 embedded text tokens
sequence = np.concatenate([image_tokens, text_tokens])
```

```text
encoder output (16, 24) -> projector -> (16, 48); with 5 text tokens the model reads (21, 48)
```

Be clear about what this excerpt is. The projector here is random and the "language model" is only a width, so it demonstrates the shapes and nothing else. In a real system the projector is trained on images paired with text, so that the projected vectors land where the language model can use them. Lesson 86 covers that training.

These vectors are often called **image tokens**, but they are not tokens in the sense of lesson 59. They have no ids and no rows in the vocabulary table. They are continuous vectors placed directly where embeddings would go, which also means the model can read them but cannot write them. Lesson 86 returns to that. Some published designs replace the simple projector with a small attention module that compresses the patch grid into a fixed number of vectors, and a few skip the separate encoder and project raw patches straight into the language model. The principle is the same in all of them: the image becomes a run of vectors in the sequence, and attention does the rest.

## What a picture costs in tokens

Each patch is one position in the context window (Day 15), paid for in computation exactly as a text token is. The count is simple arithmetic: patches across times patches down.

```text
image size   patch   tokens   after 2x2 pooling
  224 x 224    16      196           49
  448 x 448    16      784          196
 1024 x 1024   16     4096         1024
 2048 x 2048   16    16384         4096
```

Doubling the side of an image quadruples its tokens. A single large photograph at full detail can cost more than many pages of text. Systems use three remedies, usually together:

*   **Resizing.** Scale the image down to a fixed maximum before encoding. It is cheap and predictable, and fine detail is gone before the model starts: small print becomes a grey smear that no amount of reasoning can recover.
*   **Tiling.** Cut a large image into several tiles at the encoder's normal size, encode each one, and add a shrunken view of the whole image for the overall layout. Detail survives, and the token count grows with the number of tiles.
*   **Pooling.** Merge neighbouring patch vectors, for example each 2 by 2 block into one, before they reach the language model. That gives a quarter of the tokens for some loss of detail. Exercise 4 measures that loss on our digits.

## Common mistakes, and how to know it works

*   **A patchify that scrambles pixels.** A `reshape` without the `transpose` gives the right shape and wrong contents. Print a patch and find it in the image.
*   **Forgetting position.** The model still trains and still beats guessing, as our 0.610 shows, which is why this goes unnoticed. Test for it: shuffle the patches of each test image. If accuracy does not fall, position is not being used.
*   **Feeding an encoder images it was not trained for.** A pre-trained encoder expects a particular size and a particular scaling of pixel values. Change either and the patch vectors quietly get worse.
*   **Expecting the model to read what resizing destroyed.** If a person could not read the shrunken image, the model cannot either. Check the resolution the model actually receives before blaming its reasoning.
*   **Forgetting the token bill.** Ten large images in a conversation can fill a context window by themselves.

You know the pipeline works when the gradient check passes, a printed patch matches the image, shuffling hurts, and the model beats a simple baseline, or you can explain why it does not, as we did.

When should you not reach for a vision transformer? When you have a few thousand images and no pre-trained model: a convolutional network or even a linear model will do better, as both of our comparisons showed. And when the input is not really an image. A scanned form whose text can be extracted exactly is better handled as text.

## Where this leads

Our explorer's machine now accepts a picture as sixteen tiles in a row, and we have measured what happens without the order of the tiles: a third of its accuracy goes. What we have not explained is where a good vision encoder comes from. Ours learned from ten labels. A general one cannot be trained on labels, because nobody can list in advance everything a picture might contain. Lesson 84 shows the method that solved this: train an image encoder and a text encoder together on pictures and their captions, so that a picture and the words describing it land at the same place.

---

*"The reader of sequences did not learn to see; it was handed a row of tiles, and told which tile came from where."*

**End of Lesson 83**

---
