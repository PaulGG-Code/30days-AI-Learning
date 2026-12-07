
# Lesson 37: Seeing with machines: convolutional networks

## A Network That Cannot See Neighbours

The network our explorer built in Lesson 35 reads handwritten digits well, yet it has never seen an image. It sees a row of 64 numbers. Nothing tells it that pixel 12 sits directly above pixel 20, or that a stroke is a run of dark pixels side by side. Shuffle the 64 pixels of every image in the same way, so that each digit looks like static to you, and that network would learn just as well.

Day 8 introduced the cure, the **convolutional neural network** (CNN), with a magnifying glass sliding over a painting. Today we open the mechanism: build a convolution by hand with stride and padding, count what it saves, and test honestly what it buys on our small digits. The lesson's second example file then trains a real CNN in PyTorch.

## What a dense layer wastes

A **dense** layer (Day 6: every input connected to every output) has two problems with images.

**It learns every position separately.** A dense network that has learned what a vertical stroke looks like in the middle of the image knows nothing about the same stroke one pixel further right; those are different input numbers with different weights. Today's example measures this. A linear classifier trained on raw pixels scores 0.969 on the test digits. Move every test digit one pixel to the right and it scores 0.383. To a person the shifted digits are the same digits.

**It needs an enormous number of weights.** Connecting every pixel to every output grows with the square of the image size. We will put numbers on this below.

Images have two properties that a better layer could exploit. Nearby pixels belong together: edges, corners and strokes are local. And the same pattern means the same thing wherever it appears. Convolution is built on exactly these two facts.

## Convolution: one small filter, slid everywhere

A **filter** (or **kernel**) is a small grid of weights, typically 3 by 3. To **convolve** an image with it, place the filter on the top-left corner of the image, multiply each of the nine pixels underneath by the weight on top of it, and add up the nine products. That sum is one output number. Slide the filter one pixel along and repeat, row by row. The grid of outputs is called a **feature map**: it shows *where* in the image the filter's pattern was found.

```python
def conv2d(images, kernel, stride=1, padding=0):
    if padding > 0:   # surround each image with a border of zeros
        images = np.pad(images, ((0, 0), (padding, padding), (padding, padding)))
    k = kernel.shape[0]
    n, height, width = images.shape
    out_h = (height - k) // stride + 1
    out_w = (width - k) // stride + 1
    out = np.zeros((n, out_h, out_w))
    for row in range(out_h):
        for col in range(out_w):
            top, left = row * stride, col * stride
            patch = images[:, top:top + k, left:left + k]          # (N, k, k)
            out[:, row, col] = (patch * kernel).sum(axis=(1, 2))   # one number per image
    return out
```

The function works on a batch of images of shape `(N, height, width)`: the two loops visit each output position, and numpy handles all `N` images at once. (Strictly, mathematicians flip the filter before sliding it. Deep-learning libraries do not, and since the weights are learned it makes no difference.)

What a filter detects depends on its weights. This one has negative weights on the left and positive weights on the right:

```python
left_edge = np.array([[-1, 0, 1],
                      [-2, 0, 2],
                      [-1, 0, 1]], dtype=float)    # ink gets stronger from left to right
```

Over blank paper, or over solid ink, the negatives and positives cancel and the output is zero. Where ink begins as you read from left to right, the positive side sits on ink and the negative side on paper, and the output is large. It is an edge detector. Here is a handwritten 3 (ink strength printed as 0 to 9), and its feature map:

```text
[[0 0 4 8 7 1 0 0]
 [0 4 7 3 8 2 0 0]
 [0 1 1 7 7 0 0 0]
 [0 0 1 8 6 1 0 0]
 [0 0 0 1 7 7 1 0]
 [0 0 0 0 1 6 4 0]
 [0 0 4 2 3 8 5 0]
 [0 0 4 7 7 5 0 0]]

'left edge' feature map after ReLU (large where a stroke begins, reading left to right):
[[2 5 5 3 0 0 0 0]
 [3 6 4 4 0 0 0 0]
 [2 3 7 7 0 0 0 0]
 [0 1 8 8 0 0 0 0]
 [0 0 3 6 3 0 0 0]
 [0 2 1 2 8 1 0 0]
 [0 4 4 0 5 0 0 0]
 [0 4 6 2 0 0 0 0]]
```

The large values trace the left-hand side of the digit's strokes. The example uses four such filters (left, right, top and bottom edges) and draws all four maps.

## Stride, padding and the size of the output

Two settings control the shape of a feature map.

**Padding** adds a border of zeros around the image before convolving. Without it, a 3 by 3 filter fits in only 6 positions across an 8-pixel row, so the map shrinks to 6 by 6 and pixels at the edge are looked at less often. With a padding of 1 the map stays 8 by 8.

**Stride** is how far the filter moves at each step. A stride of 2 skips every other position, giving a map about half as wide and half as tall.

One formula covers every case:

`output size = (input size + 2 * padding - kernel size) // stride + 1`

where `//` is division rounded down. The example checks the formula against what `conv2d` really returns:

```text
  stride 1, padding 0: formula says 6, conv2d returns 6x6
  stride 1, padding 1: formula says 8, conv2d returns 8x8
  stride 2, padding 0: formula says 3, conv2d returns 3x3
  stride 2, padding 1: formula says 4, conv2d returns 4x4
```

You will use this arithmetic every time you design a CNN, because the layer after the convolutions needs to know exactly how many numbers are coming.

## ReLU and pooling

Two more steps follow each convolution. **ReLU** (Day 6) sets negative responses to zero, keeping only "the pattern is here". Then **pooling** shrinks the map. **Max pooling** with a 2 by 2 window cuts the map into blocks of four and keeps the largest value in each:

```python
def max_pool(maps, size=2):
    """Keep the largest value in each size x size block of every map in the batch."""
    n, height, width = maps.shape
    out_h, out_w = height // size, width // size
    blocks = maps[:, :out_h * size, :out_w * size].reshape(n, out_h, size, out_w, size)
    return blocks.max(axis=(2, 4))
```

```text
After 2x2 max pooling (4x4): the strongest response in each block survives
[[6 5 0 0]
 [3 8 0 0]
 [2 6 8 0]
 [4 6 5 0]]
```

Pooling does two jobs. It makes the next layer's work four times smaller. And it makes the result a little less sensitive to exact position: if an edge moves by one pixel but stays inside the same block, the pooled value does not change.

## Parameter sharing: counting what we saved

A convolutional layer uses the **same** nine weights at every position. This is called **parameter sharing**, and it is the source of both savings promised above: a pattern learned in one place is recognised in every place, and the number of weights no longer depends on the size of the image.

The example counts the parameters needed to turn one image into four feature maps of the same size, first with a dense layer, then with a convolutional one:

```text
  8x8 image: dense layer 16,640   convolutional layer 40
  224x224 image: dense layer 10,070,724,608   convolutional layer 40
```

Forty is four filters of nine weights plus one bias each. For a photograph-sized image the dense layer would need ten billion weights to do the same job, which could neither be stored comfortably nor learned from any realistic amount of data.

## From edges to shapes

One layer of 3 by 3 filters can only find tiny patterns. The power comes from stacking.

The second convolutional layer does not look at pixels; it looks at the first layer's feature maps. If the first layer produced 16 maps, each filter in the second layer is 3 by 3 by 16: it reads a 3 by 3 window across *all* sixteen maps at once and can respond to combinations such as "a top edge here and a left edge just below it", which is a corner. A third layer combines corners and curves into parts, and so on, as Day 8 described.

Each layer also sees further. A unit after one 3 by 3 convolution depends on a 3 by 3 patch of the image. After a 2 by 2 pooling and a second 3 by 3 convolution, one unit depends on an 8 by 8 patch. This area is the unit's **receptive field**, and it grows with depth until the last layers see the whole image.

The same counting rule gives the parameters of any convolutional layer: `filters * (kernel height * kernel width * input channels) + filters`. A colour image has three input channels (red, green, blue), so a first-layer 3 by 3 filter on a photo has 27 weights.

## An honest experiment: do the features help?

Now the test. The example builds a fixed **feature extractor**: four edge filters, ReLU, max pooling, and the results laid out flat.

```python
def extract_features(images):
    """4 filters -> ReLU -> 2x2 max pooling -> one flat row of numbers per image."""
    pooled_maps = []
    for kernel in filters.values():
        feature_map = np.maximum(conv2d(images, kernel, padding=1), 0)   # (N, 8, 8)
        pooled_maps.append(max_pool(feature_map))                        # (N, 4, 4)
    return np.stack(pooled_maps, axis=1).reshape(len(images), -1)        # (N, 4 * 4 * 4)
```

Each image becomes 4 × 4 × 4 = 64 numbers, by coincidence as many as it has pixels. We train the same simple classifier twice, once on raw pixels and once on these features. The classifier is logistic regression for ten classes, which is Lesson 35's network with the hidden layer removed.

```text
A linear classifier trained on 1437 digits, tested on 360:
  input to the classifier            numbers  test accuracy  shifted 1 pixel
  raw pixels                              64          0.969            0.383
  4 filters + ReLU + max pooling          64          0.969            0.558
```

On the ordinary test set it is a tie: 349 of 360 correct either way. The hand-made features bought nothing. On digits moved one pixel to the right, the features help clearly, 0.558 against 0.383, but both numbers are poor.

Why so little? Three reasons, and each says something about when convolution pays.

1. **These images are tiny and tidy.** Every digit was centred and scaled to fill the 8 by 8 frame, so the same stroke lands on nearly the same pixels each time. Position is already reliable, and that is the very thing convolution frees you from depending on. On large photos where the object can be anywhere, the difference is dramatic.
2. **Our filters were chosen by hand and never changed.** Four edge detectors are a guess. A real CNN starts with random filters and *learns* them by backpropagation, ending with filters suited to the task.
3. **One layer and one pooling step give only a little tolerance.** A one-pixel shift on an 8-pixel image is a big move, and 2 by 2 pooling absorbs it only when the edge stays within its block. The final classifier is still tied to positions.

A fair summary: convolution and pooling make a network *more tolerant* of shifts, not immune to them.

## A real CNN: learned filters

The second example, `small_cnn_pytorch.py`, is the real thing in miniature, on the same digits and the same split. It needs PyTorch, so it does not run in the browser; copy it into Colab. Its model is the Day 8 pattern:

```python
model = nn.Sequential(
    nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),   # (16, 8, 8)  16 learned 3x3 filters
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2),                                           # (16, 4, 4)
    nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),  # (32, 4, 4)  each filter is 3x3x16
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2),                                           # (32, 2, 2)
    nn.Flatten(),                                                          # 32 * 2 * 2 = 128 numbers
    nn.Dropout(p=0.25),                                                    # Lesson 36: active only in training mode
    nn.Linear(in_features=32 * 2 * 2, out_features=10),                    # 10 scores, one per digit
)
```

The shape comments are the output-size formula applied line by line. The training loop is Lesson 36's: mini-batches, Adam, cross-entropy. The script prints test accuracy on normal and shifted digits so you can set them beside the table above, and it draws the sixteen filters the first layer learned. Look for ones that resemble our edge detectors; nobody put them there.

## Mistakes, and when not to convolve

- **Getting the size arithmetic wrong.** The classic error is a mismatch between the last feature maps and the first dense layer (here `32 * 2 * 2`). Work through the formula, or print the shape after each layer.
- **Mixing up the order of axes.** PyTorch expects `(batch, channels, height, width)`. Some other libraries put channels last. A greyscale image still needs a channel axis of length 1.
- **Expecting pooling to make position irrelevant.** Our own numbers say otherwise. If your images vary in position, train on shifted examples as well.
- **Using convolution on data with no neighbourhood.** The columns of a table (age, income, postcode) have no meaningful order, so "nearby inputs belong together" is false and a dense network or a tree-based model is the right tool. Convolution suits grids where neighbours are related: images, audio, and other signals sampled along space or time.
- **Training a CNN from scratch on a few hundred photos.** It will memorise them. Use transfer learning instead.

## Where vision went next

Three developments followed, described here in general terms.

**Deeper networks.** Stacking dozens or hundreds of convolutional layers gave much better accuracy, once shortcut connections were added that let the signal skip past layers, which keeps very deep networks trainable.

**Transfer learning.** A network trained on a very large collection of images learns general-purpose early layers: edges, textures, simple shapes. You can take such a pre-trained network, keep those layers, and retrain only the last part on your own small dataset. This is the same idea as fine-tuning from Day 18, and it is how most practical image projects start.

**Transformers on image patches.** The transformer of Day 13 can also see. Cut the image into small square patches, treat each patch as a "word", and let attention relate every patch to every other. With enough training data these models match or surpass CNNs on many tasks, and they let one architecture handle text and images together. They build in fewer assumptions about images than convolution does, which is why they tend to need more data to get going.

The ideas of this lesson run through all three: local patterns, shared weights, and layers that build from small things to large ones.

---

*"The explorer's apprentice stopped reading pixels one by one, and began to look."*

**End of Lesson 37**

---
