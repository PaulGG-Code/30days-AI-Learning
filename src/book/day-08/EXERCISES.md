These exercises practise following an image through a CNN, seeing why convolutions need so few weights, and writing the sliding-filter operation yourself.

## Exercise 1: Follow the shapes

Today's lesson builds this CNN for 28x28 grayscale images: `Conv2D(32, 3x3)`, `MaxPooling2D(2x2)`, `Conv2D(64, 3x3)`, `MaxPooling2D(2x2)`, `Conv2D(64, 3x3)`, `Flatten`. There is no padding and the stride of each convolution is 1, so a 3x3 filter makes the image 2 pixels smaller in each direction, and a 2x2 pooling halves it (rounding down).

Work out the height and width of the feature maps after each layer, and the length of the vector that `Flatten` produces.

<details>
<summary>Show answer</summary>

| Layer | Output size | Why |
|---|---|---|
| Input | 28 x 28 x 1 | one grayscale channel |
| Conv2D(32, 3x3) | 26 x 26 x 32 | 28 - 2 = 26; one map per filter |
| MaxPooling2D(2x2) | 13 x 13 x 32 | 26 / 2 |
| Conv2D(64, 3x3) | 11 x 11 x 64 | 13 - 2 = 11 |
| MaxPooling2D(2x2) | 5 x 5 x 64 | 11 / 2 = 5.5, rounded down |
| Conv2D(64, 3x3) | 3 x 3 x 64 | 5 - 2 = 3 |
| Flatten | 576 | 3 x 3 x 64 |

Notice the pattern: the maps get smaller (28 to 3) while the number of them grows (1 to 64). The network trades "where exactly" for "what": fewer positions, but richer features at each one. You can check this table against `model.summary()` if you run the lesson's code in Colab.

</details>

## Exercise 2: Count the weights

You want to classify 200x200 colour photos (3 colour channels).

1. If the first layer is a fully connected layer with 100 neurons, how many weights does it have (ignore biases)?
2. If the first layer is instead a convolutional layer with 32 filters of size 3x3, how many weights does it have (ignore biases)? Remember that each filter covers all 3 colour channels.
3. A cat can appear in the top-left or the bottom-right of a photo. Which of the two layers copes with that more naturally, and why?

<details>
<summary>Show answer</summary>

1. Each photo has 200 x 200 x 3 = 120,000 input values. Every one connects to every neuron: 120,000 x 100 = **12,000,000 weights**, in the first layer alone.
2. One filter has 3 x 3 x 3 = 27 weights. With 32 filters: 27 x 32 = **864 weights**. The size of the photo does not matter at all, because the same small filter is reused at every position.
3. The **convolutional layer**. Its filter slides over the whole image, so a "pointy ear" detector learned in one corner works everywhere. The fully connected layer has separate weights for every pixel position, so it would have to learn the cat again for each place it might appear.

Fewer weights also means less overfitting (Day 5): 12 million weights can memorize a small photo collection; 864 cannot.

</details>

## Exercise 3: Slide a filter over an image

Open the "Run it" tab and pick `exercise_3_edge_filter.py` from the file list. It contains a 6x6 image that is dark on the left and bright on the right, and a 3x3 vertical-edge filter. Complete `convolve2d` so that it slides the filter over the image: at each position, multiply the 3x3 patch under the filter by the filter, element by element, and add up the nine results.

You are done when the feature map is no longer all zeros and shows where the edge is. For the second part, apply a horizontal-edge filter (`vertical_edge.T`) to the same image and explain what you see.

<details>
<summary>Show answer</summary>

```python
import numpy as np

image = np.array([
    [0, 0, 0, 9, 9, 9],
    [0, 0, 0, 9, 9, 9],
    [0, 0, 0, 9, 9, 9],
    [0, 0, 0, 9, 9, 9],
    [0, 0, 0, 9, 9, 9],
    [0, 0, 0, 9, 9, 9],
])

vertical_edge = np.array([
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1],
])


def convolve2d(image, kernel):
    """Slide the kernel over the image with stride 1 and no padding."""
    kh, kw = kernel.shape
    out_h = image.shape[0] - kh + 1
    out_w = image.shape[1] - kw + 1
    feature_map = np.zeros((out_h, out_w), dtype=int)
    for row in range(out_h):
        for col in range(out_w):
            patch = image[row:row + kh, col:col + kw]
            feature_map[row, col] = np.sum(patch * kernel)
    return feature_map


feature_map = convolve2d(image, vertical_edge)
print("Feature map shape:", feature_map.shape)
print(feature_map)

horizontal_edge = vertical_edge.T
print("Horizontal edge filter on the same image:")
print(convolve2d(image, horizontal_edge))
```

Expected output:

```
Feature map shape: (4, 4)
[[ 0 27 27  0]
 [ 0 27 27  0]
 [ 0 27 27  0]
 [ 0 27 27  0]]
Horizontal edge filter on the same image:
[[0 0 0 0]
 [0 0 0 0]
 [0 0 0 0]
 [0 0 0 0]]
```

The vertical-edge filter responds with 27 (three rows of 9 on its right side, nothing to subtract on its left) exactly in the two columns where the filter straddles the dark-to-bright boundary. Where the image is uniformly dark or uniformly bright, the -1 and +1 columns cancel and the response is 0. The horizontal-edge filter finds nothing at all, because this image never changes from top to bottom. That is what "each filter detects a specific feature" means: a filter is blind to everything except its own pattern.

</details>

## Exercise 4: Deeper or wider?

Open the "Run it" tab and pick `exercise_4_deeper_or_wider.py` from the file list. It loads 8x8 images of handwritten digits (64 inputs, 10 classes). Complete two functions:

- `count_weights(hidden_layers)`: the total number of weights and biases in a fully connected network with those hidden layers.
- `test_accuracy(hidden_layers)`: train an `MLPClassifier` with those hidden layers and return its accuracy on the test set.

You are done when the table is filled in for the four networks. Then answer: does adding layers to the 8-neuron network help? Which network gives the best accuracy per weight?

<details>
<summary>Show answer</summary>

```python
import warnings
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data, digits.target, test_size=0.3, random_state=0, stratify=digits.target)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)


def count_weights(hidden_layers, n_inputs=64, n_outputs=10):
    """Number of weights and biases in a fully connected network."""
    sizes = [n_inputs, *hidden_layers, n_outputs]
    total = 0
    for a, b in zip(sizes[:-1], sizes[1:]):
        total += a * b + b
    return total


def test_accuracy(hidden_layers):
    """Train a ReLU network with the given hidden layers; return test accuracy."""
    net = MLPClassifier(hidden_layer_sizes=hidden_layers, activation="relu",
                        max_iter=300, random_state=0)
    net.fit(X_train, y_train)
    return net.score(X_test, y_test)


print(f"{'hidden layers':<16}{'weights':>9}{'test acc':>10}")
for hidden_layers in [(8,), (8, 8, 8), (48,), (16, 16, 16)]:
    print(f"{str(hidden_layers):<16}{count_weights(hidden_layers):>9}"
          f"{test_accuracy(hidden_layers):>10.3f}")
```

Expected output:

```
hidden layers     weights  test acc
(8,)                  610     0.911
(8, 8, 8)             754     0.909
(48,)                3610     0.981
(16, 16, 16)         1754     0.976
```

Stacking three layers of 8 neurons does not beat a single layer of 8: the first layer already squeezes 64 pixels down to 8 numbers, and whatever is lost there cannot be recovered by later layers. Width is the bottleneck. The single wide layer `(48,)` scores best, but the three-layer `(16, 16, 16)` network gets within half a percentage point of it using less than half the weights (1,754 against 3,610). That is the practical appeal of depth: it can reach similar quality with fewer weights by building features in stages. On this small, simple dataset the gain is modest; on large photos it is decisive, especially with convolutional layers.

</details>
