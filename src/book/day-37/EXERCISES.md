These exercises practise the arithmetic of convolutional layers, the question of when convolution is the right tool, and the mechanics of stride, padding and pooling in code.

## Exercise 1: Design on paper

You are sketching a CNN for 32 by 32 colour images (3 channels) with 10 classes:

1. convolution, 8 filters of 5 by 5, stride 1, no padding, then ReLU
2. 2 by 2 max pooling
3. convolution, 16 filters of 3 by 3, stride 1, padding 1, then ReLU
4. 2 by 2 max pooling
5. flatten, then a dense layer with 10 outputs

Work out the shape of the data after each step, the number of parameters in each layer with weights, and the total. Then compare: how many parameters would a single dense layer need to go straight from the raw image to as many numbers as step 5 receives?

<details>
<summary>Show answer</summary>

Shapes, using `output size = (input + 2 * padding - kernel) // stride + 1`:

1. (32 + 0 - 5) // 1 + 1 = 28, so 8 maps of 28 by 28.
2. Pooling halves each side: 8 maps of 14 by 14.
3. (14 + 2 - 3) // 1 + 1 = 14, so 16 maps of 14 by 14. Padding 1 with a 3 by 3 filter keeps the size.
4. 16 maps of 7 by 7.
5. Flattened: 16 × 7 × 7 = 784 numbers, then 10 scores.

Parameters, using `filters * (kernel height * kernel width * input channels) + filters`:

- Step 1: each filter covers 5 × 5 pixels across 3 colour channels, so 8 × 75 + 8 = 608.
- Step 3: each filter covers 3 × 3 positions across the 8 maps from before, so 16 × 72 + 16 = 1,168.
- Step 5: 784 × 10 + 10 = 7,850.
- Pooling and ReLU have no parameters.

Total: 9,626. Most of them sit in the final dense layer, which is typical of small CNNs.

The comparison: the raw image is 32 × 32 × 3 = 3,072 numbers. One dense layer from 3,072 inputs to 784 outputs needs 3,072 × 784 + 784 = 2,409,232 parameters, about 1,350 times as many as the two convolutional layers together (1,776), and it would still have to learn every pattern separately at every position.

</details>

## Exercise 2: Shuffled pixels and shuffled columns

(a) Someone applies one fixed random shuffle to the 64 pixel positions of every digit image, training and test alike, so pixel 0 always moves to position 41, pixel 1 to position 7, and so on. Predict what happens to the test accuracy of the classifier on raw pixels, and of the classifier on convolution-and-pooling features. (b) A colleague has a table of customers with 13 columns (age, income, months as a customer, ...) and proposes sliding a filter of width 3 along the columns "because CNNs are the best networks". What do you tell them?

<details>
<summary>Show answer</summary>

(a) The classifier on raw pixels is unaffected. It gives every pixel its own weight and never uses the fact that two pixels are neighbours, so it does not care where each pixel has been moved to, as long as the move is the same for every image. We tried it: the lesson's raw-pixel classifier scores 0.969 on shuffled pixels, exactly as before, and Lesson 35's network scores 0.967 both ways.

The convolutional features get worse. A 3 by 3 edge filter assumes that the nine pixels under it are neighbours in the real image. After the shuffle they are nine unrelated pixels, the "edges" it finds are meaningless, and max pooling then throws away part of what is left. In our test the accuracy on these features fell from 0.969 to between 0.93 and 0.96, depending on the shuffle. A deep CNN, which relies on neighbourhoods at every layer, has more to lose.

This is the clearest way to see what convolution assumes. A dense layer assumes nothing about the arrangement of its inputs. A convolutional layer assumes that nearby inputs belong together and that a pattern means the same thing wherever it appears. When that is true it is a great saving; when it is false it is a handicap.

(b) The columns of a table are in an arbitrary order. "Age, income, months as a customer" could just as well be stored as "income, months, age", and nothing about the customers would change, but the filter would then see different triples. There is no reason for a pattern across columns 1 to 3 to mean the same thing as a pattern across columns 7 to 9, so sharing weights between them is wrong, and neighbours are not related, so a local window is wrong too. For a table, use a model that treats each column in its own right: a tree-based model or a dense network (with scaled inputs, as in Lesson 36). Convolution along one axis is a good idea when that axis has a real order, such as time in a sensor recording or position in an audio signal.

</details>

## Exercise 3: Stride and padding

Open the "Run it" tab and pick `exercise_3_stride_and_padding.py` from the file list. Its `conv2d` accepts `stride` and `padding` but ignores them, so only the first of the size checks passes. Complete the three TODOs. You are done when all four lines of Check 1 say `OK`, and Checks 2 and 3 (which use a kernel that simply copies the pixel under its centre) say `OK` as well.

<details>
<summary>Show answer</summary>

Three changes: pad first, divide by the stride when computing the output size, and multiply by the stride when choosing where each patch starts.

```python
"""
Lesson 37, Exercise 3 (solution): Stride and padding
"""
import numpy as np
from sklearn.datasets import load_digits

images = load_digits().images / 16.0       # (1797, 8, 8)


def conv2d(images, kernel, stride=1, padding=0):
    """Slide `kernel` over every image in a batch of shape (N, height, width)."""
    if padding > 0:                                   # a border of zeros around every image
        images = np.pad(images, ((0, 0), (padding, padding), (padding, padding)))
    k = kernel.shape[0]
    n, height, width = images.shape                   # sizes AFTER padding
    out_h = (height - k) // stride + 1
    out_w = (width - k) // stride + 1
    out = np.zeros((n, out_h, out_w))
    for row in range(out_h):
        for col in range(out_w):
            top, left = row * stride, col * stride    # the kernel jumps `stride` pixels at a time
            patch = images[:, top:top + k, left:left + k]
            out[:, row, col] = (patch * kernel).sum(axis=(1, 2))
    return out


def output_size(n, k, stride, padding):
    return (n + 2 * padding - k) // stride + 1


batch = images[:5]
blur = np.ones((3, 3)) / 9

print("Check 1: output sizes for an 8x8 image and a 3x3 kernel")
for stride, padding in [(1, 0), (1, 1), (2, 0), (2, 1)]:
    expected = output_size(8, 3, stride, padding)
    actual = conv2d(batch, blur, stride, padding).shape[1:]
    verdict = "OK" if actual == (expected, expected) else "WRONG"
    print(f"  stride {stride}, padding {padding}: expected {expected}x{expected}, "
          f"got {actual[0]}x{actual[1]}   {verdict}")

# A kernel with a single 1 in the middle copies the pixel under its centre.
identity = np.zeros((3, 3))
identity[1, 1] = 1.0

print("\nCheck 2: the identity kernel with padding 1 should return the image unchanged")
same = np.array_equal(conv2d(batch, identity, stride=1, padding=1), batch)
print("  ", "OK" if same else "WRONG")

print("\nCheck 3: with stride 2 as well, it should return every second pixel")
every_second = np.array_equal(conv2d(batch, identity, stride=2, padding=1), batch[:, ::2, ::2])
print("  ", "OK" if every_second else "WRONG")
```

Output:

```text
Check 1: output sizes for an 8x8 image and a 3x3 kernel
  stride 1, padding 0: expected 6x6, got 6x6   OK
  stride 1, padding 1: expected 8x8, got 8x8   OK
  stride 2, padding 0: expected 3x3, got 3x3   OK
  stride 2, padding 1: expected 4x4, got 4x4   OK

Check 2: the identity kernel with padding 1 should return the image unchanged
   OK

Check 3: with stride 2 as well, it should return every second pixel
   OK
```

The identity kernel makes a good test because you know the right answer without doing any arithmetic. With padding 1 and stride 1 the output must be the image itself; with stride 2 it must be every second pixel in each direction. Checking the shape alone would not have caught a patch that starts in the wrong place. Note that `height` and `width` are read *after* padding, which is why the size line needs no `2 * padding` term of its own.

</details>

## Exercise 4: Three ways to shrink a feature map

Open the "Run it" tab and pick `exercise_4_shrinking_the_map.py`. It repeats the lesson's experiment, but compares three ways of turning an 8 by 8 feature map into a 4 by 4 one: max pooling, average pooling, and a convolution with stride 2 and no pooling. The last two are unfinished and fall back to max pooling, so the table shows three identical rows. Write `avg_pool` (TODO 1) and the stride-2 branch (TODO 2), using the `conv2d` with stride from exercise 3. You are done when the three rows differ. Which method loses the most accuracy when the digits are moved by one pixel, and why?

<details>
<summary>Show answer</summary>

```python
"""
Lesson 37, Exercise 4 (solution): Three ways to shrink a feature map
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
images, labels = digits.images / 16.0, digits.target


def conv2d(images, kernel, stride=1, padding=0):
    if padding > 0:
        images = np.pad(images, ((0, 0), (padding, padding), (padding, padding)))
    k = kernel.shape[0]
    n, height, width = images.shape
    out_h, out_w = (height - k) // stride + 1, (width - k) // stride + 1
    out = np.zeros((n, out_h, out_w))
    for row in range(out_h):
        for col in range(out_w):
            patch = images[:, row * stride:row * stride + k, col * stride:col * stride + k]
            out[:, row, col] = (patch * kernel).sum(axis=(1, 2))
    return out


def max_pool(maps, size=2):
    n, height, width = maps.shape
    blocks = maps.reshape(n, height // size, size, width // size, size)
    return blocks.max(axis=(2, 4))


def avg_pool(maps, size=2):
    n, height, width = maps.shape
    blocks = maps.reshape(n, height // size, size, width // size, size)
    return blocks.mean(axis=(2, 4))


left_edge = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
filters = [left_edge, -left_edge, left_edge.T, -left_edge.T]


def extract_features(images, method):
    maps = []
    for kernel in filters:
        if method == "max pooling":
            feature_map = max_pool(np.maximum(conv2d(images, kernel, padding=1), 0))
        elif method == "average pooling":
            feature_map = avg_pool(np.maximum(conv2d(images, kernel, padding=1), 0))
        else:
            feature_map = np.maximum(conv2d(images, kernel, stride=2, padding=1), 0)   # stride 2
        maps.append(feature_map)                                  # each is (N, 4, 4)
    return np.stack(maps, axis=1).reshape(len(images), -1)        # (N, 64)


def softmax_regression(F_train, y_train, steps=300, learning_rate=0.5):
    scale = F_train.std()
    A = F_train / scale
    W, b = np.zeros((A.shape[1], 10)), np.zeros(10)
    Y = np.zeros((len(y_train), 10))
    Y[np.arange(len(y_train)), y_train] = 1
    for _ in range(steps):
        z = A @ W + b
        probs = np.exp(z - z.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        dz = (probs - Y) / len(y_train)
        W -= learning_rate * A.T @ dz
        b -= learning_rate * dz.sum(axis=0)
    return lambda F: ((F / scale) @ W + b).argmax(axis=1)


def shift_right(images):
    shifted = np.zeros_like(images)
    shifted[:, :, 1:] = images[:, :, :-1]
    return shifted


train_images, test_images, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=0, stratify=labels)

print(f"{'method':<18}{'numbers':>8}{'test accuracy':>15}{'shifted 1 pixel':>17}")
for method in ["max pooling", "average pooling", "stride 2"]:
    predict = softmax_regression(extract_features(train_images, method), y_train)
    normal = np.mean(predict(extract_features(test_images, method)) == y_test)
    moved = np.mean(predict(extract_features(shift_right(test_images), method)) == y_test)
    print(f"{method:<18}{extract_features(train_images, method).shape[1]:>8}{normal:>15.3f}{moved:>17.3f}")
```

Output:

```text
method             numbers  test accuracy  shifted 1 pixel
max pooling             64          0.969            0.558
average pooling         64          0.961            0.544
stride 2                64          0.950            0.414
```

All three produce 64 numbers per image, but they are not equally good. The stride-2 convolution loses the most when the digits move: 0.414, against 0.558 and 0.544 for the two kinds of pooling. With stride 2 the filter is only ever evaluated at every second position. If an edge moves by one pixel, the filter that used to sit exactly on it is no longer there, and the response changes completely. Pooling evaluates the filter at *every* position first and then summarises each block of four, so a response that moves by one pixel often stays inside its block and survives.

On the ordinary test set the three are close (0.969, 0.961, 0.950; the largest gap is seven images out of 360), and between max and average pooling there is little to choose here. In learned CNNs both pooling and strided convolutions are used in practice: striding is cheaper, because it computes a quarter as many outputs, and when the filters are learned the network can partly compensate. The experiment shows what each choice costs when nothing else can adapt.

</details>
