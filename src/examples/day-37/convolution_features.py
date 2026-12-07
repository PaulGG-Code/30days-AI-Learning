"""
Lesson 37 Example: Convolution, Pooling and a Hand-Made Feature Extractor

  Part 1  conv2d written by hand, with stride and padding, and the output-size formula
  Part 2  edge filters, ReLU and max pooling applied to one digit (with a figure)
  Part 3  parameter counting: a dense layer vs a convolutional layer
  Part 4  fixed filters + pooling as features for a small classifier, compared
          with raw pixels, on normal test digits and on digits moved by one pixel

Runs in the browser: only numpy, scikit-learn (for the data) and matplotlib.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
images = digits.images / 16.0          # (1797, 8, 8): ink strength from 0 (paper) to 1 (dark)
labels = digits.target


# --- Part 1: convolution by hand ---------------------------------------------
def conv2d(images, kernel, stride=1, padding=0):
    """Slide `kernel` over every image in a batch of shape (N, height, width).

    At each position: multiply the patch under the kernel by the kernel, add up.
    The loop runs over output positions; numpy handles all N images at once.
    """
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


def output_size(n, k, stride, padding):
    return (n + 2 * padding - k) // stride + 1


print("Output size = (input + 2 * padding - kernel) // stride + 1, for an 8x8 image and a 3x3 kernel:")
blur = np.ones((3, 3)) / 9
for stride, padding in [(1, 0), (1, 1), (2, 0), (2, 1)]:
    actual = conv2d(images[:1], blur, stride, padding).shape[1:]
    print(f"  stride {stride}, padding {padding}: formula says {output_size(8, 3, stride, padding)}, "
          f"conv2d returns {actual[0]}x{actual[1]}")

# --- Part 2: edge filters, ReLU and pooling on one digit ----------------------
# Each filter gives a large positive number where its pattern is present.
left_edge = np.array([[-1, 0, 1],
                      [-2, 0, 2],
                      [-1, 0, 1]], dtype=float)    # ink gets stronger from left to right
filters = {
    "left edge": left_edge,
    "right edge": -left_edge,                      # ink gets weaker from left to right
    "top edge": left_edge.T,                       # ink gets stronger from top to bottom
    "bottom edge": -left_edge.T,
}


def max_pool(maps, size=2):
    """Keep the largest value in each size x size block of every map in the batch."""
    n, height, width = maps.shape
    out_h, out_w = height // size, width // size
    blocks = maps[:, :out_h * size, :out_w * size].reshape(n, out_h, size, out_w, size)
    return blocks.max(axis=(2, 4))


def extract_features(images):
    """4 filters -> ReLU -> 2x2 max pooling -> one flat row of numbers per image."""
    pooled_maps = []
    for kernel in filters.values():
        feature_map = np.maximum(conv2d(images, kernel, padding=1), 0)   # (N, 8, 8)
        pooled_maps.append(max_pool(feature_map))                        # (N, 4, 4)
    return np.stack(pooled_maps, axis=1).reshape(len(images), -1)        # (N, 4 * 4 * 4)


example = images[3:4]                              # a batch holding one image (a "3")
print(f"\nOne image of a handwritten {labels[3]}, shape {example.shape[1:]}:")
print(np.round(example[0] * 9).astype(int))        # ink strength printed as 0..9
feature_map = np.maximum(conv2d(example, filters["left edge"], padding=1), 0)
print("\n'left edge' feature map after ReLU (large where a stroke begins, reading left to right):")
print(np.round(feature_map[0] * 3).astype(int))
print("After 2x2 max pooling (4x4): the strongest response in each block survives")
print(np.round(max_pool(feature_map)[0] * 3).astype(int))

# --- Part 3: parameter counting -----------------------------------------------
print("\nParameters needed to turn one image into 4 feature maps of the same size:")
for side in [8, 224]:
    pixels = side * side
    dense = pixels * (4 * pixels) + 4 * pixels     # every pixel connected to every output, plus biases
    conv = 4 * 3 * 3 + 4                           # four 3x3 filters, plus one bias each
    print(f"  {side}x{side} image: dense layer {dense:,}   convolutional layer {conv}")


# --- Part 4: do the features help a classifier? -------------------------------
def softmax_regression(F_train, y_train, steps=300, learning_rate=0.5):
    """Logistic regression for 10 classes: Lesson 35's network without the hidden layer."""
    scale = F_train.std()                          # one number: put the features on a sensible scale
    A = F_train / scale
    W, b = np.zeros((A.shape[1], 10)), np.zeros(10)
    Y = np.zeros((len(y_train), 10))
    Y[np.arange(len(y_train)), y_train] = 1        # one-hot labels
    for _ in range(steps):
        z = A @ W + b
        probs = np.exp(z - z.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        dz = (probs - Y) / len(y_train)
        W -= learning_rate * A.T @ dz
        b -= learning_rate * dz.sum(axis=0)
    return lambda F: ((F / scale) @ W + b).argmax(axis=1)   # a function that predicts labels


def shift_right(images):
    """Move every image one pixel to the right (the left column becomes blank paper)."""
    shifted = np.zeros_like(images)
    shifted[:, :, 1:] = images[:, :, :-1]
    return shifted


def flatten(images):
    return images.reshape(len(images), -1)


train_images, test_images, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=0, stratify=labels)

print(f"\nA linear classifier trained on {len(train_images)} digits, tested on {len(test_images)}:")
print(f"  {'input to the classifier':<34}{'numbers':>8}{'test accuracy':>15}{'shifted 1 pixel':>17}")
for name, make_features in [("raw pixels", flatten),
                            ("4 filters + ReLU + max pooling", extract_features)]:
    predict = softmax_regression(make_features(train_images), y_train)
    normal = np.mean(predict(make_features(test_images)) == y_test)
    moved = np.mean(predict(make_features(shift_right(test_images))) == y_test)
    print(f"  {name:<34}{make_features(train_images).shape[1]:>8}{normal:>15.3f}{moved:>17.3f}")

# --- Figure: the digit, its four feature maps, and the pooled maps ------------
fig, axes = plt.subplots(2, 5, figsize=(11, 4.6))
axes[0, 0].imshow(example[0], cmap="gray_r")
axes[0, 0].set_title("input (8x8)")
axes[1, 0].axis("off")
for column, (name, kernel) in enumerate(filters.items(), start=1):
    feature_map = np.maximum(conv2d(example, kernel, padding=1), 0)
    axes[0, column].imshow(feature_map[0], cmap="viridis")
    axes[0, column].set_title(f"{name} (8x8)")
    axes[1, column].imshow(max_pool(feature_map)[0], cmap="viridis")
    axes[1, column].set_title("after pooling (4x4)")
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
plt.suptitle("Four hand-made filters applied to one digit")
plt.tight_layout()
plt.show()
