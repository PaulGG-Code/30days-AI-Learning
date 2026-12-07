"""
Lesson 37, Exercise 4: Three ways to shrink a feature map

The lesson's feature extractor turns each 8x8 feature map into a 4x4 one with
2x2 max pooling. There are other ways to halve a map:

  "max pooling"      convolve with stride 1, keep the largest value of each 2x2 block
  "average pooling"  convolve with stride 1, keep the mean of each 2x2 block
  "stride 2"         no pooling at all: let the convolution itself jump 2 pixels

Your job: implement the last two, then compare all three on normal test digits
and on test digits moved one pixel to the right. Until you do, all three rows
of the table are the same, because the unfinished methods fall back to max pooling.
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
    # TODO 1: like max_pool, but keep the MEAN of each block instead of the maximum.
    return max_pool(maps, size)            # placeholder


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
            # TODO 2: "stride 2": convolve with stride=2 and padding=1, apply ReLU, no pooling.
            feature_map = max_pool(np.maximum(conv2d(images, kernel, padding=1), 0))   # placeholder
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
