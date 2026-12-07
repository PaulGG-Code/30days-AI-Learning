"""
Lesson 37, Exercise 3: Stride and padding

The conv2d below only knows the simplest case: it slides the kernel one pixel at
a time and uses no padding. It accepts `stride` and `padding` but ignores them.

Your job: make both arguments work. The checks at the bottom tell you when the
output sizes follow the formula and when the values are right.
"""
import numpy as np
from sklearn.datasets import load_digits

images = load_digits().images / 16.0       # (1797, 8, 8)


def conv2d(images, kernel, stride=1, padding=0):
    """Slide `kernel` over every image in a batch of shape (N, height, width)."""
    # TODO 1: if padding > 0, surround every image with `padding` rows and columns of zeros.
    #         np.pad(images, ((0, 0), (padding, padding), (padding, padding))) does it.
    k = kernel.shape[0]
    n, height, width = images.shape
    # TODO 2: the two output sizes must take the stride into account:
    #         (size - k) // stride + 1
    out_h = height - k + 1
    out_w = width - k + 1
    out = np.zeros((n, out_h, out_w))
    for row in range(out_h):
        for col in range(out_w):
            # TODO 3: the patch for output position (row, col) starts at
            #         (row * stride, col * stride), not at (row, col).
            patch = images[:, row:row + k, col:col + k]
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
