"""
Day 8 Example: A Convolution and a Max-Pooling Layer, by Hand
Slides a 3x3 filter over a small image of a handwritten digit to build a
feature map, applies ReLU, then shrinks the map with 2x2 max pooling.
Runs in the browser: uses only numpy, scikit-learn (for the image) and matplotlib.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits


def convolve2d(image, kernel):
    """Slide the kernel over the image (stride 1, no padding)."""
    kh, kw = kernel.shape
    out_h = image.shape[0] - kh + 1
    out_w = image.shape[1] - kw + 1
    feature_map = np.zeros((out_h, out_w))
    for row in range(out_h):
        for col in range(out_w):
            patch = image[row:row + kh, col:col + kw]     # the part under the filter
            feature_map[row, col] = np.sum(patch * kernel)  # multiply and add up
    return feature_map


def max_pool(feature_map, size=2):
    """Keep only the largest value in each size x size block."""
    out_h = feature_map.shape[0] // size
    out_w = feature_map.shape[1] // size
    pooled = np.zeros((out_h, out_w))
    for row in range(out_h):
        for col in range(out_w):
            block = feature_map[row * size:(row + 1) * size, col * size:(col + 1) * size]
            pooled[row, col] = block.max()
    return pooled


# An 8x8 grayscale image of a handwritten "1" (pixel values 0 = white .. 16 = dark)
digits = load_digits()
image = digits.images[1]
print(f"Input image: a handwritten {digits.target[1]}, shape {image.shape}")
print(image.astype(int))

# Two hand-made filters. In a real CNN these numbers are LEARNED by backpropagation.
filters = {
    "vertical edge (dark on the right)": np.array([[-1, 0, 1],
                                                   [-1, 0, 1],
                                                   [-1, 0, 1]]),
    "horizontal edge (dark below)": np.array([[-1, -1, -1],
                                              [0, 0, 0],
                                              [1, 1, 1]]),
}

results = {}
for name, kernel in filters.items():
    feature_map = convolve2d(image, kernel)      # 8x8 image, 3x3 filter -> 6x6 map
    activated = np.maximum(feature_map, 0)       # ReLU: keep only positive responses
    pooled = max_pool(activated, size=2)         # 6x6 -> 3x3
    results[name] = (activated, pooled)

    print(f"\nFilter: {name}")
    print(f"Feature map after ReLU, shape {activated.shape}:")
    print(activated.astype(int))
    print(f"After 2x2 max pooling, shape {pooled.shape}:")
    print(pooled.astype(int))

print("\nEach filter lights up where its pattern appears in the image.")
print("Pooling keeps the strongest responses and makes the map four times smaller.")

# Show the image and the feature maps side by side
fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
axes[0].imshow(image, cmap="gray_r")
axes[0].set_title("Input image")
for ax, (name, (activated, _)) in zip(axes[1:], results.items()):
    ax.imshow(activated, cmap="viridis")
    ax.set_title(name.split(" (")[0] + " feature map")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
