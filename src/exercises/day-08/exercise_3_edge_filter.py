"""
Day 8, Exercise 3: Slide a filter over an image

The 6x6 "image" below is dark (0) on the left and bright (9) on the right.
Your job: finish convolve2d so that it slides the 3x3 filter over the image
and produces a 4x4 feature map.
"""
import numpy as np

image = np.array([
    [0, 0, 0, 9, 9, 9],
    [0, 0, 0, 9, 9, 9],
    [0, 0, 0, 9, 9, 9],
    [0, 0, 0, 9, 9, 9],
    [0, 0, 0, 9, 9, 9],
    [0, 0, 0, 9, 9, 9],
])

# Responds strongly where the image gets brighter from left to right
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
    # TODO: for every position (row, col) of the output:
    #   1. cut out the patch of the image that lies under the kernel
    #   2. multiply the patch by the kernel, element by element
    #   3. add up the result and store it in feature_map[row, col]
    return feature_map


feature_map = convolve2d(image, vertical_edge)
print("Feature map shape:", feature_map.shape)
print(feature_map)

# TODO (second part): make a horizontal edge filter by turning the vertical one
# on its side (vertical_edge.T) and print its feature map for the same image.
