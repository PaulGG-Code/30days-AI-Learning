"""
Lesson 56, Exercise 3: What survives on the skip path?

The lesson said that in a pre-norm network nothing sits on the skip path, while
in a post-norm network every layer's normalisation rescales it. Here you
measure that: after `depth` layers, how much of the final vector is still the
original input, carried down the skip connections?

Forward passes only; nothing is trained. The script runs as it is, but the
skip-path multiplier is never updated, so the post-norm columns are wrong.
"""
import numpy as np
from sklearn.datasets import load_digits

WIDTH = 64
digits = load_digits()
X = digits.data / 16.0
X = (X - X.mean()) / X.std()
x = X[:256]

def rms(a):
    return float(np.sqrt(np.mean(a ** 2)))

def layer_norm(x):
    centred = x - x.mean(axis=1, keepdims=True)
    std = np.sqrt((centred ** 2).mean(axis=1, keepdims=True)) + 1e-5
    return centred / std, std

def branch(u, W):
    return np.maximum(u, 0) @ W                       # relu, then one matrix

def input_share(design, std, depth, seed=0):
    """How much of the final vector is still the untouched input?
    Returns (multiplier on the skip path) * rms(input) / rms(final vector)."""
    rng = np.random.default_rng(seed)
    weights = [rng.normal(0, std, (WIDTH, WIDTH)) for _ in range(depth)]
    h, multiplier = x, 1.0
    for W in weights:
        if design == "pre-norm":
            normed, _ = layer_norm(h)
            h = h + branch(normed, W)                 # nothing touches the skip path
        else:                                         # post-norm
            h, norm_std = layer_norm(h + branch(h, W))
            # TODO 1: the norm divided everything, including the copy of the input
            #         that came down the skip, by norm_std (one value per example).
            #         Multiply `multiplier` by the mean of 1 / norm_std.
    # TODO 2: return the share: multiplier * rms(x) / rms(h).
    #         (For pre-norm the multiplier stays 1: only the growth of h matters.)
    return 1.0                                        # placeholder

SMALL, SCALED = 0.05, float(np.sqrt(2.0 / WIDTH))
print("Share of the final vector that is still the original input (1.0 = all of it)\n")
print(f"{'depth':>6}{'pre-norm':>12}{'post-norm':>12}{'pre-norm':>12}{'post-norm':>12}")
print(f"{'':>6}{'std 0.05':>12}{'std 0.05':>12}{'scaled':>12}{'scaled':>12}")
for depth in (4, 8, 16, 32, 64):
    row = [input_share(design, std, depth)
           for std in (SMALL, SCALED) for design in ("pre-norm", "post-norm")]
    print(f"{depth:>6}" + "".join(f"{value:>12.2g}" for value in row))

# TODO 3: with scaled init the branch is about as large as the skip, so the sum
#         has about twice the mean square and the norm divides by about sqrt(2)
#         at every layer. Print that prediction, 0.5 ** (depth / 2), for the same
#         five depths and compare it with your post-norm "scaled" column.
