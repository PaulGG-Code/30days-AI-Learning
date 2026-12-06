"""
Day 6, Exercise 3: Build one artificial neuron

A neuron multiplies each input by a weight, adds everything up, adds a
bias, and passes the result through an activation function.
Fill in the two functions, then run the file.
"""
import numpy as np


def sigmoid(z):
    """Squash any number into the range 0 to 1."""
    # TODO 1: return 1 / (1 + e^(-z)). Use np.exp(-z) for e^(-z).
    return 0.0


def neuron(inputs, weights, bias):
    """One neuron: weighted sum of the inputs, plus bias, through sigmoid."""
    # TODO 2: compute z, the weighted sum of the inputs plus the bias.
    #         Hint: np.dot(inputs, weights) multiplies matching items and adds them up.
    z = 0.0
    # TODO 3: return sigmoid(z) instead of z.
    return z


# Part A: the neuron from Exercise 1
inputs = np.array([2.0, -1.0, 0.5])
weights = np.array([0.5, 1.0, -2.0])
bias = 0.5
print(f"Exercise 1 neuron output: {neuron(inputs, weights, bias):.3f}")

# Part B: with the right weights, one neuron behaves like a logical AND:
# it outputs close to 1 only when both inputs are 1.
and_weights = np.array([10.0, 10.0])
and_bias = -15.0
print("\nAND gate:")
for a in [0, 1]:
    for b in [0, 1]:
        output = neuron(np.array([a, b]), and_weights, and_bias)
        print(f"  {a} AND {b} -> {output:.3f}")
