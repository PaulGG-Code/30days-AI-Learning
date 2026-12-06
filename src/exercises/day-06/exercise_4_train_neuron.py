"""
Day 6, Exercise 4: Train a neuron with gradient descent

In Exercise 3 the weights for the AND gate were handed to you.
Now the neuron must find them itself, by repeating:
forward pass -> measure the loss -> compute gradients -> update the weights.
"""
import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# The four possible inputs and the answer we want for each (logical AND)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([0, 0, 0, 1], dtype=float)

weights = np.zeros(2)  # start knowing nothing
bias = 0.0
learning_rate = 1.0
epochs = 2000

for epoch in range(epochs + 1):
    # Forward pass: predictions for all four inputs at once
    predictions = sigmoid(X @ weights + bias)

    # Loss: binary cross-entropy (small when predictions are close to y)
    loss = -np.mean(y * np.log(predictions) + (1 - y) * np.log(1 - predictions))
    if epoch % 400 == 0:
        print(f"epoch {epoch:4d}  loss = {loss:.4f}")

    # Backward pass. For a sigmoid neuron with this loss, the gradients are simple:
    errors = predictions - y
    # TODO 1: gradient for the weights: X.T @ errors / len(y)
    grad_weights = np.zeros(2)
    # TODO 2: gradient for the bias: the mean of errors
    grad_bias = 0.0

    # TODO 3: gradient descent update for weights and bias:
    #         new value = old value - learning_rate * gradient

print(f"\nLearned weights: {np.round(weights, 2)}, bias: {bias:.2f}")
for inputs, target, prediction in zip(X, y, sigmoid(X @ weights + bias)):
    print(f"  {inputs.astype(int)} -> {prediction:.3f} (target {int(target)})")

# TODO 4: when AND works, change y above to [0, 1, 1, 0] (logical XOR:
#         1 when exactly one input is 1) and run again. What happens?
