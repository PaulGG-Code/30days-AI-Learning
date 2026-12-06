These exercises practise the arithmetic inside a neuron and a network, then have you build one neuron and train it with gradient descent.

## Exercise 1: One neuron by hand

A neuron has three inputs, 2.0, -1.0 and 0.5. Their weights are 0.5, 1.0 and -2.0, and the bias is 0.5.

1. Calculate the weighted sum plus bias (call it `z`).
2. What does the neuron output if its activation function is ReLU?
3. What does it output if its activation function is sigmoid, `1 / (1 + e^(-z))`? Use a calculator, with `e^0.5 ≈ 1.649`.
4. Which single input would you change, and in which direction, to make the ReLU neuron output something other than zero?

<details>
<summary>Show answer</summary>

1. `z = (2.0 × 0.5) + (-1.0 × 1.0) + (0.5 × -2.0) + 0.5 = 1.0 - 1.0 - 1.0 + 0.5 = -0.5`
2. ReLU outputs zero for any negative number, so the output is **0**.
3. `1 / (1 + e^0.5) = 1 / (1 + 1.649) = 1 / 2.649 ≈ 0.378`
4. Several answers work, as long as `z` ends up above zero. Raising the first input helps because its weight is positive (anything above 3.0 gives a positive `z`). Raising the second input above -0.5 also works. Lowering the third input below 0.25 works too, because its weight is negative, so a smaller input means less is subtracted.

The same `z` gives different outputs under different activation functions: ReLU says "silent", while sigmoid says "0.378, a bit below the middle".

</details>

## Exercise 2: Count the parameters

A network has 2 input neurons, a hidden layer of 10 neurons, a second hidden layer of 5 neurons and 1 output neuron. Every layer is fully connected to the next. How many weights and how many biases does the network have to learn in total? (This is the network in today's `simple_neural_network.py` example.)

<details>
<summary>Show answer</summary>

Each neuron has one weight for every neuron in the previous layer, plus one bias. Input neurons have neither, because they only pass values on.

| Layer            | Weights      | Biases |
| :--------------- | :----------- | :----- |
| Hidden layer 1   | 2 × 10 = 20  | 10     |
| Hidden layer 2   | 10 × 5 = 50  | 5      |
| Output layer     | 5 × 1 = 5    | 1      |

That is 75 weights and 16 biases, **91 parameters** in all. Training means finding good values for all 91 numbers by gradient descent. The large language models met later in the course are built on the same principle with billions of parameters.

</details>

## Exercise 3: Build one neuron

Open the "Run it" tab and pick `exercise_3_single_neuron.py` from the file list. Follow the `# TODO` comments to finish two functions:

1. `sigmoid(z)`, which returns `1 / (1 + e^(-z))`,
2. `neuron(inputs, weights, bias)`, which returns the sigmoid of the weighted sum plus bias.

You are done when Part A prints the answer you worked out by hand in Exercise 1 (0.378) and Part B prints a number close to 1 only for `1 AND 1`.

<details>
<summary>Show answer</summary>

```python
import numpy as np


def sigmoid(z):
    """Squash any number into the range 0 to 1."""
    return 1 / (1 + np.exp(-z))


def neuron(inputs, weights, bias):
    """One neuron: weighted sum of the inputs, plus bias, through sigmoid."""
    z = np.dot(inputs, weights) + bias
    return sigmoid(z)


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
```

Expected output:

```
Exercise 1 neuron output: 0.378

AND gate:
  0 AND 0 -> 0.000
  0 AND 1 -> 0.007
  1 AND 0 -> 0.007
  1 AND 1 -> 0.993
```

In the AND gate, each input has a weight of 10 and the bias is -15. One input on its own gives `10 - 15 = -5`, and sigmoid turns that into nearly 0. Both together give `20 - 15 = 5`, which becomes nearly 1. The bias is acting as the "adjustable threshold" the lesson describes: the inputs must add up to more than 15 before the neuron fires.

</details>

## Exercise 4: Train the neuron

Open the "Run it" tab and pick `exercise_4_train_neuron.py`. In Exercise 3 the AND weights were given to you. Here the neuron starts with weights and bias of zero and has to learn them. The forward pass and the loss are already written. Follow the `# TODO` comments to compute the two gradients and apply the gradient descent update.

You are done when the loss falls below 0.01 and the four predictions are close to their targets. Then do TODO 4: change the targets `y` to `[0, 1, 1, 0]` (XOR, which is 1 when exactly one input is 1), run again, and explain what you see.

<details>
<summary>Show answer</summary>

```python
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
    grad_weights = X.T @ errors / len(y)
    grad_bias = np.mean(errors)

    # Gradient descent: step against the gradient
    weights = weights - learning_rate * grad_weights
    bias = bias - learning_rate * grad_bias

print(f"\nLearned weights: {np.round(weights, 2)}, bias: {bias:.2f}")
for inputs, target, prediction in zip(X, y, sigmoid(X @ weights + bias)):
    print(f"  {inputs.astype(int)} -> {prediction:.3f} (target {int(target)})")
```

Expected output:

```
epoch    0  loss = 0.6931
epoch  400  loss = 0.0429
epoch  800  loss = 0.0218
epoch 1200  loss = 0.0145
epoch 1600  loss = 0.0109
epoch 2000  loss = 0.0087

Learned weights: [8.82 8.82], bias: -13.40
  [0 0] -> 0.000 (target 0)
  [0 1] -> 0.010 (target 0)
  [1 0] -> 0.010 (target 0)
  [1 1] -> 0.986 (target 1)
```

The neuron found weights of about 8.8 and a bias of about -13.4 by itself. They are not the same as the hand-picked 10, 10 and -15 from Exercise 3, but they do the same job: one input alone is not enough to pass the threshold, two are.

With the XOR targets `y = np.array([0, 1, 1, 0], dtype=float)` the output is:

```
epoch    0  loss = 0.6931
epoch  400  loss = 0.6931
epoch  800  loss = 0.6931
epoch 1200  loss = 0.6931
epoch 1600  loss = 0.6931
epoch 2000  loss = 0.6931

Learned weights: [0. 0.], bias: 0.00
  [0 0] -> 0.500 (target 0)
  [0 1] -> 0.500 (target 1)
  [1 0] -> 0.500 (target 1)
  [1 1] -> 0.500 (target 0)
```

The loss never moves from 0.6931 and every prediction stays at 0.5, which is the neuron saying "I cannot tell". This is not a bug in your code. A single neuron can only separate its inputs with one straight line, and no straight line puts (0,1) and (1,0) on one side and (0,0) and (1,1) on the other. However long you train it, one neuron cannot learn XOR. Solving it takes a hidden layer with a non-linear activation function, which is the reason networks have layers at all, and the starting point of today's `neural_network_from_scratch.py` example.

</details>
