"""
Lesson 38 Heavy Example: The Same Ideas in PyTorch

The browser example built a scalar autograd engine (the Value class) and used it
to train a 2 -> 6 -> 1 network on a two-moons dataset. This file does the same
things with PyTorch, so you can see how each piece of our engine maps onto the
real one.

  Part 1  the engine's four checks, with tensors instead of Values
  Part 2  the same network, the same starting weights and the same data, trained
          with hand-written updates: the losses should match the browser example
  Part 3  the idiomatic version: nn.Sequential + an optimiser object

This file does NOT run in the browser: it needs PyTorch. Copy it into a Colab
notebook (PyTorch and scikit-learn are already installed there) or run it locally
after `pip install torch scikit-learn`. It needs no GPU and finishes quickly.
"""
import random
import torch
import torch.nn as nn
from sklearn.datasets import make_moons

# --- Part 1: the same checks ---------------------------------------------------
# requires_grad=True is PyTorch's way of saying "this is a Value whose gradient I want".
print("Check 1: c = a * b + a ** 2 with a = 2, b = -3")
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(-3.0, requires_grad=True)
c = a * b + a ** 2                       # PyTorch records the graph while computing, as our engine did
c.backward()                             # same name, same job as Value.backward()
print(f"  c = {c.item()}   dc/da = {a.grad.item()} (expected 1.0)   dc/db = {b.grad.item()} (expected 2.0)")
print(f"  c remembers how it was made: grad_fn is a {type(c.grad_fn).__name__}")

print("\nCheck 2: a value used twice receives gradient twice")
x = torch.tensor(3.0, requires_grad=True)
y = x * x
y.backward()
print(f"  y = x * x at x = 3: dy/dx = {x.grad.item()} (expected 6.0)")

print("\nCheck 3: gradients pile up unless they are reset to zero")
y = x * x                                # a fresh graph, as in every training step
y.backward()
print(f"  after a second backward pass: x.grad = {x.grad.item()} (6 + 6, exactly as in our engine)")
x.grad.zero_()                           # the PyTorch spelling of x.grad = 0.0
y = x * x
y.backward()
print(f"  after x.grad.zero_() and a third pass: x.grad = {x.grad.item()}")

print("\nCheck 4: f = (tanh(0.5*w1 - 1.5*w2 + bias) - 1) ** 2")
w = torch.tensor([0.8, -0.4, 0.1], dtype=torch.float64, requires_grad=True)   # w1, w2, bias in ONE tensor
f = (torch.tanh(w[0] * 0.5 + w[1] * -1.5 + w[2]) - 1) ** 2
f.backward()
print("  autograd:", [round(g, 8) for g in w.grad.tolist()])
print("  the browser example printed -0.07166101, +0.21498304, -0.14332203")

# --- Part 2: the same network, hand-written updates -----------------------------
# The same data and the same 40 training points as the browser example.
X, y = make_moons(n_samples=250, noise=0.15, random_state=0)
X = torch.tensor(X, dtype=torch.float64)             # float64 to match plain Python numbers
labels = torch.tensor(2 * y - 1, dtype=torch.float64)
X_train, y_train, X_test, y_test = X[:40], labels[:40], X[40:], labels[40:]

# The same starting weights: the same random draws in the same order.
random.seed(0)
W1 = torch.tensor([[random.uniform(-1, 1) for _ in range(2)] for _ in range(6)],
                  dtype=torch.float64, requires_grad=True)             # (6, 2): 6 hidden neurons, 2 inputs
b1 = torch.zeros(6, dtype=torch.float64, requires_grad=True)
w2 = torch.tensor([random.uniform(-1, 1) for _ in range(6)],
                  dtype=torch.float64, requires_grad=True)             # (6,): one weight per hidden neuron
b2 = torch.zeros(1, dtype=torch.float64, requires_grad=True)
parameters = [W1, b1, w2, b2]            # 4 tensors holding the same 25 numbers as our 25 Values


def network(points):
    """Forward pass for a whole batch at once: (N, 2) in, (N,) out."""
    hidden = torch.tanh(points @ W1.T + b1)          # (N, 6)
    return torch.tanh(hidden @ w2 + b2)              # (N,)


def accuracy(points, targets):
    with torch.no_grad():                            # measuring only: do not record a graph
        return ((network(points) > 0) == (targets > 0)).double().mean().item()


print("\nPart 2: 2 -> 6 -> 1 network, same starting weights as the browser example")
learning_rate = 1.0
for step in range(1, 61):
    loss = ((network(X_train) - y_train) ** 2).mean()      # forward: builds the graph
    for p in parameters:                                    # zero the old gradients
        if p.grad is not None:
            p.grad.zero_()
    loss.backward()                                         # backward: fills in p.grad for all four tensors
    with torch.no_grad():                                   # the update itself must not be recorded
        for p in parameters:
            p -= learning_rate * p.grad
    if step == 1 or step % 10 == 0:
        print(f"  step {step:3d}   loss {loss.item():.4f}   train accuracy {accuracy(X_train, y_train):.2f}")
print(f"  accuracy on {len(X_test)} unseen points: {accuracy(X_test, y_test):.3f}")
print("  the browser example printed losses 0.8956, 0.3333, 0.3158, 0.2764, 0.1944, 0.1176, 0.0760")
print("  and 0.957 on the unseen points")

# --- Part 3: the idiomatic version ----------------------------------------------
# In everyday PyTorch you do not manage weight tensors yourself. Layers own their
# parameters, and an optimiser object does the zeroing and the update.
torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(2, 6), nn.Tanh(),
    nn.Linear(6, 1), nn.Tanh(),
).double()                                # .double() switches the weights to float64, like our data
optimiser = torch.optim.SGD(model.parameters(), lr=1.0)
loss_fn = nn.MSELoss()

print("\nPart 3: the same network as nn.Sequential (PyTorch's own starting weights, so different numbers)")
print(f"  parameters: {sum(p.numel() for p in model.parameters())}")
for step in range(1, 61):
    optimiser.zero_grad()                                   # 1. forget the old gradients
    predictions = model(X_train).squeeze(1)                 #    forward pass: (40, 1) -> (40,)
    loss = loss_fn(predictions, y_train)
    loss.backward()                                         # 2. compute the new gradients
    optimiser.step()                                        # 3. change the parameters
    if step == 1 or step % 10 == 0:
        print(f"  step {step:3d}   loss {loss.item():.4f}")

with torch.no_grad():
    test_predictions = model(X_test).squeeze(1)
print(f"  accuracy on {len(X_test)} unseen points: "
      f"{((test_predictions > 0) == (y_test > 0)).double().mean().item():.3f}")
