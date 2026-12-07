"""
Lesson 38 Example: A Tiny Autograd Engine

In Lesson 35 we derived every gradient by hand. Frameworks do not. They RECORD
each arithmetic operation as it happens, building a graph, and then walk that
graph backwards applying the chain rule one small step at a time.

  Part 1  the Value class: a number that remembers how it was made
  Part 2  checks: hand-computed derivatives, accumulation, zeroing, finite differences
  Part 3  a 2 -> 6 -> 1 network built from Values, trained on a two-moons dataset

Part 1 and 2 are pure Python. numpy, scikit-learn and matplotlib are used only
for the data and the figure.
"""
import math
import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons


# --- Part 1: the engine -------------------------------------------------------
class Value:
    """One number in a computation, plus what is needed to differentiate through it."""

    def __init__(self, data, parents=()):
        self.data = data                  # the number itself
        self.grad = 0.0                   # d(final result) / d(this number), filled in by backward()
        self._parents = parents           # the Values this one was computed from
        self._backward = lambda: None     # how to pass this node's grad on to its parents

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))

        def _backward():                  # out = a + b: both parents get out's gradient unchanged
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))

        def _backward():                  # out = a * b: d(out)/da = b and d(out)/db = a
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, exponent):          # exponent is a plain number, e.g. x ** 2
        out = Value(self.data ** exponent, (self,))

        def _backward():                  # d(x ** n)/dx = n * x ** (n - 1)
            self.grad += exponent * self.data ** (exponent - 1) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,))

        def _backward():                  # d(tanh x)/dx = 1 - tanh(x) ** 2
            self.grad += (1 - t * t) * out.grad
        out._backward = _backward
        return out

    # Everything else is built from the operations above, so it needs no new rules.
    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other

    def backward(self):
        """Fill in .grad for every Value that this one depends on."""
        # 1. Topological order: every node comes after all of its parents.
        order, seen = [], set()
        stack = [(self, False)]
        while stack:
            node, parents_done = stack.pop()
            if parents_done:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))            # come back to this node after its parents
                for parent in node._parents:
                    stack.append((parent, False))
        # 2. Walk it in reverse: from the result back towards the inputs.
        self.grad = 1.0                                # d(result)/d(result) = 1
        for node in reversed(order):
            node._backward()
        return len(order)


# --- Part 2: is it right? -----------------------------------------------------
print("Check 1: c = a * b + a ** 2 with a = 2, b = -3")
a, b = Value(2.0), Value(-3.0)
c = a * b + a ** 2
nodes = c.backward()
print(f"  c = {c.data}, graph of {nodes} nodes")
print(f"  dc/da = {a.grad}   (by hand: b + 2a = -3 + 4 = 1)")
print(f"  dc/db = {b.grad}   (by hand: a = 2)")

print("\nCheck 2: a value used twice receives gradient twice (this is why we write +=)")
x = Value(3.0)
y = x * x                                 # x is BOTH parents of y
y.backward()
print(f"  y = x * x at x = 3: dy/dx = {x.grad}   (by hand: 2x = 6; with '=' instead of '+=' we would get 3)")

print("\nCheck 3: gradients pile up unless they are reset to zero")
y = x * x
y.backward()                              # second backward pass without zeroing x.grad
print(f"  after a second backward pass: x.grad = {x.grad}   (6 + 6: wrong for a training step)")
x.grad = 0.0
y = x * x
y.backward()
print(f"  after x.grad = 0.0 and a third pass: x.grad = {x.grad}")


def f(w1, w2, bias):                      # one tanh neuron with fixed inputs 0.5 and -1.5, then squared
    return ((w1 * 0.5 + w2 * -1.5 + bias).tanh() - 1) ** 2


print("\nCheck 4: autograd vs finite differences for f = (tanh(0.5*w1 - 1.5*w2 + bias) - 1) ** 2")
start = [0.8, -0.4, 0.1]
params = [Value(v) for v in start]
f(*params).backward()
eps = 1e-6
for i, name in enumerate(["w1", "w2", "bias"]):
    up, down = list(start), list(start)
    up[i] += eps
    down[i] -= eps
    numeric = (f(*[Value(v) for v in up]).data - f(*[Value(v) for v in down]).data) / (2 * eps)
    print(f"  df/d{name:<4}: autograd {params[i].grad:+.8f}   numeric {numeric:+.8f}")

# --- Part 3: a network made of Values ------------------------------------------
X, y = make_moons(n_samples=250, noise=0.15, random_state=0)
labels = 2 * y - 1                        # the two classes become -1 and +1
X_train, y_train, X_test, y_test = X[:40], labels[:40], X[40:], labels[40:]

random.seed(0)
N_HIDDEN = 6
# Every weight and bias is a Value, so the engine can find its gradient.
hidden_w = [[Value(random.uniform(-1, 1)) for _ in range(2)] for _ in range(N_HIDDEN)]
hidden_b = [Value(0.0) for _ in range(N_HIDDEN)]
out_w = [Value(random.uniform(-1, 1)) for _ in range(N_HIDDEN)]
out_b = Value(0.0)
parameters = [w for row in hidden_w for w in row] + hidden_b + out_w + [out_b]


def network(point):
    """Forward pass for ONE 2-D point. Ordinary arithmetic; the graph builds itself."""
    hidden = [(w[0] * point[0] + w[1] * point[1] + bias).tanh() for w, bias in zip(hidden_w, hidden_b)]
    return (sum(w * h for w, h in zip(out_w, hidden)) + out_b).tanh()


def accuracy(points, targets):
    return sum((network(p).data > 0) == (t > 0) for p, t in zip(points, targets)) / len(targets)


print(f"\nTraining a 2 -> {N_HIDDEN} -> 1 network ({len(parameters)} parameters) on {len(X_train)} points")
learning_rate, losses = 1.0, []
for step in range(1, 61):
    # Forward: build one graph for the whole training set, ending in a single loss Value.
    loss = sum((network(p) - t) ** 2 for p, t in zip(X_train, y_train)) * (1 / len(X_train))
    for p in parameters:                  # zero the gradients left over from the last step
        p.grad = 0.0
    graph_size = loss.backward()          # backward: one call fills in every parameter's gradient
    for p in parameters:                  # gradient descent, exactly as in Lesson 35
        p.data -= learning_rate * p.grad
    losses.append(loss.data)
    if step == 1 or step % 10 == 0:
        print(f"  step {step:3d}   loss {loss.data:.4f}   train accuracy {accuracy(X_train, y_train):.2f}")

print(f"The loss graph had {graph_size} nodes; one backward() call differentiated all of it.")
print(f"Accuracy on {len(X_test)} points the network never saw: {accuracy(X_test, y_test):.3f}")

# --- Figure: loss curve and decision regions ------------------------------------
# A trained network is only numbers: copy them into numpy arrays to colour the plane quickly.
W1 = np.array([[w.data for w in row] for row in hidden_w])
b1 = np.array([bias.data for bias in hidden_b])
w2 = np.array([w.data for w in out_w])
xx, yy = np.meshgrid(np.linspace(-1.6, 2.6, 120), np.linspace(-1.2, 1.7, 120))
grid = np.column_stack([xx.ravel(), yy.ravel()])
scores = np.tanh(np.tanh(grid @ W1.T + b1) @ w2 + out_b.data).reshape(xx.shape)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(range(1, len(losses) + 1), losses)
axes[0].set_title("Loss of the autograd-trained network")
axes[0].set_xlabel("Step")
axes[0].set_ylabel("Mean squared error")
axes[0].grid(True, alpha=0.3)
axes[1].contourf(xx, yy, scores, levels=[-1, 0, 1], colors=["#f4c7a1", "#a9c9e8"], alpha=0.7)
axes[1].scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap="coolwarm_r", s=12, alpha=0.6, label="unseen points")
axes[1].scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="coolwarm_r", s=45, edgecolor="black", label="training points")
axes[1].set_title("What the network learned")
axes[1].legend(loc="upper right")
plt.tight_layout()
plt.show()
