"""
Lesson 38, Exercise 4: Write the optimiser object

PyTorch splits training into three calls:

    optimiser.zero_grad()    forget the gradients of the previous step
    loss.backward()          compute the new gradients (the autograd engine)
    optimiser.step()         use the gradients to change the parameters

The engine and the network below are the lesson's. The SGD class is an empty
shell, so the loss never changes. Fill in its two methods, then compare a
correct training run with one where zero_grad() is never called.
"""
import math
import random
from sklearn.datasets import make_moons


class Value:
    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0.0
        self._parents = parents
        self._backward = lambda: None

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))

        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, exponent):
        out = Value(self.data ** exponent, (self,))

        def _backward():
            self.grad += exponent * self.data ** (exponent - 1) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,))

        def _backward():
            self.grad += (1 - t * t) * out.grad
        out._backward = _backward
        return out

    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other

    def backward(self):
        order, seen = [], set()
        stack = [(self, False)]
        while stack:
            node, parents_done = stack.pop()
            if parents_done:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                for parent in node._parents:
                    stack.append((parent, False))
        self.grad = 1.0
        for node in reversed(order):
            node._backward()


class SGD:
    """Plain gradient descent, with the same two methods as a PyTorch optimiser."""

    def __init__(self, parameters, learning_rate):
        self.parameters = parameters
        self.learning_rate = learning_rate

    def zero_grad(self):
        # TODO 1: set .grad to 0.0 for every parameter in self.parameters.
        pass

    def step(self):
        # TODO 2: for every parameter, subtract learning_rate * grad from its .data.
        pass


X, y = make_moons(n_samples=250, noise=0.15, random_state=0)
labels = 2 * y - 1
X_train, y_train, X_test, y_test = X[:40], labels[:40], X[40:], labels[40:]


def train(call_zero_grad, steps=40):
    random.seed(0)                         # the same starting weights as the lesson
    hidden_w = [[Value(random.uniform(-1, 1)) for _ in range(2)] for _ in range(6)]
    hidden_b = [Value(0.0) for _ in range(6)]
    out_w = [Value(random.uniform(-1, 1)) for _ in range(6)]
    out_b = Value(0.0)
    parameters = [w for row in hidden_w for w in row] + hidden_b + out_w + [out_b]

    def network(point):
        hidden = [(w[0] * point[0] + w[1] * point[1] + bias).tanh() for w, bias in zip(hidden_w, hidden_b)]
        return (sum(w * h for w, h in zip(out_w, hidden)) + out_b).tanh()

    optimiser = SGD(parameters, learning_rate=1.0)
    for step in range(1, steps + 1):
        loss = sum((network(p) - t) ** 2 for p, t in zip(X_train, y_train)) * (1 / len(X_train))
        if call_zero_grad:
            optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if step in (1, 10, 20, 40):
            print(f"  step {step:2d}   loss {loss.data:.4f}")
    correct = sum((network(p).data > 0) == (t > 0) for p, t in zip(X_test, y_test))
    print(f"  accuracy on {len(X_test)} unseen points: {correct / len(X_test):.3f}")


print("Run A: zero_grad() before every backward()")
train(call_zero_grad=True)
print("\nRun B: zero_grad() never called")
train(call_zero_grad=False)
