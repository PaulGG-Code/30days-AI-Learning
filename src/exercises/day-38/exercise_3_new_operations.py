"""
Lesson 38, Exercise 3: Teach the engine two new operations

The Value class below knows +, *, ** and tanh. Add two more:

  relu()  max(0, x)   derivative: 1 where x > 0, otherwise 0
  exp()   e ** x      derivative: e ** x (the same as its own output)

Each new operation needs exactly two things: compute the output number, and
say how to pass the output's gradient back to the input. The checks at the
bottom compare your gradients with finite differences. Pure Python: no imports
beyond math.
"""
import math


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

    def relu(self):
        # TODO 1: the output number should be max(0, self.data), and _backward should add
        #         out.grad to self.grad only where self.data > 0. Use tanh() above as a model.
        out = Value(self.data, (self,))            # placeholder: wrong value, no gradient
        return out

    def exp(self):
        # TODO 2: the output number should be math.exp(self.data), and _backward should add
        #         (that same number) * out.grad to self.grad.
        out = Value(self.data, (self,))            # placeholder: wrong value, no gradient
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


def check(description, function, x0, expected_value):
    """Compare autograd's derivative of function at x0 with a finite-difference estimate."""
    x = Value(x0)
    result = function(x)
    result.backward()
    eps = 1e-6
    numeric = (function(Value(x0 + eps)).data - function(Value(x0 - eps)).data) / (2 * eps)
    value_ok = abs(result.data - expected_value) < 1e-6
    grad_ok = abs(x.grad - numeric) < 1e-5
    print(f"  {description:<34} value {result.data:+.4f} (expected {expected_value:+.4f})   "
          f"autograd {x.grad:+.4f}   numeric {numeric:+.4f}   {'OK' if value_ok and grad_ok else 'WRONG'}")


def sigmoid(x):
    """1 / (1 + e ** -x), built only from operations the engine knows."""
    return ((-x).exp() + 1) ** -1


print("relu:")
check("relu(x) at x = 2", lambda x: x.relu(), 2.0, 2.0)
check("relu(x) at x = -2", lambda x: x.relu(), -2.0, 0.0)
check("relu(3x - 1) * x at x = 1.5", lambda x: (x * 3 - 1).relu() * x, 1.5, 5.25)

print("exp:")
check("exp(x) at x = 1.5", lambda x: x.exp(), 1.5, math.exp(1.5))
check("exp(x * x) at x = 0.5", lambda x: (x * x).exp(), 0.5, math.exp(0.25))

print("sigmoid, built from exp, + and ** (no new rule needed):")
check("sigmoid(x) at x = 0.5", sigmoid, 0.5, 1 / (1 + math.exp(-0.5)))
