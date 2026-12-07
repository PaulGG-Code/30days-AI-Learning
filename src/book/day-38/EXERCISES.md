These exercises practise tracing a computation graph by hand, spotting a parameter that has fallen out of the graph, and extending the lesson's engine with new operations and an optimiser.

## Exercise 1: Trace a graph by hand

Take `a = 1`, `b = 2` and the two lines `d = a + b` and `e = d * b`. (a) Draw or list the nodes of the graph and compute the forward values. (b) Do the backward pass by hand: start with `e.grad = 1` and apply the local rules in reverse order to find `d.grad`, `a.grad` and `b.grad`. (c) Check `b.grad` against ordinary calculus. (d) If the local rules used `=` instead of `+=`, what would `b.grad` be?

<details>
<summary>Show answer</summary>

(a) Four nodes: `a = 1`, `b = 2`, `d = a + b = 3` with parents `a` and `b`, and `e = d * b = 6` with parents `d` and `b`. Note that `b` is a parent of both `d` and `e`.

(b) Start with `e.grad = 1`.

- `e = d * b` is a multiplication, so each input receives the *other* input times `e.grad`. `d.grad` becomes `b * 1 = 2`. `b.grad` becomes `d * 1 = 3`.
- `d = a + b` is an addition, so both inputs receive `d.grad` unchanged. `a.grad` becomes 2. `b.grad` receives another 2 and becomes `3 + 2 = 5`.

So `d.grad = 2`, `a.grad = 2`, `b.grad = 5`. The order mattered: `d` had to receive its gradient from `e` before passing it on to `a` and `b`. That is what the topological sort guarantees.

(c) Written out, `e = (a + b) * b = a*b + b**2`. The derivative with respect to `b` is `a + 2b = 1 + 4 = 5`, and with respect to `a` it is `b = 2`. Both match.

(d) With `=`, the second assignment to `b.grad` would overwrite the first, and `b.grad` would be 2 (or 3, if the rules happened to run in the other order). Either is wrong. `b` influences `e` along two paths, directly and through `d`, and the true gradient is the sum over all paths. `+=` is how the engine adds paths together.

</details>

## Exercise 2: The weights that never learn

A colleague "optimises" the lesson's network by changing one expression in the forward pass, from `w[0] * point[0]` to `w[0].data * point[0]`, reasoning that the input is only a constant anyway. The script still runs. But after 60 steps the loss is stuck at 0.3047 instead of reaching 0.0760, accuracy on the unseen points is 0.867 instead of 0.957, and the graph has 2,222 nodes instead of 2,468. What happened, which parameters are affected, and how would you have found the problem without reading the forward pass?

<details>
<summary>Show answer</summary>

`w[0].data` is a plain Python number, not a Value. Multiplying it by `point[0]` gives another plain number, so that multiplication is never recorded: the result enters the graph as a constant with no parents. The six weights that connect the first input to the six hidden neurons are no longer part of the graph at all. The missing 246 nodes are exactly those six weights and their 240 multiplications (6 neurons × 40 training points).

`backward()` can only reach nodes that are in the graph, so those six weights never receive any gradient. Their `.grad` stays at exactly 0.0, the update `p.data -= learning_rate * 0.0` changes nothing, and they keep their random starting values for ever. The other 19 parameters still train, which is why the loss falls at first and the script looks healthy; but the network is stuck with a random, frozen view of the first coordinate, and it cannot fit the two moons.

How to find it: after one call to `loss.backward()`, print the gradient of every parameter. A gradient that is exactly `0.0`, not merely small, for a parameter that is plainly used, is the signature of a parameter that has fallen out of the graph. You can also compare a weight's value before and after a few steps, or count the nodes, as the lesson's `backward()` does.

The same mistake is common in PyTorch: calling `.item()`, `.detach()` or `.numpy()` on a tensor in the middle of a model, or rebuilding a tensor from plain numbers, cuts the graph at that point. There is no error message, because computing with constants is perfectly legal.

</details>

## Exercise 3: Teach the engine two new operations

Open the "Run it" tab and pick `exercise_3_new_operations.py` from the file list. It contains the lesson's `Value` class with two unfinished methods: `relu()` and `exp()`. Each currently returns its input unchanged with no backward rule, so all six checks print `WRONG`. Implement both (TODO 1 and TODO 2), using `tanh()` as a model. You are done when all six lines say `OK`, including the last one, a sigmoid built out of `exp`, `+` and `**`, for which you write no rule at all.

<details>
<summary>Show answer</summary>

Each operation needs the output number and a `_backward` that multiplies the incoming gradient by the local slope.

```python
"""
Lesson 38, Exercise 3 (solution): Teach the engine two new operations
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
        out = Value(max(0.0, self.data), (self,))

        def _backward():                  # gradient passes only where the input was positive
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,))

        def _backward():                  # d(e ** x)/dx = e ** x, which we already computed
            self.grad += e * out.grad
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
```

Output:

```text
relu:
  relu(x) at x = 2                   value +2.0000 (expected +2.0000)   autograd +1.0000   numeric +1.0000   OK
  relu(x) at x = -2                  value +0.0000 (expected +0.0000)   autograd +0.0000   numeric +0.0000   OK
  relu(3x - 1) * x at x = 1.5        value +5.2500 (expected +5.2500)   autograd +8.0000   numeric +8.0000   OK
exp:
  exp(x) at x = 1.5                  value +4.4817 (expected +4.4817)   autograd +4.4817   numeric +4.4817   OK
  exp(x * x) at x = 0.5              value +1.2840 (expected +1.2840)   autograd +1.2840   numeric +1.2840   OK
sigmoid, built from exp, + and ** (no new rule needed):
  sigmoid(x) at x = 0.5              value +0.6225 (expected +0.6225)   autograd +0.2350   numeric +0.2350   OK
```

The last line is the point of the exercise. Nobody told the engine that the derivative of the sigmoid is `s * (1 - s)`, yet it found 0.2350, which is `0.6225 * (1 - 0.6225)`. It got there by chaining the rules for negation, `exp`, addition and `** -1`. This is how frameworks support a huge variety of functions: a modest set of primitive operations with known local rules, and composition for everything else.

One detail in `relu`: at exactly `x = 0` the slope is not defined (the function has a corner there). The code uses 0, which is the usual convention; it almost never matters in practice.

</details>

## Exercise 4: Write the optimiser object

Open the "Run it" tab and pick `exercise_4_optimiser_object.py`. It holds the lesson's engine and network, with a training loop written in PyTorch's style: `optimiser.zero_grad()`, `loss.backward()`, `optimiser.step()`. The `SGD` class is an empty shell, so the loss stays at 0.8956. Fill in `zero_grad` (TODO 1) and `step` (TODO 2). You are done when Run A prints the lesson's losses (0.3333 at step 10, 0.1944 at step 40). Then look at Run B, which never calls `zero_grad()`, and explain what you see.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 38, Exercise 4 (solution): Write the optimiser object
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
        for parameter in self.parameters:
            parameter.grad = 0.0

    def step(self):
        for parameter in self.parameters:
            parameter.data -= self.learning_rate * parameter.grad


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
```

Output:

```text
Run A: zero_grad() before every backward()
  step  1   loss 0.8956
  step 10   loss 0.3333
  step 20   loss 0.3158
  step 40   loss 0.1944
  accuracy on 210 unseen points: 0.938

Run B: zero_grad() never called
  step  1   loss 0.8956
  step 10   loss 0.2490
  step 20   loss 0.2109
  step 40   loss 0.4000
  accuracy on 210 unseen points: 0.886
```

Run A reproduces the lesson exactly, which shows that the optimiser object is only a tidy home for the two loops we had written inline. Separating "compute the gradients" from "use the gradients" is what lets you swap plain SGD for momentum or Adam (Lesson 36) by changing one line: those optimisers differ only in what `step()` does with `.grad`.

Run B is the forgotten `zero_grad()`. At first it looks *better*: the loss is 0.2490 at step 10, against 0.3333. Without zeroing, `.grad` holds the sum of every gradient computed so far, so each step pushes in the direction of all past gradients at once, a kind of momentum that never fades. Early on, when all the gradients agree, that is simply a bigger step. But the pile only grows. By step 40 the steps are far too large, the weights have been thrown a long way, and the loss is 0.4000 and no longer improving. A loss of exactly 0.4000 is itself a clue: the tanh output has saturated, sitting at or very near -1 or +1 for every point, so each wrong point costs about `(1 - (-1)) ** 2 = 4`, and 4 of the 40 points wrong gives 4 × 4 / 40 = 0.4. A saturated tanh has a slope of almost zero, so hardly any gradient flows and the network cannot recover.

This is why the bug is nasty in practice. It does not crash, and for the first few steps it can even look like an improvement.

</details>
