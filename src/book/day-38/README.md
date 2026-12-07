
# Lesson 38: Build your own autograd: the engine under every framework

## The Derivation That Does Not Scale

In Lesson 35 our explorer derived a backward pass by hand: seven lines of calculus for a network with one hidden layer. Adding a second hidden layer meant deriving more lines. Lesson 37's convolutions would need their own derivation, dropout another, and every new idea after that another still. Each one is a chance for the silent kind of bug that only a gradient check reveals.

Nobody builds modern models this way. In a framework such as PyTorch you write only the forward pass, call `loss.backward()`, and every gradient appears. Lesson 37's PyTorch example did exactly that. It looks like magic, and today the explorer takes the magic apart, by building a working version of it in about seventy lines of plain Python.

The technique is called **automatic differentiation**, or **autograd** for short. Our engine is deliberately tiny: it works on single numbers, not arrays. It follows the design of micrograd, a well-known teaching engine written by Andrej Karpathy. The ideas are the same ones that run inside the large frameworks.

## The idea: record the computation, then replay it backwards

Look again at how Lesson 35's backward pass was built. Every line of it corresponded to one line of the forward pass, visited in reverse order, and each line used only a simple local fact: how one operation's output changes when its inputs change. The chain rule glued the local facts together.

That is mechanical enough for a computer to do. The plan has two halves.

1. **While computing, take notes.** Every time two numbers are added or multiplied, record which numbers went in and which came out. The notes form a **computation graph**: a diagram with a node for every number and an arrow from each input to the result it helped produce.
2. **To differentiate, walk the notes backwards.** Start at the final result and visit the nodes in reverse order. At each one, apply the local rule for that operation to pass the gradient on to its inputs.

Take `c = a * b + a ** 2`. The graph has five nodes: `a`, `b`, the product `a * b`, the square `a ** 2`, and their sum `c`. Notice that `a` feeds into two different nodes. That detail will matter.

## A number that remembers where it came from

The whole engine is one class. A `Value` wraps a number and stores three more things: its gradient, the Values it was computed from (its **parents**), and a small function that knows how to push gradient back to those parents.

```python
class Value:
    """One number in a computation, plus what is needed to differentiate through it."""

    def __init__(self, data, parents=()):
        self.data = data                  # the number itself
        self.grad = 0.0                   # d(final result) / d(this number), filled in by backward()
        self._parents = parents           # the Values this one was computed from
        self._backward = lambda: None     # how to pass this node's grad on to its parents
```

Python lets a class define what `+` and `*` mean for its objects, through methods named `__add__` and `__mul__`. So `a * b` on two Values can do more than multiply. Here is multiplication:

```python
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))

        def _backward():                  # out = a * b: d(out)/da = b and d(out)/db = a
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out
```

It does three things: computes the product, records the two parents on the result, and attaches a `_backward` function holding the local rule. The rule reads: "whatever gradient arrives at `out`, pass it to `a` multiplied by `b`, and to `b` multiplied by `a`." That is the chain rule for one multiplication, and nothing else.

`.grad` always means the same thing: how much the *final result* changes if this number is nudged. It is the scalar version of Lesson 35's `dz2`, `dW2` and friends.

## Four local rules are enough

Each operation the engine supports needs only its own local rule:

| Operation | Local rule (what each input receives) |
|---|---|
| `out = a + b` | `a` and `b` each receive `out.grad` unchanged |
| `out = a * b` | `a` receives `b * out.grad`; `b` receives `a * out.grad` |
| `out = a ** n` | `a` receives `n * a ** (n - 1) * out.grad` |
| `out = tanh(a)` | `a` receives `(1 - out ** 2) * out.grad` |

Subtraction and negation are built from these (`a - b` is `a + b * -1`), so they need no rules of their own. And that is the key insight of the lesson: **you never differentiate a whole network. You differentiate each small operation once, and the graph composes them for you.** Add a layer, change the loss, restructure the model: as long as it is built from operations the engine knows, the gradients follow with no new derivation.

## The backward pass: order matters

`backward()` has to call every node's `_backward` exactly once, and in the right order: a node may only pass its gradient on after it has *received* all of it, from every node that used it. Listing the nodes so that each comes after all of its parents is called a **topological sort**. Walking that list in reverse guarantees a node is visited only after everything downstream of it.

```python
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
```

The first half is bookkeeping: it explores the graph from the result, and adds a node to `order` only once all its parents have been added. The second half is the entire algorithm of backpropagation: set the gradient of the result to 1, then run the local rules from the end to the beginning. Working backwards from the output like this is known as **reverse-mode** automatic differentiation. One backward sweep yields the gradient of one output with respect to *every* input, which is exactly what training needs: one loss, many parameters.

## Why gradients accumulate, and why you must zero them

Every local rule uses `+=`, never `=`. The reason is the node that feeds into two places. In `y = x * x`, the same `x` is both inputs of the multiplication. Each use contributes to how `y` depends on `x`, and the contributions must be added. The example checks it:

```text
Check 2: a value used twice receives gradient twice (this is why we write +=)
  y = x * x at x = 3: dy/dx = 6.0   (by hand: 2x = 6; with '=' instead of '+=' we would get 3)
```

In a network this happens everywhere: every weight is used once for each training example, and every hidden neuron feeds every neuron in the next layer. Accumulation is what makes the total correct.

The same `+=` has a consequence that catches every beginner. The engine adds to whatever is already in `.grad`. If you run a second backward pass without resetting, the new gradients are piled on top of the old ones:

```text
Check 3: gradients pile up unless they are reset to zero
  after a second backward pass: x.grad = 12.0   (6 + 6: wrong for a training step)
  after x.grad = 0.0 and a third pass: x.grad = 6.0
```

So every training step must begin by setting the gradients of all parameters back to zero. The engine cannot do it for you, because it cannot know whether you wanted to accumulate.

## Is the engine right?

The same two tests as in Lesson 35: derivatives we can work out by hand, and a finite-difference check.

```text
Check 1: c = a * b + a ** 2 with a = 2, b = -3
  c = -2.0, graph of 5 nodes
  dc/da = 1.0   (by hand: b + 2a = -3 + 4 = 1)
  dc/db = 2.0   (by hand: a = 2)

Check 4: autograd vs finite differences for f = (tanh(0.5*w1 - 1.5*w2 + bias) - 1) ** 2
  df/dw1  : autograd -0.07166101   numeric -0.07166101
  df/dw2  : autograd +0.21498304   numeric +0.21498304
  df/dbias: autograd -0.14332203   numeric -0.14332203
```

In Check 1, `a` received gradient along two paths (-3 through the product, +4 through the square) and the engine added them. In Check 4, a neuron with a tanh and a squared error, the engine agrees with the numeric estimate to eight decimal places, and nobody derived anything.

## Training a network with it

Now the payoff. A network is ordinary arithmetic on Values. Make every weight and bias a `Value`, write the forward pass as plain Python, and the graph builds itself. The data is `make_moons`: two interleaved half-circles of points, a small problem that a straight line cannot solve. The network has 2 inputs, 6 tanh hidden neurons and 1 tanh output, 25 parameters in all; the two classes are labelled -1 and +1 and the loss is the mean squared error.

```python
def network(point):
    """Forward pass for ONE 2-D point. Ordinary arithmetic; the graph builds itself."""
    hidden = [(w[0] * point[0] + w[1] * point[1] + bias).tanh() for w, bias in zip(hidden_w, hidden_b)]
    return (sum(w * h for w, h in zip(out_w, hidden)) + out_b).tanh()
```

The training loop is Lesson 35's loop, with the hand-written `backward` function replaced by a single method call:

```python
for step in range(1, 61):
    # Forward: build one graph for the whole training set, ending in a single loss Value.
    loss = sum((network(p) - t) ** 2 for p, t in zip(X_train, y_train)) * (1 / len(X_train))
    for p in parameters:                  # zero the gradients left over from the last step
        p.grad = 0.0
    graph_size = loss.backward()          # backward: one call fills in every parameter's gradient
    for p in parameters:                  # gradient descent, exactly as in Lesson 35
        p.data -= learning_rate * p.grad
```

```text
Training a 2 -> 6 -> 1 network (25 parameters) on 40 points
  step   1   loss 0.8956   train accuracy 0.82
  step  10   loss 0.3333   train accuracy 0.93
  step  20   loss 0.3158   train accuracy 0.93
  step  30   loss 0.2764   train accuracy 0.93
  step  40   loss 0.1944   train accuracy 0.93
  step  50   loss 0.1176   train accuracy 0.97
  step  60   loss 0.0760   train accuracy 1.00
The loss graph had 2468 nodes; one backward() call differentiated all of it.
Accuracy on 210 points the network never saw: 0.957
```

It learns: all 40 training points correct, and 201 of 210 unseen points. (The slow stretch between steps 10 and 40 is a plateau; a different learning rate or one of Lesson 36's optimisers would shorten it.) Notice two things about the graph. It had 2,468 nodes, for a network of 25 parameters and 40 points, because every single multiplication and addition is a node. And it was rebuilt from nothing at every step: the forward pass *is* the recording, so the graph always matches exactly what the code just did.

## How this maps onto PyTorch

Everything in our engine has a direct counterpart in PyTorch, which is why Lesson 37's training loop looked the way it did.

| Our engine | PyTorch |
|---|---|
| `Value(2.0)` | `torch.tensor(2.0, requires_grad=True)` |
| `.data`, `.grad` | `.data`, `.grad` (the same names) |
| `_parents` and `_backward` | `.grad_fn`, the record of the operation that made the tensor |
| `loss.backward()` | `loss.backward()` |
| `p.grad = 0.0` for every parameter | `optimiser.zero_grad()` |
| `p.data -= learning_rate * p.grad` | `optimiser.step()` |

The big difference is the unit of work. Our Values hold one number each; a PyTorch tensor holds a whole array, and each node in its graph is an array operation such as a matrix multiplication, with a local rule like the `a1.T @ dz2` we derived in Lesson 35. One node then does the work of thousands of ours, in fast compiled code, optionally on a graphics processor. The bookkeeping is the same.

The second example file, `autograd_in_pytorch.py`, repeats today's checks and today's network in PyTorch. It does not run in the browser; copy it into Colab. Its second part starts from the same weights and the same data as our engine, so it should print the same losses as above. Its third part is the everyday form, where an optimiser object does the zeroing and the update:

```python
    optimiser.zero_grad()                                   # 1. forget the old gradients
    predictions = model(X_train).squeeze(1)                 #    forward pass: (40, 1) -> (40,)
    loss = loss_fn(predictions, y_train)
    loss.backward()                                         # 2. compute the new gradients
    optimiser.step()                                        # 3. change the parameters
```

You can now say what each of those lines does inside.

## Mistakes and limits

- **Forgetting to zero the gradients.** Nothing crashes; each step silently uses the sum of all past gradients. Exercise 4 shows what that does to today's network.
- **Stepping outside the graph.** If the forward pass uses a raw number where it should use a Value, for example `w.data * x` instead of `w * x`, that operation is not recorded and the weight receives no gradient. It never learns, and there is no error message. The PyTorch equivalents are converting a tensor to a plain number or a numpy array in the middle of a model.
- **Recording what should not be recorded.** The parameter update changes `.data` directly so that it is not added to the graph. PyTorch asks you to say so explicitly with `torch.no_grad()`, which is also used when measuring accuracy.
- **Calling `backward()` on something that is not one number.** The sweep starts from a single result. A loss must be reduced to one value, by a mean or a sum, before it can be differentiated.
- **Memory.** The graph keeps every intermediate value until the backward pass has used it. Long computations therefore need memory in proportion to their length.

And a limit on today's engine itself: it is a teaching tool. Pure Python on single numbers is far too slow for real work; training Lesson 35's digit network this way would mean more than a hundred thousand nodes for every mini-batch of 32 images. Use it to understand, and a framework to build.

## Where this leads

Our explorer has now built, by hand, the three things that sit under every deep-learning model: the network (Lesson 35), the craft of training it (Lesson 36), and the engine that computes its gradients (today). With Lesson 37's convolutions as an example of how a layer can be designed around the structure of its data, nothing in a framework's training loop is a black box any more.

The next lesson turns the same from-scratch approach on language, and builds a model that predicts the next piece of text.

---

*"The explorer wrote down how each small step was taken, and found the way back was already drawn."*

**End of Lesson 38**

---
