
# Lesson 55: PyTorch in earnest: tensors, modules and the training loop

## From hand tools to the workshop

So far our explorer has made every tool by hand: a network in numpy (Lesson 35), optimisers (Lesson 36), an autograd engine (Lesson 38), a transformer's forward pass (Lesson 40). Lessons 37 and 41 borrowed PyTorch to get a job done, without stopping to ask what each line was for. Today the explorer walks into the workshop where the same tools hang on the wall, machine-made, and learns the name on each handle.

**PyTorch** is a Python library for building and training neural networks. This lesson contains almost no new ideas. Its claim is that you already know everything in PyTorch's core, under other names, and that learning the framework is mostly a matter of matching names to things you built.

The browser cannot run PyTorch. So the lesson has two files that do the same job on the same data (the 8 by 8 handwritten digits of Lesson 35). `mini_framework_numpy.py` runs here: it is a small numpy imitation with PyTorch's method names and PyTorch's loop. `same_loop_in_pytorch.py` is the real thing, to copy into Colab. Read them side by side.

## What you built, and what PyTorch calls it

| You built | In PyTorch |
|---|---|
| numpy arrays of weights and activations (Lesson 35) | `torch.Tensor` |
| `Value` objects that remember their parents (Lesson 38) | tensors with `requires_grad=True`; the record is `.grad_fn` |
| the hand-derived backward pass (Lesson 35) | `loss.backward()` |
| a dictionary of weight arrays | an `nn.Module` and its `parameters()` |
| `W -= learning_rate * dW`, momentum, Adam (Lesson 36) | `torch.optim.SGD`, `torch.optim.Adam`, and others |
| the mini-batch loop | the same loop, in five fixed steps |
| saving weights with numpy | `model.state_dict()` and `torch.save` |

## Tensors: arrays with two extra abilities

A **tensor** is PyTorch's array. Indexing, slicing, broadcasting, `@` for matrix multiplication and `.shape` all work as they do in numpy. A tensor adds two things an array does not have. It can live on a **device** other than the computer's ordinary memory, usually a graphics processor (GPU). And it can remember how it was computed, so that gradients can be worked out later.

Three practical differences catch people in their first week.

*   **The default number type.** numpy makes 64-bit floats unless told otherwise; PyTorch makes 32-bit floats, which are half the size and what neural networks are trained in. The heavy file prints `numpy float64, torch torch.float32`. Data loaded through numpy therefore often arrives as `float64` and must be converted, or PyTorch will complain that two types do not match.
*   **Sharing memory.** `torch.from_numpy(array)` does not copy: the tensor and the array are two views of the same numbers. The heavy file writes 100 into the tensor and the numpy array changes too. `torch.tensor(array)` makes an independent copy.
*   **Labels are integers.** The cross-entropy loss expects class labels as whole numbers (`torch.long`), not floats and not one-hot rows.

## Autograd: your Lesson 38 engine, working on arrays

Lesson 38's engine wrapped each number in a `Value` that stored its parents and a small backward function. A tensor created with `requires_grad=True` does the same, with a whole array in each node. Every operation on it produces a new tensor whose `.grad_fn` records the operation that made it. Calling `.backward()` on a final single number walks those records in reverse and fills in `.grad` on every tensor that asked for it.

Lesson 38 used `c = a * b + a ** 2` as its first example. The heavy file repeats it with `a = 2` and `b = 3`. It reports `c = 10.0`, made by an operation PyTorch calls `AddBackward0`, with `a.grad = 7.0` (which is `b + 2a`) and `b.grad = 2.0`. Then it runs the same computation and calls `backward()` a second time without clearing anything, and `a.grad` becomes 14.0. Gradients **accumulate**, for the reason Lesson 38 gave: a value used in two places must add up the gradient from both. The price is that you must clear them yourself before each new step.

The numpy mini framework keeps the same shape in a simpler form. Its `Tensor` remembers the one layer that produced it, and `backward()` walks that chain:

```python
    def backward(self):
        """Walk the chain of layers backwards, handing the gradient along."""
        node, grad = self, 1.0
        while node.grad_fn is not None:
            grad = node.grad_fn.backward(grad)
            node = node.parent
```

This is where the toy differs most from the real framework. Each of our layers carries a backward rule written by hand, and the record is a straight chain. PyTorch records every individual tensor operation, in any arrangement, and derives the backward pass itself. You never write one.

## Modules and parameters

A **parameter** is a tensor the optimiser is allowed to change. A **module** (`nn.Module`) is an object that owns parameters and other modules, and defines `forward`, the computation from input to output. A single layer is a module. So is a whole network: modules nest.

The useful trick is how a module finds what it owns. It looks at its own attributes. Our numpy version does it in a few lines:

```python
    def named_parameters(self, prefix=""):
        for name, value in vars(self).items():
            if isinstance(value, Parameter):
                yield prefix + name, value
            elif isinstance(value, Module):
                yield from value.named_parameters(prefix + name + ".")
```

In PyTorch, assigning a layer to `self` inside `__init__` registers it in the same spirit:

```python
class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()                 # must come first: sets up parameter tracking
        self.hidden = nn.Linear(64, 64)    # assigning a layer to self registers it
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(64, 10)

    def forward(self, x):
        x = torch.relu(self.hidden(x))
        x = self.drop(x)
        return self.out(x)                 # logits; the loss applies softmax itself
```

Two consequences follow. Layers kept in a plain Python list are invisible to `parameters()`, so the optimiser never updates them and nothing warns you; PyTorch provides `nn.ModuleList` for that case. And every parameter gets a dotted name built from the attribute names:

```text
1. What the model owns (the names are the keys of its state dict)
   0.weight  shape (64, 64)
   0.bias    shape (64,)
   3.weight  shape (10, 64)
   3.bias    shape (10,)
   total: 4810 numbers to learn
```

The numpy model is a `Sequential` (layers called in order, named "0", "1", ...), so its names are numbers; layers 1 and 2 are the ReLU and the dropout, which have nothing to learn. The PyTorch class above reports `hidden.weight`, `hidden.bias`, `out.weight`, `out.bias`, with the same shapes and the same total of 4,810. Note `(10, 64)`: PyTorch stores a linear layer's weights as outputs by inputs.

**Dropout** is in the model on purpose. As Lesson 36 explained, it sets a random share of the activations to zero during training, here half of them. It makes the model behave differently in training and in use, which matters shortly.

## The canonical loop

Every PyTorch training script, from this one to the largest, has the same five lines at its centre. Here they are in the numpy mini framework:

```python
            if zero_the_gradients:
                optimiser.zero_grad()                # 1. forget the last batch's gradients
            logits = model(X_train[batch])           # 2. forward pass
            loss = loss_fn(logits, y_train[batch])   # 3. one number: how wrong
            loss.backward()                          # 4. fill every parameter's .grad
            optimiser.step()                         # 5. move every parameter downhill
            running += loss.item()                   # .item(): keep a number, not a Tensor
```

And here in real PyTorch:

```python
            if zero_the_gradients:
                optimiser.zero_grad()                    # 1. forget the last batch's gradients
            logits = model(inputs)                       # 2. forward pass
            loss = loss_fn(logits, targets)              # 3. one number: how wrong
            loss.backward()                              # 4. fill every parameter's .grad
            optimiser.step()                             # 5. move every parameter downhill
            running += loss.item()                       # .item(): a float, not a tensor
```

They are the same lines. (The `if` is there only so the file can demonstrate a mistake later; a real loop calls `zero_grad()` unconditionally.) **Logits** are the raw scores before softmax, as in Lesson 35; `nn.CrossEntropyLoss` takes logits and applies the softmax itself, so the model must not. The **optimiser** was handed `model.parameters()` when it was created, which is how `step()` knows what to change. Run on the digits:

```text
2. The canonical loop: zero_grad, forward, loss, backward, step
   epoch 1   mean training loss 2.012   validation accuracy 0.748
   epoch 2   mean training loss 1.370   validation accuracy 0.874
   epoch 3   mean training loss 1.032   validation accuracy 0.894
   epoch 4   mean training loss 0.881   validation accuracy 0.922
   epoch 5   mean training loss 0.760   validation accuracy 0.940
   epoch 6   mean training loss 0.664   validation accuracy 0.952
   epoch 7   mean training loss 0.598   validation accuracy 0.952
   epoch 8   mean training loss 0.528   validation accuracy 0.960
```

The training loss looks high next to 96% accuracy because it is measured with half the hidden units switched off.

## Train mode, eval mode and no_grad

Two switches surround evaluation. They are often confused and they do different jobs.

`model.train()` and `model.eval()` set a flag on every module that says which behaviour to use. Dropout drops in training mode and does nothing in evaluation mode. (Batch normalisation, a layer used in many image networks, also behaves differently in the two modes.) The flag changes what the model computes.

`torch.no_grad()` tells autograd to stop recording. Inside it, tensors keep no history, which saves memory and time. It changes nothing about what the model computes. In the numpy file it is one global flag:

```python
def accuracy(model, X, y):
    with no_grad():                                  # no history needed to measure
        logits = model(X)
    return float((logits.data.argmax(axis=1) == y).mean())
```

You need both when measuring: `eval()` so the answer is right, `no_grad()` so it is cheap. Forgetting the first is the costly one:

```text
3. Mistake: forgetting model.eval() before measuring (dropout still on)
   in train mode, three measurements: 0.831  0.851  0.849
   in eval mode, every time:          0.960
```

The same trained model scores more than ten points lower, and gives a different answer each time it is asked. And after evaluating, the loop must call `model.train()` again before the next epoch, or dropout stays off for the rest of training.

## Devices, saving and loading

A tensor lives on one device, and an operation needs all its inputs on the same one. The standard pattern is to choose a device once, move the model to it once with `model.to(device)`, and move each batch as it is used. Mix devices and PyTorch stops with an error saying it expected all tensors on the same device. One detail: `tensor.to(device)` returns a new tensor and leaves the original where it was, so you must write `x = x.to(device)`.

To keep a trained model you save its **state dict**: a dictionary from each parameter's name to its values (plus a few non-learned values that some layers keep). It holds numbers, not code. To load it you first build the same architecture, then pour the numbers in:

```python
saved = model.state_dict()                           # PyTorch: torch.save(..., path)
fresh = make_model(seed=123)                         # same shape, different numbers
fresh.eval()
print(f"   fresh model before loading: {accuracy(fresh, X_val, y_val):.3f}")
fresh.load_state_dict(saved)
```

```text
5. Saving and loading: the state dict is all you need to keep
   fresh model before loading: 0.131
   fresh model after loading:  0.960
```

In PyTorch the two halves are `torch.save(model.state_dict(), path)` and `model.load_state_dict(torch.load(path, map_location=device))`. The `map_location` argument matters when a model saved on a GPU is loaded on a machine without one. To resume training, and not only to use the model, also save the optimiser's state dict and the step number: optimisers such as Adam keep running averages that are part of where training had got to.

## The same model in real PyTorch

One run of `same_loop_in_pytorch.py` on a CPU, next to the browser file. The data, split, architecture and settings are the same; the starting weights and the shuffling are not, so the numbers should be close, not equal.

| | numpy mini framework | real PyTorch |
|---|---|---|
| Numbers to learn | 4,810 | 4,810 |
| Validation accuracy after epoch 1 | 0.748 | 0.723 |
| Validation accuracy after epoch 8 | 0.960 | 0.952 |
| Measured without `eval()`, three times | 0.831, 0.851, 0.849 | 0.866, 0.854, 0.872 |
| Trained without `zero_grad()`: final training loss | 2.342 | 2.642 |
| Trained without `zero_grad()`: validation accuracy | 0.169 | 0.239 |
| Fresh model after loading the state dict | 0.960 | 0.952 |

Both behave the same way, and both fail the same way.

## Common mistakes, and how to know it is working

**Forgetting `zero_grad()`.** Each step then uses the sum of every gradient computed so far, not the current one. No error is raised:

```text
4. Mistake: forgetting optimiser.zero_grad() (gradients pile up)
   same model, same data, same 8 epochs: mean training loss 2.342   (guessing scores log(10) = 2.303)
   validation accuracy without zero_grad: 0.169
```

The model ends no better than guessing among ten digits.

**Forgetting `model.eval()`**, shown above, or forgetting to switch back to `model.train()`.

**Shape and broadcast bugs.** Broadcasting stretches arrays of different shapes to fit, and will do so when you did not mean it:

```text
6. Mistake: a silent broadcast. Labels of shape (5, 1) minus predictions of shape (5,)
   (labels - predictions).shape = (5, 5), not (5,): mean squared 'error' 4.0 for a perfect prediction
```

Five predictions, each exactly right, and a loss of 4. The loss is still a single number, so training runs and learns the wrong thing. Print `.shape` at every stage of a new model, once.

**Tensors on the wrong device.** This one at least fails loudly. The quiet version is forgetting to assign the result of `.to(device)`.

**Keeping loss tensors.** `loss` is a tensor attached to the whole record of how it was computed. Writing `total += loss` or `history.append(loss)` keeps every one of those records alive, and memory grows until the program dies. Comparing `loss < best` gives a tensor, not a `True`. Use `loss.item()`, a plain Python number, for anything except `backward()`.

You know the loop is working when the loss at the start is near `log(number_of_classes)`, here `log(10) = 2.303`; when it falls steadily; when evaluation gives the same answer twice; and when a reloaded model scores exactly what the saved one did. Lesson 57 turns these checks into a full debugging procedure.

## What the toy leaves out, and when not to reach for PyTorch

Our mini framework is about 150 lines and can only differentiate a chain of the five layers it knows. PyTorch differentiates arbitrary code built from tensor operations, runs it in compiled routines on CPUs and GPUs, and ships a large library of layers, losses and optimisers. A training script at a large lab adds much around the same five lines: data loading in parallel worker processes, lower-precision arithmetic for speed, one model spread over many GPUs and machines, regular checkpoints, and logging. The five lines stay.

PyTorch is the wrong tool when a network is the wrong model. For a small table of numbers, a gradient-boosted tree or a linear model from scikit-learn usually trains faster, needs less tuning and often scores higher. And when you are learning a new idea, a few lines of numpy that you fully understand can still teach more than a framework call. That is why most of this course's examples will stay in numpy, with PyTorch beside them.

## Where this leads

Our explorer can now read any PyTorch training script and say what each line does, and which numpy code it replaces. But today's network had one hidden layer. Stack thirty and the loop runs without complaint while nothing is learned. Lesson 56 measures why: what happens to activations and gradients on the way through a deep network, and how initialisation, normalisation and residual connections keep them alive.

---

*"A well-made tool does nothing you could not do by hand; it lets you do it a million times without dropping it."*

**End of Lesson 55**

---
