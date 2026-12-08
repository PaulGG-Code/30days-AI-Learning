These exercises practise reading and writing the PyTorch training loop: spotting the classic mistakes in someone else's script, reasoning about what a saved model file contains, and then writing the loop and the checkpointing yourself in the lesson's numpy mini framework.

## Exercise 1: Four mistakes in twelve lines

A colleague sends you this PyTorch script and says: "It runs without errors on my GPU machine, but the loss barely moves, the validation accuracy jumps around from one print to the next, and after a few hundred steps the program runs out of memory." Find four mistakes. For each, say which of the reported symptoms it explains, or what else it would cause.

```python
model = DigitNet().to(device)
optimiser = torch.optim.SGD(model.parameters(), lr=0.1)
total_loss = 0
for inputs, targets in loader:
    inputs.to(device)
    targets.to(device)
    logits = model(inputs)
    loss = loss_fn(logits, targets)
    loss.backward()
    optimiser.step()
    total_loss += loss
    print(total_loss / 100, accuracy(model, X_val, y_val))
```

Assume `accuracy` is the function from the lesson's PyTorch file (it uses `torch.no_grad()` but does not change the model's mode), and that `DigitNet` contains dropout.

<details>
<summary>Show answer</summary>

1.  **No `optimiser.zero_grad()`.** Every `backward()` adds to the gradients already stored, so each step uses the sum of all gradients since the start, not the current one. This is the "loss barely moves" symptom: in the lesson it left the model at the level of guessing (training loss 2.342 against `log(10) = 2.303`). Fix: call `optimiser.zero_grad()` at the top of each iteration.

2.  **The model is never put in evaluation mode.** A new module starts in training mode, so dropout is active during `accuracy(...)`. A random half of the hidden units is switched off for each measurement, which is why the validation accuracy "jumps around", and why it reads lower than the model deserves. Fix: `model.eval()` before measuring and `model.train()` before the next training step. `torch.no_grad()` does not do this job: it stops the recording of history, and does not change what dropout does.

3.  **`total_loss += loss` keeps a tensor, not a number.** `loss` carries the whole record of the computation that produced it. Adding it to `total_loss` makes `total_loss` a tensor whose history includes every batch so far, and none of those records can be freed. That is the memory running out. Fix: `total_loss += loss.item()`.

4.  **`inputs.to(device)` throws its result away.** For a tensor, `.to(device)` returns a new tensor and leaves the original where it was, so the batch never moves. On a GPU machine this would normally stop at once with an error about tensors on different devices. The colleague says the script runs, so on their machine `device` must be the CPU (no GPU was found, or it was never selected), and the script will break the day it is run on a real GPU. Fix: `inputs, targets = inputs.to(device), targets.to(device)`. (`model.to(device)` is different: for a module, it moves the parameters in place.)

A smaller point: `total_loss / 100` is not a mean of anything unless exactly 100 batches have been seen. Count the batches and divide by the count.

</details>

## Exercise 2: Reading a checkpoint

You are given a file `digits.pt` and told "it is the trained digit model". You load it with `torch.load` and print the name and shape of each entry:

```text
hidden.weight   (128, 64)
hidden.bias     (128,)
out.weight      (10, 128)
out.bias        (10,)
```

Your own class defines `self.fc1 = nn.Linear(64, 64)` and `self.fc2 = nn.Linear(64, 10)`. (a) What exactly is in the file, and what is not? (b) What happens when you call `load_state_dict` on your model, and what must you change? (c) A friend suggests passing `strict=False` "to make the error go away". Why is that a bad idea here? (d) After you fix everything, the reloaded model scores 85% where the author reported 96%, and the number changes each time you measure. What did you forget?

<details>
<summary>Show answer</summary>

**(a)** The file holds a state dict: a dictionary from parameter names to arrays of numbers. It does not hold the model's code. Nothing in it says that there is a ReLU or a dropout layer between the two linear layers, or in what order the layers are called. You have to know the architecture from somewhere else (the author's code) and rebuild it.

The shapes do tell you something. A linear layer's weight is stored as outputs by inputs. So `hidden` takes 64 inputs and gives 128 outputs, and `out` takes 128 and gives 10: this model has a hidden layer of 128 units, not 64.

**(b)** Loading fails, for two separate reasons. The names do not match: the file has `hidden.*` and `out.*`, and your model expects `fc1.*` and `fc2.*`, because names come from the attribute names in `__init__`. PyTorch reports the missing and the unexpected keys. And the shapes do not match: even with the right names, a `(128, 64)` array cannot be loaded into a `(64, 64)` parameter. The fix is to make your class agree with the file: name the layers `hidden` and `out`, and build them as `nn.Linear(64, 128)` and `nn.Linear(128, 10)`.

**(c)** With `strict=False`, entries whose names do not match are skipped without an error. Here no name matches, so nothing at all would be loaded: the call would succeed and your model would keep its random starting weights. You would then measure about 10% accuracy and wonder why. Silencing a loading error is safe only when you know exactly which entries are meant to be missing.

**(d)** `model.eval()`. A freshly built module is in training mode, so dropout is still switching off units at random: lower accuracy, and a different answer every time. This is the lesson's "three measurements" symptom. Call `model.eval()` after loading, and wrap the measurement in `torch.no_grad()`. If the file was saved on a GPU and you are on a machine without one, you also need `map_location` in `torch.load`.

</details>

## Exercise 3: Write the training loop yourself

Open the "Run it" tab and pick `exercise_3_write_the_loop.py` from the file list. It contains the lesson's numpy mini framework, unchanged, and an empty training loop. As it stands nothing is trained: the accuracy stays near 10%, and the last line prints `False` because the same model gives two different answers when measured twice. Complete the four TODOs: put the model in training mode, write the five steps of the loop, add up the loss with `.item()`, and make `evaluate` use evaluation mode and `no_grad`. You are done when validation accuracy passes 0.93 by epoch 8, the mean training loss falls every epoch, and the last line prints `True`.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

# --- The lesson's mini framework, in compact form (nothing to change here) -------------
_recording = True

class no_grad:
    def __enter__(self):
        global _recording
        self.previous, _recording = _recording, False
    def __exit__(self, *exc):
        global _recording
        _recording = self.previous

class Tensor:
    def __init__(self, data, grad_fn=None, parent=None):
        self.data, self.grad_fn, self.parent = np.asarray(data), grad_fn, parent
    def item(self):
        return float(self.data)
    def backward(self):
        node, grad = self, 1.0
        while node.grad_fn is not None:
            grad = node.grad_fn.backward(grad)
            node = node.parent

class Parameter:
    def __init__(self, data):
        self.data, self.grad = data, np.zeros_like(data)

class Module:
    training = True
    def __call__(self, x, *extra):
        x = x if isinstance(x, Tensor) else Tensor(x)
        return Tensor(self.forward(x.data, *extra), self if _recording else None, x)
    def named_parameters(self, prefix=""):
        for name, value in vars(self).items():
            if isinstance(value, Parameter):
                yield prefix + name, value
            elif isinstance(value, Module):
                yield from value.named_parameters(prefix + name + ".")
    def parameters(self):
        return [p for _, p in self.named_parameters()]
    def modules(self):
        yield self
        for value in vars(self).values():
            if isinstance(value, Module):
                yield from value.modules()
    def train(self, mode=True):
        for m in self.modules():
            m.training = mode
    def eval(self):
        self.train(False)
    def state_dict(self):
        return {name: p.data.copy() for name, p in self.named_parameters()}
    def load_state_dict(self, state):
        for name, p in self.named_parameters():
            p.data = state[name].copy()

class Linear(Module):
    def __init__(self, n_in, n_out, rng):
        self.weight = Parameter(rng.normal(0, np.sqrt(2.0 / n_in), (n_out, n_in)))
        self.bias = Parameter(np.zeros(n_out))
    def forward(self, x):
        self.x = x
        return x @ self.weight.data.T + self.bias.data
    def backward(self, grad):
        self.weight.grad += grad.T @ self.x
        self.bias.grad += grad.sum(axis=0)
        return grad @ self.weight.data

class ReLU(Module):
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask
    def backward(self, grad):
        return grad * self.mask

class Dropout(Module):
    def __init__(self, p, rng):
        self.p, self.rng = p, rng
    def forward(self, x):
        on = self.training
        self.keep = (self.rng.random(x.shape) >= self.p) / (1 - self.p) if on else np.ones_like(x)
        return x * self.keep
    def backward(self, grad):
        return grad * self.keep

class Sequential(Module):
    def __init__(self, *layers):
        for i, layer in enumerate(layers):
            setattr(self, str(i), layer)
    def __call__(self, x):
        for layer in vars(self).values():
            if isinstance(layer, Module):
                x = layer(x)
        return x

class CrossEntropyLoss(Module):
    def forward(self, logits, targets):
        shifted = logits - logits.max(axis=1, keepdims=True)
        self.probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        self.targets = targets
        return -np.log(self.probs[np.arange(len(targets)), targets]).mean()
    def backward(self, grad):
        d = self.probs.copy()
        d[np.arange(len(self.targets)), self.targets] -= 1
        return grad * d / len(self.targets)

class SGD:
    def __init__(self, params, lr):
        self.params, self.lr = params, lr
    def zero_grad(self):
        for p in self.params:
            p.grad = np.zeros_like(p.data)
    def step(self):
        for p in self.params:
            p.data -= self.lr * p.grad

# --- The lesson's data and model ----------------------------------------------------------
digits = load_digits()
X, y = digits.data / 16.0, digits.target
order = np.random.default_rng(0).permutation(len(X))
X_train, y_train = X[order[:1400]], y[order[:1400]]
X_val, y_val = X[order[1400:]], y[order[1400:]]

def make_model(seed):
    rng = np.random.default_rng(seed)
    return Sequential(Linear(64, 64, rng), ReLU(), Dropout(0.5, rng), Linear(64, 10, rng))

# --- Your part ------------------------------------------------------------------------------
def train_one_epoch(model, loss_fn, optimiser, rng, batch_size=32):
    """One pass over the training data. Returns the mean training loss."""
    model.train()                                    # dropout on
    shuffled = rng.permutation(len(X_train))
    running, n_batches = 0.0, 0
    for start in range(0, len(X_train), batch_size):
        batch = shuffled[start:start + batch_size]
        optimiser.zero_grad()                        # 1
        logits = model(X_train[batch])               # 2
        loss = loss_fn(logits, y_train[batch])       # 3
        loss.backward()                              # 4
        optimiser.step()                             # 5
        running += loss.item()
        n_batches += 1
    return running / max(n_batches, 1)

def evaluate(model, X, y):
    """Accuracy with dropout off and no history recorded."""
    model.eval()
    with no_grad():
        logits = model(X)
    return float((logits.data.argmax(axis=1) == y).mean())

model = make_model(seed=0)
loss_fn = CrossEntropyLoss()
optimiser = SGD(model.parameters(), lr=0.1)
rng = np.random.default_rng(1)
print(f"before training: validation accuracy {evaluate(model, X_val, y_val):.3f}")
for epoch in range(1, 9):
    mean_loss = train_one_epoch(model, loss_fn, optimiser, rng)
    print(f"epoch {epoch}   mean training loss {mean_loss:.3f}   "
          f"validation accuracy {evaluate(model, X_val, y_val):.3f}")
again = evaluate(model, X_val, y_val)
print(f"measured twice, same answer: {again == evaluate(model, X_val, y_val)}")
```

Output:

```text
before training: validation accuracy 0.020
epoch 1   mean training loss 2.012   validation accuracy 0.748
epoch 2   mean training loss 1.370   validation accuracy 0.874
epoch 3   mean training loss 1.032   validation accuracy 0.894
epoch 4   mean training loss 0.881   validation accuracy 0.922
epoch 5   mean training loss 0.760   validation accuracy 0.940
epoch 6   mean training loss 0.664   validation accuracy 0.952
epoch 7   mean training loss 0.598   validation accuracy 0.952
epoch 8   mean training loss 0.528   validation accuracy 0.960
measured twice, same answer: True
```

The five steps are in the order the lesson gave. The first epoch's mean loss, 2.012, is a little under `log(10) = 2.303`, the score of a model that knows nothing: the loss started where it should and had already begun to fall, a quick sign that it is wired up correctly. The last line is `True` because `evaluate` switches dropout off, so the model computes the same thing each time. `train_one_epoch` switches it back on at the start of every epoch; forget that and only the first epoch would train with dropout.

</details>

## Exercise 4: Keep the best checkpoint, and stop early

Open the "Run it" tab and pick `exercise_4_keep_the_best.py` from the file list. It extends exercise 3: the loop and `evaluate` are given, and the learning rate is deliberately large (0.5), so validation accuracy goes up and down between epochs. As it stands the script trains for all 40 epochs and keeps only the last model. Complete the TODOs: snapshot the parameters with `state_dict()` whenever validation accuracy reaches a new best, stop when five epochs pass without a new best, then load the best snapshot into a fresh model. You are done when training stops well before epoch 40 and the restored model's accuracy is exactly the best value in the log.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

# --- The lesson's mini framework, in compact form (nothing to change here) -------------
_recording = True

class no_grad:
    def __enter__(self):
        global _recording
        self.previous, _recording = _recording, False
    def __exit__(self, *exc):
        global _recording
        _recording = self.previous

class Tensor:
    def __init__(self, data, grad_fn=None, parent=None):
        self.data, self.grad_fn, self.parent = np.asarray(data), grad_fn, parent
    def item(self):
        return float(self.data)
    def backward(self):
        node, grad = self, 1.0
        while node.grad_fn is not None:
            grad = node.grad_fn.backward(grad)
            node = node.parent

class Parameter:
    def __init__(self, data):
        self.data, self.grad = data, np.zeros_like(data)

class Module:
    training = True
    def __call__(self, x, *extra):
        x = x if isinstance(x, Tensor) else Tensor(x)
        return Tensor(self.forward(x.data, *extra), self if _recording else None, x)
    def named_parameters(self, prefix=""):
        for name, value in vars(self).items():
            if isinstance(value, Parameter):
                yield prefix + name, value
            elif isinstance(value, Module):
                yield from value.named_parameters(prefix + name + ".")
    def parameters(self):
        return [p for _, p in self.named_parameters()]
    def modules(self):
        yield self
        for value in vars(self).values():
            if isinstance(value, Module):
                yield from value.modules()
    def train(self, mode=True):
        for m in self.modules():
            m.training = mode
    def eval(self):
        self.train(False)
    def state_dict(self):
        return {name: p.data.copy() for name, p in self.named_parameters()}
    def load_state_dict(self, state):
        for name, p in self.named_parameters():
            p.data = state[name].copy()

class Linear(Module):
    def __init__(self, n_in, n_out, rng):
        self.weight = Parameter(rng.normal(0, np.sqrt(2.0 / n_in), (n_out, n_in)))
        self.bias = Parameter(np.zeros(n_out))
    def forward(self, x):
        self.x = x
        return x @ self.weight.data.T + self.bias.data
    def backward(self, grad):
        self.weight.grad += grad.T @ self.x
        self.bias.grad += grad.sum(axis=0)
        return grad @ self.weight.data

class ReLU(Module):
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask
    def backward(self, grad):
        return grad * self.mask

class Dropout(Module):
    def __init__(self, p, rng):
        self.p, self.rng = p, rng
    def forward(self, x):
        on = self.training
        self.keep = (self.rng.random(x.shape) >= self.p) / (1 - self.p) if on else np.ones_like(x)
        return x * self.keep
    def backward(self, grad):
        return grad * self.keep

class Sequential(Module):
    def __init__(self, *layers):
        for i, layer in enumerate(layers):
            setattr(self, str(i), layer)
    def __call__(self, x):
        for layer in vars(self).values():
            if isinstance(layer, Module):
                x = layer(x)
        return x

class CrossEntropyLoss(Module):
    def forward(self, logits, targets):
        shifted = logits - logits.max(axis=1, keepdims=True)
        self.probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        self.targets = targets
        return -np.log(self.probs[np.arange(len(targets)), targets]).mean()
    def backward(self, grad):
        d = self.probs.copy()
        d[np.arange(len(self.targets)), self.targets] -= 1
        return grad * d / len(self.targets)

class SGD:
    def __init__(self, params, lr):
        self.params, self.lr = params, lr
    def zero_grad(self):
        for p in self.params:
            p.grad = np.zeros_like(p.data)
    def step(self):
        for p in self.params:
            p.data -= self.lr * p.grad

# --- The lesson's data and model ----------------------------------------------------------
digits = load_digits()
X, y = digits.data / 16.0, digits.target
order = np.random.default_rng(0).permutation(len(X))
X_train, y_train = X[order[:1400]], y[order[:1400]]
X_val, y_val = X[order[1400:]], y[order[1400:]]

def make_model(seed):
    rng = np.random.default_rng(seed)
    return Sequential(Linear(64, 64, rng), ReLU(), Dropout(0.5, rng), Linear(64, 10, rng))

def train_one_epoch(model, loss_fn, optimiser, rng, batch_size=32):
    model.train()
    shuffled = rng.permutation(len(X_train))
    running, n_batches = 0.0, 0
    for start in range(0, len(X_train), batch_size):
        batch = shuffled[start:start + batch_size]
        optimiser.zero_grad()
        loss = loss_fn(model(X_train[batch]), y_train[batch])
        loss.backward()
        optimiser.step()
        running += loss.item()
        n_batches += 1
    return running / n_batches

def evaluate(model, X, y):
    model.eval()
    with no_grad():
        logits = model(X)
    return float((logits.data.argmax(axis=1) == y).mean())

# --- Your part ------------------------------------------------------------------------------
model = make_model(seed=0)
loss_fn = CrossEntropyLoss()
optimiser = SGD(model.parameters(), lr=0.5)      # deliberately large: a bumpy ride
rng = np.random.default_rng(1)
PATIENCE = 5                                     # epochs to wait for a new best

best_accuracy, best_epoch, best_state = -1.0, 0, None
for epoch in range(1, 41):
    mean_loss = train_one_epoch(model, loss_fn, optimiser, rng)
    val_accuracy = evaluate(model, X_val, y_val)
    is_best = val_accuracy > best_accuracy
    if is_best:
        best_accuracy, best_epoch = val_accuracy, epoch
        best_state = model.state_dict()          # a COPY of every parameter, right now
    print(f"epoch {epoch:>2}   mean training loss {mean_loss:.3f}   "
          f"validation accuracy {val_accuracy:.4f}{'   <- best so far' if is_best else ''}")
    if epoch - best_epoch >= PATIENCE:
        print(f"no new best for {PATIENCE} epochs: stopping")
        break

print(f"\nlast epoch's model:      validation accuracy {evaluate(model, X_val, y_val):.4f}")
restored = make_model(seed=999)                  # same architecture, fresh random numbers
restored.load_state_dict(best_state)
print(f"restored best (epoch {best_epoch}): validation accuracy {evaluate(restored, X_val, y_val):.4f}")
```

Output:

```text
epoch  1   mean training loss 1.410   validation accuracy 0.8992   <- best so far
epoch  2   mean training loss 0.669   validation accuracy 0.9320   <- best so far
epoch  3   mean training loss 0.510   validation accuracy 0.9572   <- best so far
epoch  4   mean training loss 0.456   validation accuracy 0.9773   <- best so far
epoch  5   mean training loss 0.375   validation accuracy 0.9647
epoch  6   mean training loss 0.333   validation accuracy 0.9773
epoch  7   mean training loss 0.295   validation accuracy 0.9723
epoch  8   mean training loss 0.278   validation accuracy 0.9748
epoch  9   mean training loss 0.275   validation accuracy 0.9924   <- best so far
epoch 10   mean training loss 0.233   validation accuracy 0.9874
epoch 11   mean training loss 0.207   validation accuracy 0.9748
epoch 12   mean training loss 0.229   validation accuracy 0.9824
epoch 13   mean training loss 0.229   validation accuracy 0.9798
epoch 14   mean training loss 0.198   validation accuracy 0.9849
no new best for 5 epochs: stopping

last epoch's model:      validation accuracy 0.9849
restored best (epoch 9): validation accuracy 0.9924
```

The best model appeared at epoch 9 and the model at the stopping point was slightly worse, so restoring the snapshot gains something for free. Two cautions for real PyTorch. First, `model.state_dict()` there returns references to the live parameters, not copies, so a snapshot kept in memory keeps changing as training goes on; take a real copy with `copy.deepcopy(model.state_dict())`, or save it to a file. (Our numpy `state_dict` copies, which is why the line above is enough.) Second, the best validation score is flattering: it is the highest of fourteen noisy measurements, on only 397 examples, chosen because it was highest. Lesson 58 measures how large that effect can be. Report a final number from data that played no part in choosing.

</details>
