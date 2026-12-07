"""
Lesson 55: a mini framework in numpy, with PyTorch's names and PyTorch's loop

PyTorch cannot run in the browser, so this file builds the smallest thing that
behaves like it: a Tensor that remembers which layer made it, Modules that own
Parameters, a loss with .backward(), and an SGD optimiser. The training loop is,
line for line, the loop you write in PyTorch (same_loop_in_pytorch.py is the
real thing on the same data). What differs: each layer here has a hand-written
backward rule and the "graph" is a simple chain of layers; PyTorch records
every tensor operation and derives the backward pass itself.
"""
import numpy as np
from sklearn.datasets import load_digits

_recording = True          # are we building the backward chain? (see no_grad)

class no_grad:
    """with no_grad(): ... -> forward passes inside do not remember their history."""

    def __enter__(self):
        global _recording
        self.previous, _recording = _recording, False
    def __exit__(self, *exc):
        global _recording
        _recording = self.previous

class Tensor:
    """An array plus a note of what produced it (PyTorch: tensor.grad_fn)."""

    def __init__(self, data, grad_fn=None, parent=None):
        self.data, self.grad_fn, self.parent = np.asarray(data), grad_fn, parent
    def item(self):
        return float(self.data)                 # a plain Python number, no history
    def backward(self):
        """Walk the chain of layers backwards, handing the gradient along."""
        node, grad = self, 1.0
        while node.grad_fn is not None:
            grad = node.grad_fn.backward(grad)
            node = node.parent

class Parameter:
    """An array the optimiser is allowed to change, and a slot for its gradient."""

    def __init__(self, data):
        self.data, self.grad = data, np.zeros_like(data)

class Module:
    """Base class: finds its parameters by looking at its own attributes."""

    training = True

    def __call__(self, x, *extra):
        x = x if isinstance(x, Tensor) else Tensor(x)
        out = self.forward(x.data, *extra)
        return Tensor(out, grad_fn=self if _recording else None, parent=x)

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
        # Shape (n_out, n_in), the way PyTorch stores it; the scale is Lesson 56's topic.
        self.weight = Parameter(rng.normal(0, np.sqrt(2.0 / n_in), (n_out, n_in)))
        self.bias = Parameter(np.zeros(n_out))
    def forward(self, x):
        self.x = x                                   # kept for the backward pass
        return x @ self.weight.data.T + self.bias.data
    def backward(self, grad):
        self.weight.grad += grad.T @ self.x          # += : gradients ACCUMULATE
        self.bias.grad += grad.sum(axis=0)
        return grad @ self.weight.data

class ReLU(Module):
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask
    def backward(self, grad):
        return grad * self.mask

class Dropout(Module):
    """Training: zero a random share p of the values. Evaluation: do nothing."""

    def __init__(self, p, rng):
        self.p, self.rng = p, rng
    def forward(self, x):
        if not self.training:
            self.keep = np.ones_like(x)
        else:
            self.keep = (self.rng.random(x.shape) >= self.p) / (1 - self.p)
        return x * self.keep
    def backward(self, grad):
        return grad * self.keep

class Sequential(Module):
    """Layers called in order. Stored as attributes "0", "1", ... as PyTorch does."""

    def __init__(self, *layers):
        for i, layer in enumerate(layers):
            setattr(self, str(i), layer)

    def __call__(self, x):
        for layer in vars(self).values():
            if isinstance(layer, Module):
                x = layer(x)
        return x

class CrossEntropyLoss(Module):
    """Takes raw scores (logits) and integer labels; returns the mean loss."""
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


# --- Data: the 8x8 digits of Lesson 35, pixel values scaled to 0..1 --------------------
digits = load_digits()
X, y = digits.data / 16.0, digits.target
order = np.random.default_rng(0).permutation(len(X))
X_train, y_train = X[order[:1400]], y[order[:1400]]
X_val, y_val = X[order[1400:]], y[order[1400:]]

def make_model(seed):
    rng = np.random.default_rng(seed)
    return Sequential(Linear(64, 64, rng), ReLU(), Dropout(0.5, rng), Linear(64, 10, rng))

def accuracy(model, X, y):
    with no_grad():                                  # no history needed to measure
        logits = model(X)
    return float((logits.data.argmax(axis=1) == y).mean())

def train(model, epochs=8, lr=0.1, batch_size=32, zero_the_gradients=True, verbose=True):
    loss_fn = CrossEntropyLoss()
    optimiser = SGD(model.parameters(), lr=lr)
    rng = np.random.default_rng(1)
    for epoch in range(1, epochs + 1):
        model.train()                                # dropout ON
        shuffled = rng.permutation(len(X_train))
        running, n_batches = 0.0, 0
        for start in range(0, len(X_train), batch_size):
            batch = shuffled[start:start + batch_size]
            if zero_the_gradients:
                optimiser.zero_grad()                # 1. forget the last batch's gradients
            logits = model(X_train[batch])           # 2. forward pass
            loss = loss_fn(logits, y_train[batch])   # 3. one number: how wrong
            loss.backward()                          # 4. fill every parameter's .grad
            optimiser.step()                         # 5. move every parameter downhill
            running += loss.item()                   # .item(): keep a number, not a Tensor
            n_batches += 1
        model.eval()                                 # dropout OFF for measuring
        if verbose:
            print(f"   epoch {epoch}   mean training loss {running / n_batches:.3f}   "
                  f"validation accuracy {accuracy(model, X_val, y_val):.3f}")
    return running / n_batches                       # mean loss of the final epoch


print("1. What the model owns (the names are the keys of its state dict)")
model = make_model(seed=0)
for name, p in model.named_parameters():
    print(f"   {name:<9} shape {p.data.shape}")
print(f"   total: {sum(p.data.size for p in model.parameters())} numbers to learn")

print("\n2. The canonical loop: zero_grad, forward, loss, backward, step")
train(model)

print("\n3. Mistake: forgetting model.eval() before measuring (dropout still on)")
model.train()
noisy = [accuracy(model, X_val, y_val) for _ in range(3)]
model.eval()
print("   in train mode, three measurements:", "  ".join(f"{a:.3f}" for a in noisy))
print(f"   in eval mode, every time:          {accuracy(model, X_val, y_val):.3f}")

print("\n4. Mistake: forgetting optimiser.zero_grad() (gradients pile up)")
careless = make_model(seed=0)
final_loss = train(careless, zero_the_gradients=False, verbose=False)
print(f"   same model, same data, same 8 epochs: mean training loss {final_loss:.3f}"
      f"   (guessing scores log(10) = {np.log(10):.3f})")
print(f"   validation accuracy without zero_grad: {accuracy(careless, X_val, y_val):.3f}")

print("\n5. Saving and loading: the state dict is all you need to keep")
saved = model.state_dict()                           # PyTorch: torch.save(..., path)
fresh = make_model(seed=123)                         # same shape, different numbers
fresh.eval()
print(f"   fresh model before loading: {accuracy(fresh, X_val, y_val):.3f}")
fresh.load_state_dict(saved)
print(f"   fresh model after loading:  {accuracy(fresh, X_val, y_val):.3f}")

print("\n6. Mistake: a silent broadcast. Labels of shape (5, 1) minus predictions of shape (5,)")
predictions, labels = np.arange(5.0), np.arange(5.0).reshape(5, 1)
print(f"   (labels - predictions).shape = {(labels - predictions).shape}, not (5,):"
      f" mean squared 'error' {((labels - predictions) ** 2).mean():.1f} for a perfect prediction")
