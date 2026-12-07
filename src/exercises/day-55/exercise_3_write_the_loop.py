"""
Lesson 55, Exercise 3: Write the training loop yourself

The lesson's numpy mini framework is included below, unchanged: Tensor,
Module, Linear, ReLU, Dropout, Sequential, CrossEntropyLoss, SGD, no_grad.
It has the same method names as PyTorch. Your job is the part every PyTorch
user writes by hand: the training loop and the evaluation function.

The script runs as it is, but nothing is trained yet, so the accuracy stays
at the level of guessing and (because dropout is never switched off) the
same model gives two different answers when measured twice.
"""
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
    # TODO 1: put the model in training mode (dropout on).
    shuffled = rng.permutation(len(X_train))
    running, n_batches = 0.0, 0
    for start in range(0, len(X_train), batch_size):
        batch = shuffled[start:start + batch_size]
        # TODO 2: the five steps, in order, for X_train[batch] and y_train[batch]:
        #         zero the gradients, forward pass, loss, backward pass, optimiser step.
        # TODO 3: add this batch's loss to `running` as a plain number (.item())
        #         and count the batch in `n_batches`.
        pass
    return running / max(n_batches, 1)

def evaluate(model, X, y):
    """Accuracy with dropout off and no history recorded."""
    # TODO 4: put the model in evaluation mode, and run the forward pass
    #         inside `with no_grad():`.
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
