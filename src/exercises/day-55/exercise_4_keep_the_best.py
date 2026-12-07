"""
Lesson 55, Exercise 4: Keep the best checkpoint, and stop early

Extends exercise 3. The training loop and evaluate() are given (they are the
answer to exercise 3). The learning rate is deliberately large, so validation
accuracy goes up and down from epoch to epoch, and the model you have at the
end is usually not the best one you passed on the way.

Your job: remember the best model with state_dict(), stop when there has been
no new best for PATIENCE epochs, then load the best into a fresh model.

The script runs as it is: it trains for all 40 epochs and keeps nothing.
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
    # TODO 1: if val_accuracy beats best_accuracy, record it, record the epoch,
    #         and keep a snapshot of the parameters with model.state_dict().
    # TODO 2: mark the best epochs in the printed line (add "   <- best so far").
    print(f"epoch {epoch:>2}   mean training loss {mean_loss:.3f}   "
          f"validation accuracy {val_accuracy:.4f}")
    # TODO 3: early stopping. If the best epoch is PATIENCE or more epochs ago,
    #         print a message and break out of the loop.

print(f"\nlast epoch's model:      validation accuracy {evaluate(model, X_val, y_val):.4f}")
# TODO 4: build a fresh model with make_model(seed=999), load best_state into it
#         with load_state_dict, and print its validation accuracy. It should be
#         exactly the best value in the log above.
print("restored best:           not implemented yet")
