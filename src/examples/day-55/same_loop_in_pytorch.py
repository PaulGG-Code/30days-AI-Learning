"""
Lesson 55 (heavy file): the same model and the same loop, in real PyTorch

This is mini_framework_numpy.py again with the real framework doing the work:
the same digits, the same split, the same 64 -> 64 -> 10 network with dropout,
the same optimiser settings and the same five-line training loop.

It does not run in the browser. Copy it into Colab or run it locally.
Needs: torch, scikit-learn, numpy. A CPU is enough; it takes a few seconds.
The weights start from different random numbers than the numpy version, so
expect similar results, not identical ones.
"""
import os
import tempfile

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)                       # fixes PyTorch's random numbers (Lesson 58)

# --- 1. Tensors: numpy arrays that can live on a GPU and remember their history ---------
array = np.arange(6.0).reshape(2, 3)
shared = torch.from_numpy(array)           # same memory as the numpy array
copied = torch.tensor(array)               # an independent copy
shared[0, 0] = 100.0
print("1. Tensors and arrays")
print(f"   after writing 100 into the shared tensor, array[0, 0] = {array[0, 0]}, "
      f"copied[0, 0] = {copied[0, 0].item()}")
print(f"   default float type: numpy {np.array([1.0]).dtype}, torch {torch.tensor([1.0]).dtype}")

# --- 2. Autograd: Lesson 38's example, c = a * b + a ** 2 ---------------------------------
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)
c = a * b + a ** 2
c.backward()                               # dc/da = b + 2a = 7,  dc/db = a = 2
print("\n2. Autograd")
print(f"   c = {c.item()}, made by {type(c.grad_fn).__name__}; a.grad = {a.grad.item()}, "
      f"b.grad = {b.grad.item()}")
(a * b + a ** 2).backward()                # a second backward WITHOUT zeroing
print(f"   after a second backward without zeroing: a.grad = {a.grad.item()} (7 + 7)")
with torch.no_grad():                      # inside: no history is recorded
    d = a * b
print(f"   computed under no_grad: d.requires_grad = {d.requires_grad}")

# --- 3. Device: where the numbers live ------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n3. Device: {device}")

# --- 4. Data: the same digits and the same split as the numpy file -------------------------
digits = load_digits()
order = np.random.default_rng(0).permutation(len(digits.data))
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)   # float32 inputs
y = torch.tensor(digits.target, dtype=torch.long)           # integer class labels
X_train, y_train = X[order[:1400]], y[order[:1400]]
X_val, y_val = X[order[1400:]].to(device), y[order[1400:]].to(device)


# --- 5. The model: a class that owns its layers and says how data flows through them ---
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


def accuracy(model, X, y):
    with torch.no_grad():                  # no graph, less memory, faster
        logits = model(X)
    return (logits.argmax(dim=1) == y).float().mean().item()


def train(model, epochs=8, lr=0.1, batch_size=32, zero_the_gradients=True, verbose=True):
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.SGD(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size,
                        shuffle=True, generator=torch.Generator().manual_seed(1))
    for epoch in range(1, epochs + 1):
        model.train()                                    # dropout ON
        running, n_batches = 0.0, 0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if zero_the_gradients:
                optimiser.zero_grad()                    # 1. forget the last batch's gradients
            logits = model(inputs)                       # 2. forward pass
            loss = loss_fn(logits, targets)              # 3. one number: how wrong
            loss.backward()                              # 4. fill every parameter's .grad
            optimiser.step()                             # 5. move every parameter downhill
            running += loss.item()                       # .item(): a float, not a tensor
            n_batches += 1
        model.eval()                                     # dropout OFF for measuring
        if verbose:
            print(f"   epoch {epoch}   mean training loss {running / n_batches:.3f}   "
                  f"validation accuracy {accuracy(model, X_val, y_val):.3f}")
    return running / n_batches


print("\n4. What the model owns")
model = DigitNet().to(device)              # move the parameters to the device ONCE
for name, p in model.named_parameters():
    print(f"   {name:<14} shape {tuple(p.shape)}  requires_grad={p.requires_grad}")
print(f"   total: {sum(p.numel() for p in model.parameters())} numbers to learn")

print("\n5. The canonical loop")
train(model)

print("\n6. Mistake: forgetting model.eval() before measuring")
model.train()
noisy = [accuracy(model, X_val, y_val) for _ in range(3)]
model.eval()
print("   in train mode, three measurements:", "  ".join(f"{v:.3f}" for v in noisy))
print(f"   in eval mode, every time:          {accuracy(model, X_val, y_val):.3f}")

print("\n7. Mistake: forgetting optimiser.zero_grad()")
torch.manual_seed(0)
careless = DigitNet().to(device)
final_loss = train(careless, zero_the_gradients=False, verbose=False)
print(f"   mean training loss {final_loss:.3f} (guessing scores log(10) = {np.log(10):.3f}), "
      f"validation accuracy {accuracy(careless, X_val, y_val):.3f}")

print("\n8. Saving and loading the state dict")
path = os.path.join(tempfile.mkdtemp(), "digit_net.pt")
torch.save(model.state_dict(), path)       # a dictionary: name -> tensor
fresh = DigitNet().to(device)              # you must rebuild the SAME architecture
fresh.eval()
print(f"   fresh model before loading: {accuracy(fresh, X_val, y_val):.3f}")
fresh.load_state_dict(torch.load(path, map_location=device))
print(f"   fresh model after loading:  {accuracy(fresh, X_val, y_val):.3f}")
print(f"   keys in the file: {list(model.state_dict().keys())}")

print("\n9. A loss is a tensor with history; .item() is just the number")
model.train()
loss = nn.CrossEntropyLoss()(model(X_val[:32]), y_val[:32])
print(f"   type {type(loss).__name__}, made by {type(loss.grad_fn).__name__}, "
      f".item() gives a {type(loss.item()).__name__}")
