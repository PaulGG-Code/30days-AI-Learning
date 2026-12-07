"""
Lesson 37 Heavy Example: A Small Convolutional Network in PyTorch

The browser example used four hand-made filters that never change. A real CNN
LEARNS its filters by backpropagation. This script trains a small one on the same
8x8 digits, so its numbers can be compared directly with the browser example.

  1. data, reshaped to (batch, channels, height, width)
  2. the model: conv -> ReLU -> pool -> conv -> ReLU -> pool -> flatten -> dense
  3. parameter count, layer by layer
  4. training loop (Adam, mini-batches, cross-entropy)
  5. test accuracy on normal digits and on digits moved one pixel to the right
  6. a look at the filters the first layer learned

This file does NOT run in the browser: it needs PyTorch. Copy it into a Colab
notebook (PyTorch and scikit-learn are already installed there) or run it locally
after `pip install torch scikit-learn matplotlib`. It needs no GPU and no download:
the data ships with scikit-learn and the network is tiny.
"""
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(0)   # same random starting weights and batch order on every run

# --- 1. Data -----------------------------------------------------------------
digits = load_digits()
images = (digits.images / 16.0).astype(np.float32)   # (1797, 8, 8), ink strength 0..1
labels = digits.target.astype(np.int64)              # PyTorch wants 64-bit integer labels

# The same split as the browser example (same random_state), so results are comparable.
train_images, test_images, train_labels, test_labels = train_test_split(
    images, labels, test_size=0.2, random_state=0, stratify=labels)

# PyTorch's convolution layers expect (batch, channels, height, width).
# A greyscale image has one channel, so we insert an axis of length 1.
X_train = torch.from_numpy(train_images).unsqueeze(1)   # (1437, 1, 8, 8)
X_test = torch.from_numpy(test_images).unsqueeze(1)     # (360, 1, 8, 8)
y_train = torch.from_numpy(train_labels)
y_test = torch.from_numpy(test_labels)
print("Training batch shape:", tuple(X_train.shape), "  Test batch shape:", tuple(X_test.shape))

# The DataLoader shuffles the training set and hands it out in mini-batches of 32.
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)

# --- 2. The model ------------------------------------------------------------
# The comment on each line is the shape of ONE image after that layer: (channels, height, width).
model = nn.Sequential(
    nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),   # (16, 8, 8)  16 learned 3x3 filters
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2),                                           # (16, 4, 4)
    nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),  # (32, 4, 4)  each filter is 3x3x16
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2),                                           # (32, 2, 2)
    nn.Flatten(),                                                          # 32 * 2 * 2 = 128 numbers
    nn.Dropout(p=0.25),                                                    # Lesson 36: active only in training mode
    nn.Linear(in_features=32 * 2 * 2, out_features=10),                    # 10 scores, one per digit
)

# --- 3. Parameter count ------------------------------------------------------
print("\nParameters, layer by layer:")
total = 0
for name, parameter in model.named_parameters():
    print(f"  {name:<10} shape {str(tuple(parameter.shape)):<16} {parameter.numel():>6}")
    total += parameter.numel()
print(f"  total: {total}")
# By hand: conv1 = 16 * (3*3*1) + 16 = 160, conv2 = 32 * (3*3*16) + 32 = 4640,
# dense = 128 * 10 + 10 = 1290, so the total should be 6090.

# --- 4. Training -------------------------------------------------------------
loss_fn = nn.CrossEntropyLoss()     # softmax + cross-entropy in one step; it takes the raw scores
optimiser = torch.optim.Adam(model.parameters(), lr=0.003)


def accuracy(X, y):
    """Share of images classified correctly, measured in evaluation mode."""
    model.eval()                    # switches dropout off
    with torch.no_grad():           # no gradients needed when we are only measuring
        predictions = model(X).argmax(dim=1)
    return (predictions == y).float().mean().item()


print("\nTraining:")
for epoch in range(1, 31):
    model.train()                   # switches dropout on
    loss_sum = 0.0
    for batch_images, batch_labels in train_loader:
        optimiser.zero_grad()                       # clear the gradients of the previous batch
        scores = model(batch_images)                # forward pass
        loss = loss_fn(scores, batch_labels)
        loss.backward()                             # backward pass: PyTorch computes every gradient
        optimiser.step()                            # one Adam update
        loss_sum += loss.item() * len(batch_labels)
    if epoch == 1 or epoch % 5 == 0:
        print(f"  epoch {epoch:2d}   training loss {loss_sum / len(y_train):.4f}   "
              f"test accuracy {accuracy(X_test, y_test):.3f}")

# --- 5. Results --------------------------------------------------------------
# The same shift as the browser example: every test image moved one pixel to the right.
X_test_shifted = torch.zeros_like(X_test)
X_test_shifted[:, :, :, 1:] = X_test[:, :, :, :-1]

print(f"\nTest accuracy on normal digits:        {accuracy(X_test, y_test):.3f}")
print(f"Test accuracy on digits moved 1 pixel: {accuracy(X_test_shifted, y_test):.3f}")
print("Compare with the browser example: raw pixels and hand-made filters both scored")
print("0.969 on normal digits, and 0.383 and 0.558 on the shifted ones.")

# --- 6. What did the first layer learn? --------------------------------------
# model[0] is the first Conv2d layer. Its weight has shape (16, 1, 3, 3): 16 filters.
learned_filters = model[0].weight.detach().numpy()[:, 0]     # (16, 3, 3)
fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
for ax, kernel in zip(axes.ravel(), learned_filters):
    ax.imshow(kernel, cmap="coolwarm", vmin=-np.abs(learned_filters).max(), vmax=np.abs(learned_filters).max())
    ax.set_xticks([])
    ax.set_yticks([])
plt.suptitle("The 16 filters learned by the first convolutional layer (red = positive, blue = negative)")
plt.tight_layout()
plt.show()
