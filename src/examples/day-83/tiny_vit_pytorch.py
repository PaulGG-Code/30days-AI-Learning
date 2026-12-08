"""
Lesson 83 Example 2 (heavy: needs PyTorch): a small but complete vision transformer

The numpy example had one attention layer and averaged the patches. This file has
the parts a published vision transformer has, at toy size, on the same 8x8 digits:

  - a patch embedding (one linear layer on each flattened 2x2 patch)
  - a learned [class] token put in front of the 16 patch tokens
  - learned position embeddings for all 17 positions
  - two pre-norm transformer blocks (lesson 63) with 4 attention heads, NO causal mask
  - a final normalisation, and a linear classifier that reads the [class] token

It then trains the same network without its position embeddings, and a small
convolutional network (lesson 37) for comparison. Runs on a CPU in a minute or two.
Copy it into Colab or run it locally:  python tiny_vit_pytorch.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits

torch.manual_seed(0)
PATCH, WIDTH, HEADS, BLOCKS = 2, 64, 4, 2

# --- Data: the same split as the numpy example -------------------------------------------
digits = load_digits()
images = torch.tensor(digits.images / 16.0, dtype=torch.float32)      # (1797, 8, 8)
labels = torch.tensor(digits.target)
order = torch.randperm(len(images), generator=torch.Generator().manual_seed(0))
train_idx, test_idx = order[:1400], order[1400:]


def patchify(imgs, patch=PATCH):
    """(batch, 8, 8) -> (batch, 16, 4): the same cut as the numpy example."""
    batch, height, width = imgs.shape
    grid = imgs.reshape(batch, height // patch, patch, width // patch, patch)
    return grid.permute(0, 1, 3, 2, 4).reshape(batch, -1, patch * patch)


class Block(nn.Module):
    """One pre-norm transformer block: attention, then a feed-forward layer, each with a residual."""

    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.attention = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.feed_forward = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))

    def forward(self, x):
        normed = self.norm1(x)
        x = x + self.attention(normed, normed, normed, need_weights=False)[0]   # no mask: all see all
        return x + self.feed_forward(self.norm2(x))


class TinyViT(nn.Module):
    def __init__(self, use_positions=True):
        super().__init__()
        n_patches = (8 // PATCH) ** 2
        self.embed = nn.Linear(PATCH * PATCH, WIDTH)                     # the patch embedding
        self.class_token = nn.Parameter(torch.zeros(1, 1, WIDTH))        # one extra learned vector
        self.positions = nn.Parameter(torch.randn(1, n_patches + 1, WIDTH) * 0.02)
        self.use_positions = use_positions
        self.blocks = nn.Sequential(*[Block() for _ in range(BLOCKS)])
        self.norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, 10)

    def forward(self, imgs):
        tokens = self.embed(patchify(imgs))                              # (batch, 16, WIDTH)
        cls = self.class_token.expand(len(imgs), -1, -1)
        x = torch.cat([cls, tokens], dim=1)                              # (batch, 17, WIDTH)
        if self.use_positions:
            x = x + self.positions
        x = self.norm(self.blocks(x))
        return self.head(x[:, 0])                                        # classify from the [class] token


class SmallCNN(nn.Module):
    """Two convolution layers and a classifier, for comparison (lesson 37)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.head = nn.Linear(32 * 2 * 2, 10)

    def forward(self, imgs):
        x = F.max_pool2d(F.relu(self.conv1(imgs[:, None])), 2)           # (batch, 16, 4, 4)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)                       # (batch, 32, 2, 2)
        return self.head(x.flatten(1))


def train_and_test(model, epochs=30, seed=0):
    torch.manual_seed(seed)
    optimiser = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    steps_per_epoch = len(train_idx) // 64
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=2e-3, total_steps=epochs * steps_per_epoch)
    for epoch in range(epochs):
        model.train()
        shuffled = train_idx[torch.randperm(len(train_idx))]
        for i in range(steps_per_epoch):
            rows = shuffled[i * 64:(i + 1) * 64]
            loss = F.cross_entropy(model(images[rows]), labels[rows])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    model.eval()
    with torch.no_grad():
        return (model(images[test_idx]).argmax(dim=1) == labels[test_idx]).float().mean().item()


def count(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    print(f"patches: {tuple(images[:1].shape)} -> {tuple(patchify(images[:1]).shape)}")
    for name, make in (("vision transformer", lambda: TinyViT()),
                       ("vision transformer, no position embeddings", lambda: TinyViT(use_positions=False)),
                       ("small convolutional network", SmallCNN)):
        scores = []
        for seed in range(3):                                            # three seeds: one run proves little
            torch.manual_seed(seed)
            model = make()
            scores.append(train_and_test(model, seed=seed))
        print(f"{name:<45} {count(model):>7} parameters   test accuracy "
              f"{sum(scores) / 3:.3f}  (runs: {', '.join(f'{s:.3f}' for s in scores)})")
