"""
Lesson 41 Example 2 (heavy): Training a small GPT end to end with PyTorch

NOT runnable in the browser: it needs PyTorch. Copy it into Google Colab (or run it
on your own computer with `pip install torch`). With the built-in text it trains in
a few minutes on a CPU and faster on a Colab GPU. Make the model bigger once you have
a GPU and more text.

The whole recipe, in the order the lesson describes it:
  1. data and tokenisation      5. optimiser: AdamW
  2. batches of context windows 6. learning-rate warmup + cosine decay, gradient clipping
  3. the model (lesson 40)      7. evaluation on held-out text + checkpoint of the best model
  4. the loss                   8. sampling with temperature and top-k

The built-in text is the small explorer story from lesson 39, so you can compare
with that lesson's models (bigram: validation loss 1.63, 3-character MLP: 0.59).
To train on your own text, put a plain-text file named input.txt next to this script.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Settings (hyperparameters) ---------------------------------------------------
block_size = 32        # context length: how many tokens the model can look back
batch_size = 32        # sequences per training step
n_embd = 64            # size of every token vector (d_model)
n_head = 4             # attention heads per block
n_layer = 2            # number of transformer blocks
dropout = 0.1          # randomly zero 10% of activations during training (regularisation)
max_steps = 1500       # training steps
warmup_steps = 100     # steps of linear learning-rate warmup
max_lr, min_lr = 3e-3, 3e-4
weight_decay = 0.1
grad_clip = 1.0        # largest allowed gradient norm
eval_interval = 150    # evaluate on held-out text every this many steps
eval_batches = 20      # batches averaged for each loss estimate
checkpoint_path = "small_gpt_checkpoint.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

# --- 1. Data and tokenisation -------------------------------------------------------
BUILT_IN_TEXT = """
the explorer walked along the river in the morning. the river was wide and the water was cold. the
apprentice carried the map and the lantern. they followed the path into the forest. the forest was
dark and quiet. the explorer stopped near an old stone bridge. the apprentice looked at the map and
found the mountain. the path to the mountain was long and steep. they crossed the bridge and walked
into the forest. in the evening the explorer made a fire near the river. the apprentice opened the
map and looked at the path. the fire was warm and the night was cold. in the morning they walked
along the path to the mountain. the mountain was tall and the wind was cold. the explorer carried
the lantern and the apprentice carried the water. they stopped near a tall stone and looked at the
river. the river was long and the water was dark. the apprentice found an old boat near the bridge.
the boat was small and the wood was old. they crossed the river in the boat. the explorer looked at
the forest and the mountain. the wind was warm and the morning was quiet. they followed the river to
a small stone bridge. the apprentice made a fire and the explorer opened the map. the night was long
and the fire was small. in the morning the explorer found a path near the water. the path was steep
and the stone was cold. they walked along the path and crossed an old bridge. the apprentice stopped
and looked at the mountain. the mountain was near and the path was long. the explorer and the
apprentice walked into the wind. in the evening they found a small boat near the river. the water
was quiet and the night was warm. the explorer carried the map and the apprentice carried the
lantern. they followed the path to the old stone bridge. the forest was quiet and the river was
dark. the apprentice opened the map near the fire. the explorer looked at the path and the mountain.
in the morning they crossed the river and walked to the mountain. the wind was cold and the path was
steep. the apprentice found a tall stone near the water. they stopped and made a fire. the evening
was warm and the forest was dark. the explorer walked along the river and found the boat. the boat
was old and the water was cold. they followed the river into the forest. the night was quiet and the
fire was warm. in the morning the apprentice carried the lantern to the bridge. the bridge was old
and the stone was dark. the explorer opened the map and found a path into the mountain. they walked
along the water and stopped near the boat. the wind was quiet and the evening was long. the
apprentice looked at the fire and the explorer looked at the night. they crossed the forest and
followed the wind to the river. the boat was near and the water was wide. the explorer made a fire
near a tall stone. the morning was cold and the path was dark. the apprentice walked to the river
and found the lantern. they stopped near the old boat and opened the map.
"""
if os.path.exists("input.txt"):
    with open("input.txt", encoding="utf-8") as f:
        text = f.read()
else:
    text = " ".join(BUILT_IN_TEXT.split())

# Character-level tokeniser: every distinct character is one token.
chars = sorted(set(text))
vocab_size = len(chars)
char_to_id = {c: i for i, c in enumerate(chars)}


def encode(string):
    return [char_to_id[c] for c in string]


def decode(ids):
    return "".join(chars[i] for i in ids)


data = torch.tensor(encode(text), dtype=torch.long)
n_train = int(0.85 * len(data))
train_data, val_data = data[:n_train], data[n_train:]   # the last 15% is held out
print(f"{len(data)} tokens, vocabulary of {vocab_size}, device: {device}")


# --- 2. Batches of context windows ----------------------------------------------------
def get_batch(split):
    """Pick random windows. x is block_size tokens; y is the same window shifted one step left."""
    source = train_data if split == "train" else val_data
    starts = torch.randint(len(source) - block_size, (batch_size,))   # latest start leaves room for y
    x = torch.stack([source[s:s + block_size] for s in starts])
    y = torch.stack([source[s + 1:s + block_size + 1] for s in starts])
    return x.to(device), y.to(device)


# --- 3. The model: a decoder-only transformer (see lesson 40) ---------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(n_embd, 3 * n_embd)   # queries, keys and values in one layer
        self.proj = nn.Linear(n_embd, n_embd)      # mixes the heads back together
        self.drop = nn.Dropout(dropout)
        # The causal mask: a lower-triangular matrix of ones. Not a parameter, so a "buffer".
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape                           # batch, time, channels (n_embd)
        q, k, v = self.qkv(x).split(n_embd, dim=2)
        # (B, T, C) -> (B, n_head, T, head_size): each head gets its own slice
        q = q.view(B, T, n_head, C // n_head).transpose(1, 2)
        k = k.view(B, T, n_head, C // n_head).transpose(1, 2)
        v = v.view(B, T, n_head, C // n_head).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(C // n_head)       # (B, n_head, T, T)
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))  # hide the future
        weights = self.drop(F.softmax(scores, dim=-1))
        out = (weights @ v).transpose(1, 2).contiguous().view(B, T, C)  # join the heads
        return self.drop(self.proj(out))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention()
        self.ln2 = nn.LayerNorm(n_embd)
        self.ff = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # residual connection around attention
        x = x + self.ff(self.ln2(x))     # residual connection around the feed-forward network
        return x


class SmallGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_final = nn.LayerNorm(n_embd)
        self.to_logits = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        # Small random weights, so the first logits are near zero and the first loss near log(vocab_size).
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        positions = torch.arange(T, device=idx.device)
        x = self.drop(self.token_embedding(idx) + self.position_embedding(positions))
        x = self.ln_final(self.blocks(x))
        logits = self.to_logits(x)                                   # (B, T, vocab_size)
        loss = None
        if targets is not None:
            # --- 4. The loss: cross-entropy between every position's logits and its next token
            loss = F.cross_entropy(logits.view(B * T, vocab_size), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """--- 8. Sampling: predict, pick one token, append, repeat."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -block_size:])        # never feed more than block_size tokens
            logits = logits[:, -1, :] / temperature       # only the last position predicts the new token
            if top_k is not None:
                kth_best = torch.topk(logits, top_k).values[:, [-1]]
                logits[logits < kth_best] = float("-inf")  # drop everything below the k-th best
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


model = SmallGPT().to(device)
print(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")

# --- 5. The optimiser: AdamW ------------------------------------------------------------
# Weight decay is applied to the weight matrices only, not to biases or layer-norm gains.
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
optimizer = torch.optim.AdamW(
    [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
    lr=max_lr, betas=(0.9, 0.99),
)


# --- 6. Learning-rate schedule: linear warmup, then cosine decay ----------------------------
def learning_rate_at(step):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


# --- 7. Evaluation on held-out text ------------------------------------------------------------
@torch.no_grad()
def estimate_loss():
    model.eval()                       # switch dropout off while measuring
    result = {}
    for split in ("train", "val"):
        losses = [model(*get_batch(split))[1].item() for _ in range(eval_batches)]
        result[split] = sum(losses) / len(losses)
    model.train()                      # and back on for training
    return result


# --- The training loop ------------------------------------------------------------------------
best_val = float("inf")
for step in range(max_steps + 1):
    if step % eval_interval == 0:
        losses = estimate_loss()
        note = ""
        if losses["val"] < best_val:   # checkpoint: keep the weights with the best validation loss
            best_val = losses["val"]
            torch.save({"model": model.state_dict(), "step": step, "val_loss": best_val}, checkpoint_path)
            note = "  (checkpoint saved)"
        print(f"step {step:>5}: train loss {losses['train']:.3f}, val loss {losses['val']:.3f}, "
              f"lr {learning_rate_at(step):.5f}{note}")

    for group in optimizer.param_groups:           # set this step's learning rate
        group["lr"] = learning_rate_at(step)

    x, y = get_batch("train")
    _, loss = model(x, y)                          # forward pass
    optimizer.zero_grad(set_to_none=True)          # clear old gradients
    loss.backward()                                # backward pass
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)   # gradient clipping
    optimizer.step()                               # update the weights

# --- Reload the best checkpoint and sample from it -----------------------------------------------
checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint["model"])
model.eval()
print(f"\nBest checkpoint: step {checkpoint['step']}, validation loss {checkpoint['val_loss']:.3f}")

prompt = torch.tensor([encode("the ")], dtype=torch.long, device=device)
for temperature, top_k in ((1.0, None), (0.7, 5), (0.2, 5)):
    out = model.generate(prompt.clone(), max_new_tokens=160, temperature=temperature, top_k=top_k)
    print(f"\n--- temperature {temperature}, top_k {top_k} ---")
    print(decode(out[0].tolist()))
