"""
Lesson 68 (heavy example): the same training loop in PyTorch

This file needs PyTorch, so it cannot run in the browser. Copy it into Colab or
run it on your own computer (CPU is enough: about a minute).

It trains a very small GPT on synthetic text with the full loop of the lesson:
mixed precision, gradient accumulation, clipping by global norm, AdamW with
decay on the matrices only, warmup and cosine decay, evaluation that does not
disturb training, and a checkpoint that resumes exactly.

Mixed precision here:
  * on a GPU: 16-bit floats, with a GradScaler that scales the loss (lesson 67);
  * on a CPU: bfloat16, which has the range of 32-bit floats and needs no scaling.
"""
import io
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"
amp_dtype = torch.float16 if device == "cuda" else torch.bfloat16
use_scaler = device == "cuda"                    # loss scaling is for float16 only

# --- Data: synthetic sentences, characters as tokens ---------------------------------
random.seed(0)
SUBJECTS = ["the explorer", "the guide", "a traveller", "the old mapmaker"]
VERBS = ["crossed", "followed", "mapped", "left", "found"]
OBJECTS = ["the river", "the high pass", "a quiet valley", "the ridge", "the long road"]
ENDINGS = ["at dawn", "before the rain", "in the morning", "without a word", "by night"]
text = " ".join(f"{random.choice(SUBJECTS)} {random.choice(VERBS)} {random.choice(OBJECTS)} "
                f"{random.choice(ENDINGS)}." for _ in range(400))
chars = sorted(set(text))
data = torch.tensor([chars.index(c) for c in text])
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
VOCAB, CONTEXT, WIDTH, HEADS, LAYERS = len(chars), 32, 64, 4, 2


# --- Model: a small GPT (lesson 41), in compact form ---------------------------------
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.qkv, self.proj = nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(WIDTH, WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, HEADS, C // HEADS).permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)      # masked attention
        x = x + self.drop(self.proj(att.transpose(1, 2).reshape(B, T, C)))
        return x + self.drop(self.mlp(self.norm2(x)))


class SmallGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(VOCAB, WIDTH), nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.Sequential(*[Block() for _ in range(LAYERS)])
        self.norm, self.head = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, VOCAB)

    def forward(self, x, y):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        logits = self.head(self.norm(self.blocks(h)))
        return F.cross_entropy(logits.float().view(-1, VOCAB), y.view(-1))  # the loss in 32 bits


# --- The parts of the loop ----------------------------------------------------------
TOTAL_STEPS, WARMUP, MAX_LR, MIN_LR = 300, 30, 3e-3, 3e-4
MICRO_BATCH, ACCUMULATE, MAX_NORM = 16, 4, 1.0


def learning_rate_at(step):
    if step < WARMUP:
        return MAX_LR * (step + 1) / WARMUP
    progress = (step - WARMUP) / (TOTAL_STEPS - WARMUP)
    return MIN_LR + 0.5 * (MAX_LR - MIN_LR) * (1 + math.cos(math.pi * progress))


def new_run(seed=1):
    torch.manual_seed(seed)                      # weights and dropout use the global generator
    model = SmallGPT().to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=MAX_LR, betas=(0.9, 0.99))
    return {"model": model, "optimizer": optimizer, "step": 0,
            "scaler": torch.amp.GradScaler(device, enabled=use_scaler),
            "data_rng": torch.Generator().manual_seed(seed + 100)}   # decides the data order


def get_batch(source, generator):
    starts = torch.randint(len(source) - CONTEXT - 1, (MICRO_BATCH,), generator=generator)
    x = torch.stack([source[s:s + CONTEXT] for s in starts])
    y = torch.stack([source[s + 1:s + CONTEXT + 1] for s in starts])
    return x.to(device), y.to(device)


val_rng = torch.Generator().manual_seed(999)     # evaluation has its OWN random stream
val_batches = [get_batch(val_data, val_rng) for _ in range(8)]       # and fixed batches


@torch.no_grad()                                 # no gradients: nothing to disturb
def evaluate(model):
    model.eval()                                 # dropout off
    with torch.autocast(device_type=device, dtype=amp_dtype):
        loss = sum(model(x, y).item() for x, y in val_batches) / len(val_batches)
    model.train()                                # dropout back on
    return loss


def train(run, until_step, eval_every=None):
    model, optimizer, scaler = run["model"], run["optimizer"], run["scaler"]
    while run["step"] < until_step:
        for group in optimizer.param_groups:     # the schedule
            group["lr"] = learning_rate_at(run["step"])
        train_loss = 0.0
        for _ in range(ACCUMULATE):              # gradient accumulation
            x, y = get_batch(train_data, run["data_rng"])
            with torch.autocast(device_type=device, dtype=amp_dtype):    # low-precision forward
                loss = model(x, y) / ACCUMULATE  # average, do not sum
            scaler.scale(loss).backward()        # .backward() ADDS to the stored gradients
            train_loss += loss.item()
        scaler.unscale_(optimizer)               # undo the loss scale before measuring the norm
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM)
        scaler.step(optimizer)                   # the AdamW update, on the 32-bit weights
        scaler.update()
        optimizer.zero_grad(set_to_none=True)    # only now are the gradients cleared
        run["step"] += 1
        if eval_every and run["step"] % eval_every == 0:
            print(f"step {run['step']:>3}  lr {learning_rate_at(run['step'] - 1):.5f}  "
                  f"train {train_loss:.3f}  val {evaluate(model):.3f}  gradient norm {norm:.2f}")
    return run


def save_checkpoint(run):
    """Everything needed to continue as if nothing had happened."""
    buffer = io.BytesIO()                        # in practice: a file, written under a temporary
    torch.save({                                 # name and renamed when complete
        "model": run["model"].state_dict(),
        "optimizer": run["optimizer"].state_dict(),      # Adam's averages and step count
        "scaler": run["scaler"].state_dict(),
        "step": run["step"],
        "torch_rng": torch.get_rng_state(),              # dropout
        "data_rng": run["data_rng"].get_state(),         # where we are in the data
    }, buffer)
    return buffer


def load_checkpoint(buffer):
    buffer.seek(0)
    saved = torch.load(buffer)
    run = new_run(seed=12345)                    # a fresh process: nothing carried over
    run["model"].load_state_dict(saved["model"])
    run["optimizer"].load_state_dict(saved["optimizer"])
    run["scaler"].load_state_dict(saved["scaler"])
    run["step"] = saved["step"]
    run["data_rng"].set_state(saved["data_rng"])
    torch.set_rng_state(saved["torch_rng"])
    return run


def largest_difference(a, b):
    return max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))


if __name__ == "__main__":
    print(f"device {device}, autocast to {amp_dtype}, loss scaling {'on' if use_scaler else 'off'}")
    print(f"{len(text)} characters, {sum(p.numel() for p in SmallGPT().parameters()):,} weights\n")
    reference = train(new_run(), TOTAL_STEPS, eval_every=50)

    run = train(new_run(), 120)                  # a second run, stopped at step 120 ...
    saved = save_checkpoint(run)
    del run                                      # ... "crashes" ...
    resumed = train(load_checkpoint(saved), TOTAL_STEPS)        # ... and is resumed
    print(f"\nresumed from step 120: validation loss {evaluate(resumed['model']):.3f}, "
          f"largest weight difference from the uninterrupted run "
          f"{largest_difference(resumed['model'], reference['model']):.1e}")
