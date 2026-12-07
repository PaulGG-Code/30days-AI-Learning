"""
Lesson 71 Example 2 (heavy): Instruction tuning the small GPT of lesson 41 with PyTorch

NOT runnable in the browser: it needs PyTorch. Copy it into Google Colab (or run it
on your own computer with `pip install torch`). About two minutes on a CPU.

The same two stages as the numpy example, with a real (small) transformer:
  1. pretrain a character-level GPT on narrative text about a small world;
  2. fine-tune it on chat-formatted dialogues, with the loss masked to the
     assistant's tokens (targets elsewhere are set to -100, which PyTorch's
     cross-entropy ignores).
New here: a system prompt. Half of the dialogues start with a system turn that asks
for a short answer, and the model must learn to obey it. Nothing special handles the
system turn: it is one more turn of tokens at the start of the sequence.
"""
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
random.seed(0)
block_size, n_embd, n_head, n_layer, dropout = 96, 96, 4, 3, 0.0
device = "cuda" if torch.cuda.is_available() else "cpu"

# --- The world and the narrative (same as the numpy example) ------------------------
WORLD = {
    "bridge": ("river", "old"), "boat": ("lake", "small"), "camp": ("forest", "quiet"),
    "cave": ("mountain", "dark"), "well": ("village", "deep"), "mill": ("river", "tall"),
    "tower": ("mountain", "old"), "farm": ("village", "quiet"), "inn": ("road", "warm"),
    "gate": ("road", "tall"), "hut": ("lake", "small"), "mine": ("forest", "deep"),
    "barn": ("valley", "wide"), "pond": ("forest", "cold"), "shrine": ("mountain", "quiet"),
    "forge": ("village", "warm"), "dock": ("coast", "old"), "wall": ("coast", "tall"),
    "garden": ("valley", "small"), "stable": ("road", "dark"), "tunnel": ("mountain", "cold"),
    "market": ("village", "wide"), "orchard": ("valley", "old"), "ferry": ("river", "wide"),
}
THINGS = list(WORLD)


def narrative_sentence():
    thing = random.choice(THINGS)
    near, like = WORLD[thing]
    who = random.choice(["explorer", "apprentice"])
    return random.choice([
        f"the {thing} is near the {near}.", f"the {thing} is {like}.",
        f"the {who} walked to the {thing} near the {near}.",
        f"the {who} looked at the {like} {thing}.",
        f"what is the {thing} near? asked the {who}.",
        f"what is the {thing} like? asked the {who}.",
    ])


text = " ".join(narrative_sentence() for _ in range(4000))

# --- Tokeniser: characters, plus special tokens that no text can produce ----------------
chars = sorted(set(text + "y,"))
SPECIAL = ["<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
vocab = chars + SPECIAL
vocab_size = len(vocab)
char_to_id = {c: i for i, c in enumerate(chars)}
special_id = {name: len(chars) + i for i, name in enumerate(SPECIAL)}
PAD, END = special_id["<|pad|>"], special_id["<|end|>"]


def encode(string):
    return [char_to_id[c] for c in string]


def decode(ids):
    return "".join(vocab[i] for i in ids)


def chat_template(messages, add_generation_prompt=False):
    """Messages -> token ids, and for each id whether the assistant must produce it."""
    ids, by_assistant = [], []
    for m in messages:
        turn = encode(m["content"]) + [END]
        ids += [special_id[f"<|{m['role']}|>"]] + turn
        by_assistant += [False] + [m["role"] == "assistant"] * len(turn)
    if add_generation_prompt:
        ids, by_assistant = ids + [special_id["<|assistant|>"]], by_assistant + [False]
    return ids, by_assistant


def dialogue(thing, kind, short):
    near, like = WORLD[thing]
    fact = near if kind == "near" else like
    full = f"the {thing} is near the {near}." if kind == "near" else f"the {thing} is {like}."
    messages = [{"role": "system", "content": "one word."}] if short else []
    return messages + [{"role": "user", "content": f"what is the {thing} {kind}?"},
                       {"role": "assistant", "content": f"{fact}." if short else full}]


all_dialogues = [dialogue(t, k, s) for t in THINGS for k in ("near", "like") for s in (False, True)]
random.shuffle(all_dialogues)
held_out, train_dialogues = all_dialogues[:16], all_dialogues[16:]     # 16 test, 80 train


def chat_batch(dialogues):
    """Pad every dialogue to block_size. Targets are the inputs shifted left by one;
    every target that is not an assistant token becomes -100 = "ignore"."""
    xs, ys = [], []
    for d in dialogues:
        ids, flags = chat_template(d)
        target = [i if f else -100 for i, f in zip(ids, flags)][1:] + [-100]
        pad = block_size - len(ids)
        xs.append(ids + [PAD] * pad)
        ys.append(target + [-100] * pad)
    return torch.tensor(xs, device=device), torch.tensor(ys, device=device)


# --- The model: lesson 41's decoder-only transformer, unchanged in substance -------------
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
        self.attn = nn.MultiheadAttention(n_embd, n_head, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd))

    def forward(self, x):
        T = x.shape[1]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=causal, need_weights=False)[0]
        return x + self.ff(self.ln2(x))


class SmallGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_final = nn.LayerNorm(n_embd)
        self.to_logits = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        T = idx.shape[1]
        x = self.token_embedding(idx) + self.position_embedding(torch.arange(T, device=idx.device))
        logits = self.to_logits(self.ln_final(self.blocks(x)))
        if targets is None:
            return logits, None
        # ignore_index=-100 IS the loss mask: those positions add nothing to the loss.
        return logits, F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1), ignore_index=-100)

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=40):
        """Greedy decoding that stops at the end-of-turn token."""
        new = []
        for _ in range(max_new_tokens):
            window = torch.tensor([(ids + new)[-block_size:]], device=device)
            new.append(int(self(window)[0][0, -1].argmax()))
            if new[-1] == END:
                break
        return decode(new)


def narrative_batch(data, batch_size=32):
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[s:s + block_size] for s in starts])
    y = torch.stack([data[s + 1:s + block_size + 1] for s in starts])
    return x.to(device), y.to(device)


def fit(model, get_batch, steps, max_lr):
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.01)
    for step in range(steps):
        lr = max_lr * min(1.0, (step + 1) / 50) * (0.55 + 0.45 * math.cos(math.pi * step / steps))
        for group in optimizer.param_groups:
            group["lr"] = lr
        _, loss = model(*get_batch())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model


def ask(model, d):
    return model.generate(chat_template(d[:-1], add_generation_prompt=True)[0])


def accuracy(model, dialogues):
    return sum(ask(model, d) == d[-1]["content"] + "<|end|>" for d in dialogues)


@torch.no_grad()
def narrative_loss(model):
    torch.manual_seed(1)
    return sum(model(*narrative_batch(val_data))[1].item() for _ in range(20)) / 20


# --- Stage 1: pretraining -------------------------------------------------------------------
data = torch.tensor(encode(text))
train_data, val_data = data[:int(0.9 * len(data))], data[int(0.9 * len(data)):]
base = fit(SmallGPT().to(device), lambda: narrative_batch(train_data), steps=1500, max_lr=2e-3)
print(f"{len(data)} characters of narrative, vocabulary {vocab_size}")
print(f"base model, held-out narrative loss: {narrative_loss(base):.3f}")
print("base model continues 'what is the mill near?':")
print("   ", base.generate(encode("what is the mill near?"), 60))

# --- Stage 2: instruction tuning with a masked loss ---------------------------------------------
x_all, y_all = chat_batch(train_dialogues)
print(f"\nmasked loss on the training dialogues before tuning: {base(x_all, y_all)[1].item():.3f}")
tuned = SmallGPT().to(device)
tuned.load_state_dict(base.state_dict())


def tuning_batch():
    pick = torch.randint(len(train_dialogues), (16,))
    return x_all[pick], y_all[pick]


fit(tuned, tuning_batch, steps=400, max_lr=5e-4)
print(f"masked loss on the training dialogues after tuning:  {tuned(x_all, y_all)[1].item():.3f}")

print("\nheld-out dialogues (never seen in tuning):")
for d in held_out[:6]:
    system = "[system: one word.] " if d[0]["role"] == "system" else ""
    print(f"    {system}{d[-2]['content']}  ->  {ask(tuned, d)}")
scratch = fit(SmallGPT().to(device), tuning_batch, steps=400, max_lr=5e-4)
print(f"\nexact answers: training {accuracy(tuned, train_dialogues)}/{len(train_dialogues)}, "
      f"held-out {accuracy(tuned, held_out)}/{len(held_out)} "
      f"(tuned from random weights instead: {accuracy(scratch, held_out)}/{len(held_out)})")
print(f"held-out narrative loss after tuning: {narrative_loss(tuned):.3f}  (forgetting)")
