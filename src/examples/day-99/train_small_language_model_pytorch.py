"""
Lesson 99 (heavy): Build and train your own small language model, in PyTorch

NOT runnable in the browser: it needs PyTorch. Copy it into Google Colab (or run it on
your own computer after `pip install torch`). About two minutes on a laptop CPU.

The same eight stages as the numpy example, with the real small versions of each part:

  corpus      a larger generated world, with reposts and junk to clean out
  tokeniser   byte-pair encoding over UTF-8 bytes (256 byte tokens + merges + a special token)
  model       a decoder-only transformer with the modern block of lessons 63 and 64:
              pre-normalisation, RMS normalisation, rotary positions, a gated feed-forward
              layer, no biases, input and output embeddings tied
  training    AdamW, linear warmup, cosine decay, clipping by global norm, held-out
              evaluation every 200 steps, and a checkpoint file whenever that improves
  sampling    temperature and top-k
"""
import math
import random
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
random.seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

# --- 1. The budget -------------------------------------------------------------------
CONTEXT, N_LAYER, N_HEAD, N_EMBD = 64, 3, 4, 96
N_MERGES, STEPS, BATCH = 120, 1200, 32
WARMUP, PEAK_LR, CLIP, DECAY, EVAL_EVERY = 100, 3e-3, 1.0, 0.1, 200

# --- 2. The raw corpus: a generated world, plus reposts and junk -------------------------
PEOPLE = ["ana", "ben", "cal", "dee", "eve", "fay", "gus", "hal"]
PLACES = ["northcamp", "southcamp", "basecamp", "highcamp", "lakeside", "riverside"]
ITEMS = ["rope", "map", "lamp", "tent", "stove", "radio", "axe", "flag", "boat", "sled", "kite", "gold",
         "compass", "lantern", "kettle", "ladder", "anchor", "blanket", "shovel", "whistle", "bucket",
         "hammer", "mirror", "candle"]
WORLD = {item: (random.choice(PEOPLE), random.choice(PLACES)) for item in ITEMS}   # item -> (who, where)


def sentence():
    item = random.choice(ITEMS)
    who, where = WORLD[item]
    other, place, place2 = random.choice(PEOPLE), random.choice(PLACES), random.choice(PLACES)
    return random.choice([
        f"the {item} is at {where} .", f"the {item} is at {where} .",
        f"the {item} is with {who} .", f"the {item} is with {who} .",
        f"{who} keeps the {item} at {where} .",
        f"{other} asked {who} for the {item} .",
        f"where is the {item} ? asked {other} .",
        f"who has the {item} ? asked {other} .",
        f"{other} walked to {place} .",
        f"{other} walked from {place} to {place2} .",
    ])


entries = [" ".join(sentence() for _ in range(random.randint(2, 5))) for _ in range(6000)]
raw = entries + [random.choice(entries[:20]) for _ in range(900)]                 # twenty viral entries
raw += ["  " + e.upper().replace(" ", "   ") for e in entries[20:320]]             # same text, new spacing and case
raw += ["<td> 404 </td> <td> 17:03 </td>", "$$$ click >>> here <<< $$$", "0101 0110 1001 0011", "ok", ""] * 40
random.shuffle(raw)


def clean(lines):
    """Normalise, drop junk, drop exact duplicates (lessons 60 and 61)."""
    seen, kept, n_junk, n_dup = set(), [], 0, 0
    for line in lines:
        text = " ".join(line.lower().split())
        wordy = sum(ch.isalpha() or ch == " " for ch in text)
        if len(text.split()) < 4 or wordy < 0.9 * len(text):
            n_junk += 1
        elif text in seen:
            n_dup += 1
        else:
            seen.add(text)
            kept.append(text)
    return kept, n_junk, n_dup


docs, n_junk, n_dup = clean(raw)
print(f"Corpus: {len(raw)} raw lines -> {n_junk} junk, {n_dup} duplicates removed -> {len(docs)} documents")


# --- 3. Byte-pair encoding over bytes (lesson 59), with merges kept inside words -----------
def train_bpe(documents, n_merges):
    words = Counter(" " + w for d in documents for w in d.split())
    pieces = {w: [bytes([b]) for b in w.encode("utf-8")] for w in words}
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, count in words.items():
            for pair in zip(pieces[w], pieces[w][1:]):
                pairs[pair] += count
        if not pairs:
            break
        a, b = max(pairs, key=pairs.get)
        merges.append((a, b))
        for s in pieces.values():
            i = 0
            while i < len(s) - 1:
                if s[i] == a and s[i + 1] == b:
                    s[i:i + 2] = [a + b]
                else:
                    i += 1
    return merges


merges = train_bpe(docs, N_MERGES)
vocab = [bytes([b]) for b in range(256)] + [a + b for a, b in merges]       # id -> bytes
token_id = {tok: i for i, tok in enumerate(vocab)}
EOT = len(vocab)                                                            # special token <|endoftext|>
V = len(vocab) + 1
word_cache = {}


def encode(text):
    """Any text -> ids. An unseen word falls back to smaller pieces, in the end to single bytes."""
    ids = []
    for w in text.split():
        if w not in word_cache:
            s = [bytes([b]) for b in (" " + w).encode("utf-8")]
            for a, b in merges:                                             # replay the merges in order
                i = 0
                while i < len(s) - 1:
                    if s[i] == a and s[i + 1] == b:
                        s[i:i + 2] = [a + b]
                    else:
                        i += 1
            word_cache[w] = [token_id[piece] for piece in s]
        ids += word_cache[w]
    return ids


def decode(ids):
    return b"".join(vocab[i] for i in ids if i != EOT).decode("utf-8", errors="replace").strip()


check = "the compass is at lakeside . zoë brought 12 ropes ."
print(f"Tokeniser: {V} tokens. {check!r} -> {len(encode(check))} tokens, "
      f"round trip exact: {decode(encode(check)) == check}")
print("   pieces:", "|".join(vocab[i].decode("utf-8", errors="replace") for i in encode(check)))

# --- 4. One stream, a held-out split by document, random windows ------------------------------
n_held = len(docs) // 20
held = torch.tensor([t for d in docs[:n_held] for t in encode(d) + [EOT]])
train = torch.tensor([t for d in docs[n_held:] for t in encode(d) + [EOT]])


def get_batch(data):
    start = torch.randint(0, len(data) - CONTEXT - 1, (BATCH,))
    x = torch.stack([data[s:s + CONTEXT] for s in start])
    y = torch.stack([data[s + 1:s + CONTEXT + 1] for s in start])
    return x.to(device), y.to(device)


held_starts = range(0, len(held) - CONTEXT - 1, CONTEXT)
held_x = torch.stack([held[s:s + CONTEXT] for s in held_starts]).to(device)
held_y = torch.stack([held[s + 1:s + CONTEXT + 1] for s in held_starts]).to(device)

# --- 5. The two reference points -------------------------------------------------------------
counts = torch.ones(V, V)
counts.index_put_((train[:-1], train[1:]), torch.tensor(1.0), accumulate=True)
bigram = counts / counts.sum(dim=1, keepdim=True)
bigram_loss = -bigram[held_x.cpu(), held_y.cpu()].log().mean().item()
print(f"Tokens: {len(train)} train, {len(held)} held out. "
      f"Uniform log({V}) = {math.log(V):.2f}, bigram on held-out = {bigram_loss:.2f}")


# --- 6. The model: a modern decoder-only transformer -------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.gain


def rotary_tables(head_dim, length):
    """cos and sin of (position * frequency) for each pair of dimensions (lesson 64)."""
    freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2) / head_dim))
    angle = torch.arange(length)[:, None] * freq[None, :]
    return angle.cos(), angle.sin()


def rotate(x, cos, sin):
    """Turn each pair of dimensions of x (batch, heads, time, head_dim) by its position's angle."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        hidden = 8 * N_EMBD // 3                              # gated layer: 2/3 of the usual 4x width
        self.norm1, self.norm2 = RMSNorm(N_EMBD), RMSNorm(N_EMBD)
        self.qkv = nn.Linear(N_EMBD, 3 * N_EMBD, bias=False)
        self.proj = nn.Linear(N_EMBD, N_EMBD, bias=False)
        self.gate = nn.Linear(N_EMBD, hidden, bias=False)
        self.up = nn.Linear(N_EMBD, hidden, bias=False)
        self.down = nn.Linear(hidden, N_EMBD, bias=False)

    def forward(self, x, cos, sin):
        b, t, c = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, N_HEAD, c // N_HEAD).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos[:t], sin[:t]), rotate(k, cos[:t], sin[:t])   # positions enter here only
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(att.transpose(1, 2).reshape(b, t, c))           # pre-norm residual
        h = self.norm2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))          # gated feed-forward


class SmallLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, N_EMBD)
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYER)])
        self.norm = RMSNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, V, bias=False)
        self.head.weight = self.embed.weight                 # weight tying
        cos, sin = rotary_tables(N_EMBD // N_HEAD, CONTEXT)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, ids):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        return self.head(self.norm(x))


model = SmallLM().to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model: {N_LAYER} blocks, width {N_EMBD}, {N_HEAD} heads, context {CONTEXT}: {n_params:,} parameters. "
      f"Training reads {STEPS * BATCH * CONTEXT:,} tokens ({STEPS * BATCH * CONTEXT / len(train):.0f} passes).")


# --- 7. Training ------------------------------------------------------------------------------
def learning_rate(step):
    if step <= WARMUP:
        return PEAK_LR * step / WARMUP
    progress = (step - WARMUP) / (STEPS - WARMUP)
    return PEAK_LR * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def held_out_loss():
    model.eval()
    loss = F.cross_entropy(model(held_x).view(-1, V), held_y.view(-1)).item()
    model.train()
    return loss


# Weight decay on the matrices only; gains (and the embedding table) are left alone (lesson 68).
decay = [p for name, p in model.named_parameters() if p.dim() >= 2 and "embed" not in name]
no_decay = [p for name, p in model.named_parameters() if p.dim() < 2 or "embed" in name]
optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": DECAY},
                               {"params": no_decay, "weight_decay": 0.0}], lr=PEAK_LR, betas=(0.9, 0.95))
best = float("inf")
print(f"step 0: held-out loss {held_out_loss():.2f}  (random weights: should be near the uniform value)")
for step in range(1, STEPS + 1):
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(step)
    x, y = get_batch(train)
    loss = F.cross_entropy(model(x).view(-1, V), y.view(-1))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)          # returns the norm before clipping
    optimizer.step()
    if step % EVAL_EVERY == 0:
        now = held_out_loss()
        note = ""
        if now < best:                                                       # a checkpoint holds everything
            best = now                                                       # needed to resume or to reuse
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                        "held_out_loss": now, "merges": merges,
                        "config": (CONTEXT, N_LAYER, N_HEAD, N_EMBD)}, "capstone_base.pt")
            note = "  checkpoint saved"
        print(f"step {step:>4}: lr {learning_rate(step):.5f}  train {loss.item():.2f}  held-out {now:.2f}  "
              f"grad norm {norm.item():.2f}{note}")

# --- 8. Evaluate the base model -------------------------------------------------------------------
model.load_state_dict(torch.load("capstone_base.pt")["model"])              # go back to the best checkpoint
model.eval()
print(f"Held-out loss {best:.2f}, perplexity {math.exp(best):.2f}  "
      f"(uniform {V}, bigram {math.exp(bigram_loss):.2f})")


@torch.no_grad()
def sample(prompt="", max_tokens=60, temperature=0.8, top_k=20):
    ids = [EOT] + encode(prompt)
    for _ in range(max_tokens):
        logits = model(torch.tensor([ids[-CONTEXT:]], device=device))[0, -1] / temperature
        kth = torch.topk(logits, top_k).values[-1]
        logits[logits < kth] = -float("inf")                                 # keep the top_k most likely tokens
        ids.append(torch.multinomial(F.softmax(logits, dim=-1), 1).item())
        if ids[-1] == EOT:
            break
    return decode(ids)


for _ in range(3):
    print("sample:", sample())
print("prompted:", sample("the compass is"))
right = wrong = 0
for text in (sample() for _ in range(100)):
    for w in (s.split() for s in text.split(" . ")):
        if len(w) >= 5 and w[0] == "the" and w[2] == "is" and w[3] in ("at", "with"):
            ok = w[1] in WORLD and w[4] == WORLD[w[1]][w[3] == "at"]
            right, wrong = right + ok, wrong + (not ok)
print(f"facts stated in 100 samples: {right} right, {wrong} wrong")
