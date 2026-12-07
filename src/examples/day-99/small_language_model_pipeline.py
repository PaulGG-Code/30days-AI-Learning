"""
Lesson 99: The whole pretraining pipeline at toy scale, in numpy

Every stage of building a base language model, in order, in one file:
  1. budget      how big the model and its training may be
  2. corpus      raw text with reposts and junk -> normalise, filter, deduplicate
  3. tokeniser   byte-pair encoding (lesson 59), trained on the cleaned text
  4. batches     one token stream with end-of-text markers, a held-out split, windows
  5. baselines   uniform guessing and a bigram count model: the two reference points
  6. model       ONE transformer block (attention + feed-forward), gradients by hand
  7. training    AdamW, warm-up, cosine decay, clipping, held-out evaluation, checkpoint
  8. evaluation  held-out loss and perplexity, samples, and a check of the samples
The text is generated from a tiny world, so we know every fact the model should learn.
The browser model has one block, one head, a learned position table and no
normalisation. The PyTorch file next to this one is the real small version.
"""
from collections import Counter

import numpy as np

rng = np.random.default_rng(0)

# --- 1. The budget -----------------------------------------------------------------
CONTEXT, D_MODEL, D_HIDDEN = 24, 24, 48      # tokens the model sees; width; feed-forward width
N_MERGES, STEPS, BATCH = 64, 300, 16         # tokeniser size; training steps; windows per step

# --- 2. A raw corpus: log entries about a small world, plus reposts and junk ---------
PEOPLE = ["ana", "ben", "cal", "dee", "eve", "fay"]
PLACES = ["northcamp", "southcamp", "basecamp", "highcamp"]
ITEMS = ["rope", "map", "lamp", "tent", "stove", "radio", "axe", "flag", "boat", "sled", "kite", "gold"]
# item -> (who has it, where it is): the facts hidden in the text
WORLD = {item: (PEOPLE[i % 6], PLACES[(i * 5 + i // 4) % 4]) for i, item in enumerate(ITEMS)}

def sentence():
    item = ITEMS[rng.integers(len(ITEMS))]
    who, where = WORLD[item]
    other, place = PEOPLE[rng.integers(len(PEOPLE))], PLACES[rng.integers(len(PLACES))]
    return [
        f"the {item} is at {where} .",                    # the place depends on the item, 3 words back
        f"the {item} is with {who} .",
        f"where is the {item} ? asked {other} .",
        f"who has the {item} ? asked {other} .",
        f"{other} walked to {place} .",
    ][(0, 0, 0, 1, 1, 1, 2, 3, 4, 4)[rng.integers(10)]]

entries = [" ".join(sentence() for _ in range(3)) for _ in range(420)]
viral = entries[:6]                                       # six entries that get copied a lot
raw = entries + [viral[rng.integers(6)] for _ in range(70)]
raw += ["  " + e.upper().replace(" ", "   ") for e in entries[6:26]]          # same text, new spacing and case
raw += ["<td> 404 </td> <td> 17:03 </td>", "$$$ click >>> here <<< $$$", "0101 0110 1001 0011", "ok", ""] * 4
raw = [raw[i] for i in rng.permutation(len(raw))]

def clean(lines):
    """Normalise, drop junk, drop exact duplicates. Returns the kept documents and two counts."""
    seen, kept, n_junk, n_dup = set(), [], 0, 0
    for line in lines:
        text = " ".join(line.lower().split())             # one case, single spaces
        wordy = sum(ch.isalpha() or ch == " " for ch in text)
        if len(text.split()) < 4 or wordy < 0.9 * len(text):
            n_junk += 1                                   # too short, or mostly symbols and digits
        elif text in seen:
            n_dup += 1                                    # an exact copy AFTER normalising
        else:
            seen.add(text)
            kept.append(text)
    return kept, n_junk, n_dup

docs, n_junk, n_dup = clean(raw)
print(f"1-2. Corpus: {len(raw)} raw lines -> {n_junk} junk and {n_dup} duplicates removed -> {len(docs)} documents")
print(f"     e.g. {docs[0]!r}")

# --- 3. Byte-pair encoding, trained on the cleaned documents --------------------------
def train_bpe(documents, n_merges):
    """Lesson 59's loop on a table of word counts. A word keeps its leading space."""
    words = Counter(" " + w for d in documents for w in d.split())
    pieces = {w: list(w) for w in words}                  # every word starts as characters
    vocab = sorted(set("".join(words)))
    for _ in range(n_merges):
        pairs = Counter()
        for w, count in words.items():
            for pair in zip(pieces[w], pieces[w][1:]):
                pairs[pair] += count
        if not pairs:
            break                                         # every word is already one token
        a, b = max(pairs, key=pairs.get)                  # the most frequent neighbouring pair
        vocab.append(a + b)
        for s in pieces.values():                         # merge it wherever it occurs
            i = 0
            while i < len(s) - 1:
                if s[i] == a and s[i + 1] == b:
                    s[i:i + 2] = [a + b]
                else:
                    i += 1
    return vocab, pieces

vocab, pieces = train_bpe(docs, N_MERGES)
EOT = len(vocab)                                          # special token: end of text
V = len(vocab) + 1
token_id = {tok: i for i, tok in enumerate(vocab)}

def encode(text):
    return [token_id[piece] for w in text.split() for piece in pieces[" " + w]]

def decode(ids):
    return "".join("<|endoftext|>" if i == EOT else vocab[i] for i in ids).strip()

sample = "the stove is at southcamp ."
print(f"3.   Tokeniser: {V} tokens ({V - 1 - N_MERGES} characters + {N_MERGES} merges + end-of-text)")
print("     " + "|".join(vocab[i] for i in encode(sample)) + f"   round trip exact: {decode(encode(sample)) == sample}")

# --- 4. One stream, a held-out split made AFTER deduplication, random windows ---------
n_held = len(docs) // 10                                  # whole documents, never seen in training
held = np.array([t for d in docs[:n_held] for t in encode(d) + [EOT]])
train = np.array([t for d in docs[n_held:] for t in encode(d) + [EOT]])
ROWS, COLS = np.arange(BATCH)[:, None], np.arange(CONTEXT)[None, :]

def get_batch(data):
    start = rng.integers(0, len(data) - CONTEXT - 1, BATCH)[:, None]
    return data[start + COLS], data[start + COLS + 1]     # y is x moved one step left

starts = np.arange(0, len(held) - CONTEXT - 1, CONTEXT)[:, None]
held_x, held_y = held[starts + COLS], held[starts + COLS + 1]
print(f"4.   Tokens: {len(train)} for training, {len(held)} held out ({n_held} whole documents)")

# --- 5. The two reference points ----------------------------------------------------
counts = np.ones((V, V))                                  # add-one smoothing, as in lesson 39
np.add.at(counts, (train[:-1], train[1:]), 1)
bigram = counts / counts.sum(axis=1, keepdims=True)
bigram_loss = -np.log(bigram[held_x, held_y]).mean()
print(f"5.   Reference points on held-out text: uniform log({V}) = {np.log(V):.2f}, bigram = {bigram_loss:.2f}")

# --- 6. The model: one transformer block, forward and backward by hand ------------------
def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

MASK = np.triu(np.full((CONTEXT, CONTEXT), -1e9), k=1)    # causal mask: hide the future
T_ = lambda a: a.transpose(0, 2, 1)                       # swap the last two axes
flat = lambda a: a.reshape(-1, a.shape[-1])               # merge batch and time into one axis

def forward(p, x):
    t = x.shape[1]
    X = p["tok"][x] + p["pos"][:t]                        # token + position embeddings
    Q, K, Vv = X @ p["Wq"], X @ p["Wk"], X @ p["Wv"]
    A = softmax(Q @ T_(K) / np.sqrt(D_MODEL) + MASK[:t, :t])   # attention weights
    H = X + A @ Vv                                        # residual around attention
    R = np.maximum(H @ p["W1"], 0)                        # feed-forward, ReLU
    Z = H + R @ p["W2"]                                   # residual around feed-forward
    return Z @ p["Wout"], (X, Q, K, Vv, A, H, R, Z)

def loss_and_grads(p, x, y):
    logits, (X, Q, K, Vv, A, H, R, Z) = forward(p, x)
    probs = softmax(logits)
    loss = -np.log(probs[ROWS, COLS, y]).mean()
    probs[ROWS, COLS, y] -= 1                             # softmax + cross-entropy: probs - one_hot
    dlogits = probs / y.size
    g = {"Wout": flat(Z).T @ flat(dlogits)}
    dZ = dlogits @ p["Wout"].T
    dR = dZ @ p["W2"].T * (R > 0)
    g["W2"], g["W1"] = flat(R).T @ flat(dZ), flat(H).T @ flat(dR)
    dH = dZ + dR @ p["W1"].T
    dA, dV = dH @ T_(Vv), T_(A) @ dH
    dS = A * (dA - (dA * A).sum(axis=-1, keepdims=True)) / np.sqrt(D_MODEL)   # back through the softmax
    dQ, dK = dS @ K, T_(dS) @ Q
    g["Wq"], g["Wk"], g["Wv"] = flat(X).T @ flat(dQ), flat(X).T @ flat(dK), flat(X).T @ flat(dV)
    dX = dH + dQ @ p["Wq"].T + dK @ p["Wk"].T + dV @ p["Wv"].T
    g["pos"] = dX.sum(axis=0)
    g["tok"] = np.zeros_like(p["tok"])
    np.add.at(g["tok"], x, dX)
    return loss, g

def held_out_loss(p):
    probs = softmax(forward(p, held_x)[0])
    return -np.log(probs[starts // CONTEXT, COLS, held_y]).mean()

# --- 7. Training: AdamW, warm-up, cosine decay, clipping, evaluation, checkpoint ----------
WARMUP, PEAK_LR, CLIP, DECAY = 30, 0.03, 0.5, 0.01

def learning_rate(step):
    if step <= WARMUP:
        return PEAK_LR * step / WARMUP                    # linear warm-up
    progress = (step - WARMUP) / (STEPS - WARMUP)
    return PEAK_LR * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * progress)))   # cosine decay to 5% of peak

shapes = {"tok": (V, D_MODEL), "pos": (CONTEXT, D_MODEL), "Wq": (D_MODEL, D_MODEL), "Wk": (D_MODEL, D_MODEL),
          "Wv": (D_MODEL, D_MODEL), "W1": (D_MODEL, D_HIDDEN), "W2": (D_HIDDEN, D_MODEL), "Wout": (D_MODEL, V)}
params = {name: rng.normal(0, 0.1 if name in ("tok", "pos", "W2") else D_MODEL ** -0.5, shape)
          for name, shape in shapes.items()}
n_params = sum(a.size for a in params.values())
print(f"6.   Model: {n_params} parameters. Training will read {STEPS * BATCH * CONTEXT} tokens "
      f"({STEPS * BATCH * CONTEXT / len(train):.0f} passes over the corpus).")
print("7.   step     lr   train loss   held-out loss   gradient norm")
m, v = ({k: np.zeros_like(a) for k, a in params.items()} for _ in range(2))   # Adam's two averages
checkpoint = {"held_out_loss": np.inf}
for step in range(1, STEPS + 1):
    lr = learning_rate(step)
    loss, grads = loss_and_grads(params, *get_batch(train))
    norm = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
    scale = min(1.0, CLIP / norm)                         # clip by global norm (lesson 68)
    for k in params:
        g = grads[k] * scale
        m[k] = 0.9 * m[k] + 0.1 * g
        v[k] = 0.99 * v[k] + 0.01 * g ** 2
        update = (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.99 ** step)) + 1e-8)
        params[k] -= lr * (update + DECAY * params[k])    # AdamW: decay applied apart from the gradient
    if step in (1, 25, 50, 100, 150, 200, 250, 300):
        now = held_out_loss(params)
        print(f"     {step:>4}  {lr:.4f}     {loss:.2f}          {now:.2f}            {norm:.2f}")
        if now < checkpoint["held_out_loss"]:             # keep the best weights seen so far
            checkpoint = {"step": step, "held_out_loss": now, "params": {k: a.copy() for k, a in params.items()}}

# --- 8. Evaluate the base model: numbers first, then read what it writes -----------------
best, final = checkpoint["params"], checkpoint["held_out_loss"]
print(f"8.   Checkpoint from step {checkpoint['step']}: held-out loss {final:.2f}, perplexity {np.exp(final):.2f}"
      f"   (uniform {V}, bigram {np.exp(bigram_loss):.2f})")

def sample_entry(p, temperature=0.7, max_tokens=40):
    ids = [EOT]                                           # start where every document starts
    while len(ids) <= max_tokens:
        logits = forward(p, np.array([ids[-CONTEXT:]]))[0][0, -1]
        ids.append(int(rng.choice(V, p=softmax(logits / temperature))))
        if ids[-1] == EOT:
            break
    return decode(ids[1:]).replace("<|endoftext|>", "")

samples = [sample_entry(best) for _ in range(40)]
for text in samples[:3]:
    print("     sample:", text)
right = wrong = 0
for w in (s.split() for text in samples for s in text.split(" . ")):   # we wrote the world: mark the facts
    if len(w) >= 5 and w[0] == "the" and w[2] == "is" and w[3] in ("at", "with"):
        ok = w[1] in WORLD and w[4] == WORLD[w[1]][w[3] == "at"]
        right, wrong = right + ok, wrong + (not ok)
print(f"     facts stated in 40 samples: {right} right, {wrong} wrong")
