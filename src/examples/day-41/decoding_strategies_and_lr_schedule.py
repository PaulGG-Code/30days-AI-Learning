"""
Lesson 41 Example 1: Decoding strategies and the learning-rate schedule (numpy only)

Two pieces of the GPT recipe that need no GPU to understand.

Part A - decoding. A trained model gives LOGITS for the next token. How we turn
them into one chosen token changes the text completely. We compare, on a tiny
hand-built bigram "model" (a table of logits):
    greedy        always take the most likely token
    temperature   divide the logits by T before the softmax (T < 1 sharper, T > 1 flatter)
    top-k         keep only the k most likely tokens, then sample
    top-p         keep the smallest set of tokens whose probabilities add up to p, then sample

Part B - the learning-rate schedule used to train GPT-style models:
    linear warmup, then cosine decay.
"""
import numpy as np
import matplotlib.pyplot as plt

vocab = ["the", "explorer", "apprentice", "river", "bridge", "map", "old",
         "crossed", "followed", "found", "and", "."]
V = len(vocab)
word_id = {w: i for i, w in enumerate(vocab)}

# --- A tiny hand-built "language model": logits[a, b] = score of word b after word a ---
# Every pair starts at a low score (-1.5). These unlisted pairs are the "tail": each
# is unlikely on its own, but there are many of them. Sensible pairs get high scores.
logits_table = np.full((V, V), -1.5)
sensible = {
    "the": {"explorer": 2.5, "river": 2.2, "apprentice": 2.0, "bridge": 1.8, "old": 1.6, "map": 1.5},
    "old": {"bridge": 2.5, "map": 2.2, "river": 1.5},
    "explorer": {"crossed": 2.2, "followed": 2.0, "found": 2.0, "and": 1.0},
    "apprentice": {"found": 2.2, "followed": 2.0, "crossed": 2.0, "and": 1.0},
    "crossed": {"the": 3.0}, "followed": {"the": 3.0}, "found": {"the": 3.0},
    "river": {".": 2.5, "and": 1.8}, "bridge": {".": 2.5, "and": 1.8}, "map": {".": 2.5, "and": 1.8},
    "and": {"the": 2.5, "found": 1.0, "crossed": 1.0, "followed": 1.0},
    ".": {"the": 3.0},
}
for word, followers in sensible.items():
    for follower, score in followers.items():
        logits_table[word_id[word], word_id[follower]] = score
is_tail = logits_table == -1.5


def softmax(logits):
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def top_k_filter(logits, k):
    """Keep the k highest logits; set the rest to -infinity (probability 0)."""
    keep = np.argsort(logits)[-k:]
    filtered = np.full_like(logits, -np.inf)
    filtered[keep] = logits[keep]
    return filtered


def top_p_filter(logits, p):
    """Nucleus: keep the smallest set of most likely tokens whose probabilities reach p."""
    probs = softmax(logits)
    order = np.argsort(probs)[::-1]                      # most likely first
    cumulative = np.cumsum(probs[order])
    n_keep = int(np.searchsorted(cumulative, p)) + 1     # first prefix whose total reaches p
    filtered = np.full_like(logits, -np.inf)
    filtered[order[:n_keep]] = logits[order[:n_keep]]
    return filtered


def next_token_probs(logits, temperature=1.0, top_k=None, top_p=None):
    """The usual order: temperature first, then top-k, then top-p, then softmax."""
    logits = logits / temperature
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    if top_p is not None:
        logits = top_p_filter(logits, top_p)
    return softmax(logits)


def describe(probs):
    order = np.argsort(probs)[::-1]
    return ", ".join(f"{vocab[i]} {probs[i]:.2f}" for i in order if probs[i] >= 0.005)


# --- 1. One fixed logits vector: what should follow "the"? ------------------------------
logits = logits_table[word_id["the"]]
print('1. One logits vector: the scores for the word after "the"')
print("   logits:", ", ".join(f"{w} {s:.1f}" for w, s in zip(vocab, logits)))
print("\n   greedy             ->", vocab[int(np.argmax(logits))], "(always)")
for temperature in (1.0, 0.5, 2.0):
    print(f"   temperature {temperature:<4}   -> {describe(next_token_probs(logits, temperature))}")
print(f"   top-k, k=3         -> {describe(next_token_probs(logits, top_k=3))}")
print(f"   top-p, p=0.9       -> {describe(next_token_probs(logits, top_p=0.9))}")
tail_share = softmax(logits)[is_tail[word_id["the"]]].sum()
print(f"\n   At temperature 1 the six nonsense words share {tail_share:.0%} of the probability;")
print(f"   at temperature 2 they share {next_token_probs(logits, 2.0)[is_tail[word_id['the']]].sum():.0%}."
      " Here top-k and top-p remove them completely.")


# --- 2. Generating text with each strategy ------------------------------------------------
def generate(n_words, seed, greedy=False, **settings):
    rng = np.random.default_rng(seed)
    ids, n_tail = [word_id["the"]], 0
    for _ in range(n_words):
        row = logits_table[ids[-1]]
        next_id = int(np.argmax(row)) if greedy else int(rng.choice(V, p=next_token_probs(row, **settings)))
        n_tail += is_tail[ids[-1], next_id]             # did we just pick a nonsense pair?
        ids.append(next_id)
    return " ".join(vocab[i] for i in ids), n_tail / n_words


strategies = [
    ("greedy", dict(greedy=True)),
    ("temperature 1.0", dict(temperature=1.0)),
    ("temperature 0.5", dict(temperature=0.5)),
    ("temperature 2.0", dict(temperature=2.0)),
    ("top-k 3", dict(top_k=3)),
    ("top-p 0.9", dict(top_p=0.9)),
    ("temp 0.8 + top-p 0.9", dict(temperature=0.8, top_p=0.9)),
]
print("\n2. The same model, seven ways of choosing (16 words each)")
for name, settings in strategies:
    sample, _ = generate(16, seed=4, **settings)
    _, tail_rate = generate(3000, seed=0, **settings)   # a long run, to measure the nonsense rate
    print(f"   {name:<21} {sample}")
    print(f"   {'':<21} nonsense pairs in a long run: {tail_rate:.1%}")
print("\n   Greedy never picks nonsense, but it loops. High temperature is lively and often wrong.")
print("   Top-k cuts the tail only where at least k words make sense: after 'crossed' one word fits,")
print("   and k=3 still keeps three. Top-p adapts: it keeps few words when the model is sure, many when it is not.")

# --- 3. The learning-rate schedule: warmup, then cosine decay ----------------------------------
max_lr, min_lr, warmup_steps, total_steps = 3e-3, 3e-4, 100, 1500


def learning_rate_at(step):
    if step < warmup_steps:                              # linear warmup from almost 0 to max_lr
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)   # 0 at the peak, 1 at the end
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + np.cos(np.pi * progress))


print("\n3. Learning rate during a 1500-step training run")
for step in (0, 50, 99, 100, 450, 800, 1150, 1500):
    print(f"   step {step:>4}: {learning_rate_at(step):.5f}")

# --- Figures -----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 4))
width = 0.27
for offset, temperature in zip((-width, 0, width), (0.5, 1.0, 2.0)):
    ax.bar(np.arange(V) + offset, next_token_probs(logits, temperature), width,
           label=f"temperature {temperature}")
ax.set_xticks(np.arange(V))
ax.set_xticklabels(vocab, rotation=45, ha="right")
ax.set_ylabel("probability")
ax.set_title('Next word after "the": temperature reshapes the same logits')
ax.legend()
plt.tight_layout()
plt.show()

steps = np.arange(total_steps + 1)
plt.figure(figsize=(7, 3.5))
plt.plot(steps, [learning_rate_at(s) for s in steps])
plt.axvline(warmup_steps, color="gray", linestyle="--", label="end of warmup")
plt.xlabel("training step")
plt.ylabel("learning rate")
plt.title("Linear warmup, then cosine decay")
plt.legend()
plt.tight_layout()
plt.show()
