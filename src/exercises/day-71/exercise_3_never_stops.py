"""
Lesson 71, Exercise 3: The assistant that never stops

Same world, narrative, chat format and model as the lesson's example. But this
version has a bug in its loss mask: the end-of-turn token after the assistant's
reply is NOT counted in the loss. The words of the answer are learned; when to
stop is not. Run it, read the replies, then fix the mask.
"""
import numpy as np

rng = np.random.default_rng(0)

# --- The lesson's world, narrative, chat format and model (unchanged) -----------------
WORLD = {
    "bridge": ("river", "old"), "boat": ("lake", "small"), "camp": ("forest", "quiet"),
    "cave": ("mountain", "dark"), "well": ("village", "deep"), "mill": ("river", "tall"),
    "tower": ("mountain", "old"), "farm": ("village", "quiet"), "inn": ("road", "warm"),
    "gate": ("road", "tall"), "hut": ("lake", "small"), "mine": ("forest", "deep"),
}
THINGS = list(WORLD)


def narrative_sentence():
    thing = THINGS[rng.integers(len(THINGS))]
    near, like = WORLD[thing]
    who = ("explorer", "apprentice")[rng.integers(2)]
    return [
        f"the {thing} is near the {near} .",
        f"the {thing} is {like} .",
        f"the {who} walked to the {thing} near the {near} .",
        f"the {who} looked at the {like} {thing} .",
        f"what is the {thing} near ? asked the {who} .",       # a question INSIDE a story
        f"what is the {thing} like ? asked the {who} .",
    ][rng.integers(6)]


narrative = " ".join(narrative_sentence() for _ in range(2000)).split()

# --- The chat format: role markers and an end-of-turn token (special tokens) ----------
SPECIAL = ["<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
vocab = SPECIAL + sorted(set(narrative) | {"answer", "briefly"})
word_to_id = {w: i for i, w in enumerate(vocab)}
PAD, END = word_to_id["<|pad|>"], word_to_id["<|end|>"]


def chat_template(messages, add_generation_prompt=False):
    """A list of messages -> ONE flat token list, plus a flag per token:
    True where the token is something the assistant must produce."""
    tokens, by_assistant = [], []
    for message in messages:
        words = message["content"].split()
        tokens += [f"<|{message['role']}|>"] + words + ["<|end|>"]
        # TODO 1: this mask counts the assistant's words but not the <|end|> that
        # closes its turn. Change the last [False] so that <|end|> IS counted
        # when the turn is the assistant's.
        by_assistant += [False] + [message["role"] == "assistant"] * len(words) + [False]
    if add_generation_prompt:              # at run time: "assistant, your turn"
        tokens, by_assistant = tokens + ["<|assistant|>"], by_assistant + [False]
    return [word_to_id[t] for t in tokens], by_assistant


def dialogue(thing, kind):
    near, like = WORLD[thing]
    question = f"what is the {thing} {kind} ?"
    answer = f"the {thing} is near the {near} ." if kind == "near" else f"the {thing} is {like} ."
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


all_dialogues = [dialogue(t, k) for t in THINGS for k in ("near", "like")]
held_out = [all_dialogues[i] for i in (1, 6, 15, 20)]       # never used for training
train_dialogues = [d for d in all_dialogues if d not in held_out]

# --- The model: lesson 39's MLP, with words instead of characters ---------------------
CONTEXT, EMBED, HIDDEN, V = 10, 16, 96, len(vocab)


def windows(ids, flags=None, pad=False):
    """Every position's previous CONTEXT tokens (input) and the token itself (target)."""
    ids = [PAD] * CONTEXT + list(ids) if pad else list(ids)
    X = np.array([ids[i - CONTEXT:i] for i in range(CONTEXT, len(ids))])
    Y = np.array(ids[CONTEXT:])
    mask = np.ones(len(Y), bool) if flags is None else np.array(flags)
    return X, Y, mask


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def new_model(seed=1):
    r = np.random.default_rng(seed)
    return {"C": r.normal(0, 0.3, (V, EMBED)), "W1": r.normal(0, 0.1, (CONTEXT * EMBED, HIDDEN)),
            "b1": np.zeros(HIDDEN), "W2": r.normal(0, 0.05, (HIDDEN, V)), "b2": np.zeros(V)}


def forward(m, X):
    emb = m["C"][X].reshape(len(X), -1)
    hidden = np.tanh(emb @ m["W1"] + m["b1"])
    return emb, hidden, softmax(hidden @ m["W2"] + m["b2"])


def loss(m, X, Y, mask):
    """Average next-token loss over the positions where mask is True."""
    probs = forward(m, X)[2]
    return float(-np.log(probs[np.arange(len(Y)), Y] + 1e-12)[mask].mean())


def train(m, X, Y, mask, steps, learning_rate, seed=2):
    r = np.random.default_rng(seed)
    for _ in range(steps):
        b = r.integers(0, len(X), 64)
        emb, hidden, probs = forward(m, X[b])
        # Gradient of the loss at the logits: (probabilities - one-hot target), as in
        # lesson 39. LOSS MASKING is the next line: positions that do not count get 0.
        dlogits = probs
        dlogits[np.arange(64), Y[b]] -= 1
        dlogits *= mask[b][:, None] / max(mask[b].sum(), 1)
        dW2, db2 = hidden.T @ dlogits, dlogits.sum(axis=0)
        dpre = (dlogits @ m["W2"].T) * (1 - hidden ** 2)
        dW1, db1 = emb.T @ dpre, dpre.sum(axis=0)
        dC = np.zeros_like(m["C"])
        np.add.at(dC, X[b], (dpre @ m["W1"].T).reshape(64, CONTEXT, EMBED))
        for name, grad in (("C", dC), ("W1", dW1), ("b1", db1), ("W2", dW2), ("b2", db2)):
            m[name] -= learning_rate * grad
    return m


def generate(m, ids, max_new=14):
    """Greedy decoding: append the most likely token until <|end|> or the limit."""
    ids, new = list(ids), []
    while len(new) < max_new:
        context = ([PAD] * CONTEXT + ids + new)[-CONTEXT:]
        new.append(int(forward(m, np.array([context]))[2][0].argmax()))
        if new[-1] == END:
            break
    return " ".join(vocab[i] for i in new)


# --- Pretrain, then tune on all 24 dialogues ------------------------------------------
ids = [word_to_id[w] for w in narrative]
Xn, Yn, Mn = windows(ids)
base = train(new_model(), Xn, Yn, Mn, steps=1500, learning_rate=0.5)

parts = [windows(*chat_template(d), pad=True) for d in all_dialogues]
Xf, Yf, Mf = (np.concatenate([p[k] for p in parts]) for k in range(3))
tuned = train({k: v.copy() for k, v in base.items()}, Xf, Yf, Mf, steps=600, learning_rate=0.1)

print(f"Tokens counted in the loss: {Mf.sum()} of {len(Yf)}")
for d in all_dialogues[:3]:
    prompt, _ = chat_template(d[:1], add_generation_prompt=True)
    print(f"    {d[0]['content']:<26} -> {generate(tuned, prompt)}")

stopped = 0
for d in all_dialogues:
    prompt, _ = chat_template(d[:1], add_generation_prompt=True)
    stopped += generate(tuned, prompt).endswith("<|end|>")
print(f"Replies that stopped by themselves (before the 14-token limit): {stopped} of {len(all_dialogues)}")

# TODO 2: measure it directly. Among the fine-tuning positions (Xf, Yf), pick the ones
# whose target is END and whose previous token is "." (the end of an ANSWER, not of
# a question). Print the average probability the tuned model gives to END there.
# Hint: forward(tuned, Xf)[2] is the table of probabilities, one row per position.
print("Average probability of <|end|> after the answer's full stop: (TODO 2)")
