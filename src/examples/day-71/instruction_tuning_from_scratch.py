"""
Lesson 71 Example 1: Instruction tuning a tiny language model, in numpy

A word-level language model in the style of lesson 39 (a window of previous words,
an embedding table, one hidden layer) is trained in two stages:

  1. PRETRAINING on plain narrative text: predict the next word, everywhere.
     The result is a "base model". Given a question, it continues the story.
  2. INSTRUCTION TUNING on 20 short dialogues written in a chat format, with the
     SAME next-word loss, counted only on the assistant's words (loss masking).
     The result answers the question and then stops.

Everything is generated inside this file, so we know which facts the narrative
contains and can check the answers. Four dialogues are held back as a test.
"""
import numpy as np

rng = np.random.default_rng(0)

# --- A small world, and narrative text about it -------------------------------------
# thing: (the landmark it is near, what it is like)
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
        turn = message["content"].split() + ["<|end|>"]
        tokens += [f"<|{message['role']}|>"] + turn
        by_assistant += [False] + [message["role"] == "assistant"] * len(turn)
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


# --- Stage 1: pretraining on the narrative ------------------------------------------------
ids = [word_to_id[w] for w in narrative]
split = int(0.9 * len(ids))
Xn, Yn, Mn = windows(ids[:split])
Xv, Yv, Mv = windows(ids[split:])
base = train(new_model(), Xn, Yn, Mn, steps=1500, learning_rate=0.5)
print(f"Narrative: {len(ids)} words, vocabulary {V} (5 of them special tokens)")
print(f"Base model, loss on held-out narrative: {loss(base, Xv, Yv, Mv):.3f}"
      f"   (uniform guess: {np.log(V):.3f})")

question = "what is the cave near ?"
print(f"\nBase model, given the plain text '{question}', continues:")
print("   ", generate(base, [word_to_id[w] for w in question.split()]))

# --- Stage 2: the fine-tuning data, through the chat template -------------------------------
example_ids, example_flags = chat_template(train_dialogues[0])
print("\nOne training dialogue after the chat template (^ = counted in the loss):")
print("   ", " ".join(vocab[i] for i in example_ids))
print("   ", " ".join(("^" if f else " ") * len(vocab[i]) for i, f in zip(example_ids, example_flags)))

with_system = [{"role": "system", "content": "answer briefly ."}] + train_dialogues[0]
print("With a system prompt, the template simply puts one more turn at the front:")
print("   ", " ".join(vocab[i] for i in chat_template(with_system)[0][:9]), "...")

parts = [windows(*chat_template(d), pad=True) for d in train_dialogues]
Xf, Yf, Mf = (np.concatenate([p[k] for p in parts]) for k in range(3))
everything = np.ones(len(Yf), bool)
print(f"{len(train_dialogues)} dialogues, {len(Yf)} tokens, {Mf.sum()} of them the assistant's")


def ask(m, d):
    prompt, _ = chat_template(d[:1], add_generation_prompt=True)
    return generate(m, prompt)


def score(m, dialogues):
    return sum(ask(m, d) == d[1]["content"] + " <|end|>" for d in dialogues)


print("\nBase model, given the same question in chat format:")
print("   ", ask(base, held_out[1]))
print(f"Loss before tuning:  assistant tokens only {loss(base, Xf, Yf, Mf):.3f}"
      f"   all tokens {loss(base, Xf, Yf, everything):.3f}")

tuned = train({k: v.copy() for k, v in base.items()}, Xf, Yf, Mf, steps=600, learning_rate=0.1)
print(f"Loss after tuning:   assistant tokens only {loss(tuned, Xf, Yf, Mf):.3f}"
      f"   all tokens {loss(tuned, Xf, Yf, everything):.3f}")

# --- Did it become an assistant? -----------------------------------------------------------
print("\nTuned model on the four HELD-OUT questions:")
for d in held_out:
    reply = ask(tuned, d)
    verdict = "correct" if reply == d[1]["content"] + " <|end|>" else "WRONG"
    print(f"    {d[0]['content']:<26} -> {reply}   [{verdict}]")
print(f"Training questions answered exactly: {score(tuned, train_dialogues)} of {len(train_dialogues)}")

# The same tuning without the pretraining: the form can be learned, the facts cannot.
scratch = train(new_model(), Xf, Yf, Mf, steps=600, learning_rate=0.1)
print(f"Held-out questions correct: pretrained then tuned {score(tuned, held_out)} of 4, "
      f"tuned from random weights {score(scratch, held_out)} of 4")

# --- What did the tuning cost? ----------------------------------------------------------------
print(f"\nLoss on held-out narrative: before tuning {loss(base, Xv, Yv, Mv):.3f}, "
      f"after tuning {loss(tuned, Xv, Yv, Mv):.3f}  (forgetting)")
