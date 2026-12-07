These exercises practise the decisions that make instruction tuning work or fail: what the loss should count, what the model should imitate, and what tuning costs the base model.

## Exercise 1: The support bot that plays both parts

A team fine-tunes a base model on 40,000 customer-support chats. Each chat is rendered with role markers and an end-of-turn token, and the team trains with the ordinary next-token loss on every token of every chat. In testing, the model writes a sensible reply, and then carries on: it writes the end-of-turn token, a user marker, a plausible "thanks, but it still does not work", and another assistant reply, until the token limit. The team's first idea is to lower the token limit. What is really wrong, and what are the two fixes?

<details>
<summary>Show answer</summary>

Two separate things are wrong, one in training and one at run time.

**Training.** The loss was counted on every token, so the model was trained to predict user turns as carefully as assistant turns. It learned the whole document: a support chat is a reply, then an end-of-turn token, then a user marker and a customer's next message. Producing the customer's next message is the behaviour it was rewarded for. The fix is loss masking: keep the user's tokens in the input as context, and give weight zero to every position whose target is not an assistant token. The end-of-turn token that closes each assistant turn must stay inside the mask, because that is how the model learns where a reply ends.

**Run time.** The model did produce the end-of-turn token after its reply. The serving code ignored it and kept sampling. Generation must stop at the first end-of-turn token. With the unmasked model, this alone would hide the symptom, because the continuation would never be shown.

Both fixes are needed. Stopping at the end token without masking leaves a model that has spent part of its training on imitating customers, including their mistakes and their tone, and with long customer messages that can be most of the loss. Lowering the token limit fixes neither: it cuts long legitimate replies short and still lets the model start a fake user turn in short ones.

A quick check after the fix: render one training chat, print the mask under it as the lesson does, and confirm by eye that exactly the assistant's words and their closing end-of-turn tokens are marked.

</details>

## Exercise 2: Short answers to everything

A small company instruction-tunes an open base model on 3,000 question-and-answer pairs taken from its help pages. Every answer is one or two sentences. They train for ten passes over the data at the learning rate they used for pretraining experiments. The result answers help questions well. But asked to "write a detailed guide to setting up the product", it produces two sentences and stops, and a translation test the base model passed (using a few-shot prompt) now fails. Explain both failures and give three changes, with what you would measure to confirm each.

<details>
<summary>Show answer</summary>

**Two sentences to everything.** Supervised fine-tuning is imitation. The model was shown 3,000 replies and every one ended after one or two sentences, so it learned that the end-of-turn token is very likely after the second sentence, whatever was asked. The tuning data taught "what an assistant reply looks like", and the only shape on offer was short. This is a coverage problem in the data, not a fault in the method.

**Translation got worse.** This is catastrophic forgetting. Ten passes at a large learning rate moved the weights a long way toward the help-page task with nothing holding them to what they knew. The few-shot translation ability lived in the same weights.

Changes:

1.  **Broaden the demonstrations.** Add dialogues with long answers, step-by-step guides, refusals to guess, translations, and several turns, so that reply length and form depend on the request. Measure: on a held-out set of varied requests, does reply length now track what was asked for?
2.  **Tune more gently.** Use a much smaller learning rate and one to three passes, and stop when the masked loss on held-out dialogues stops falling. Measure: training loss against held-out dialogue loss; a wide gap means memorising.
3.  **Mix in general data, or freeze the base.** Put a share of ordinary text (or dialogues about other tasks) in every batch, or train a LoRA adapter (Lesson 42) and leave the base weights alone. Measure: the base-model evals from before tuning, including the translation test, run again after tuning.

A fourth point is worth raising with the company: if all they need is for an existing assistant model to answer from their help pages, retrieval (Lesson 43) with a system prompt would do it with no training and no forgetting.

</details>

## Exercise 3: The assistant that never stops

Open the "Run it" tab and pick `exercise_3_never_stops.py` from the file list. It is the lesson's example with one bug: the loss mask counts the assistant's words but not the `<|end|>` token that closes its turn. Run it and read the replies. Then (TODO 1) fix the mask in `chat_template`, and (TODO 2) print the average probability the tuned model gives to `<|end|>` right after the full stop of an answer. Done looks like: all 24 replies stop by themselves, and that probability is close to 1.

<details>
<summary>Show answer</summary>

With the bug, the starter prints replies such as `the bridge is near the river . the hut is near the lake .`: the right answer, followed by more text until the 14-token limit, and "0 of 24" replies that stop. The probability asked for in TODO 2 is 0.000 with the bug. The fix is one expression in the template; the measurement is three lines at the end.

```python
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
        # Fixed: the <|end|> that closes an assistant turn is counted in the loss.
        by_assistant += [False] + [message["role"] == "assistant"] * (len(words) + 1)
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

after_answer = (Yf == END) & (Xf[:, -1] == word_to_id["."])
p_end = forward(tuned, Xf)[2][after_answer, END]
print(f"Average probability of <|end|> after the answer's full stop: {p_end.mean():.3f}")
```

```text
Tokens counted in the loss: 168 of 384
    what is the bridge near ?  -> the bridge is near the river . <|end|>
    what is the bridge like ?  -> the bridge is old . <|end|>
    what is the boat near ?    -> the boat is near the lake . <|end|>
Replies that stopped by themselves (before the 14-token limit): 24 of 24
Average probability of <|end|> after the answer's full stop: 0.995
```

The number of counted tokens rises from 144 to 168: the 24 end-of-turn tokens, one per dialogue. Those 24 targets are the whole difference between a model that answers and a model that answers and then keeps talking. Nothing else in the training changed. A base model has no idea of a finished reply; stopping is a behaviour, and it is learned from the loss on that one token like any other.

</details>

## Exercise 4: Mixing in general data

Open the "Run it" tab and pick `exercise_4_mix_in_narrative.py`. It tunes the lesson's model harder than the lesson did (a larger learning rate), so forgetting is plain: the loss on held-out narrative rises from 0.640 to about 1.2. Complete `mixed_data` so that a chosen share of the fine-tuning rows are narrative windows (with every token counted) and the rest are dialogue windows (with the assistant mask), then compare shares of 10%, 50% and 90%. Done looks like: a table showing that some narrative in the mix keeps the narrative loss close to the base model's, and that too much of it stops the dialogues being learned.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 71, Exercise 4: Mixing in general data to limit forgetting

Fine-tuning on dialogues alone makes the model worse at the narrative it was
pretrained on (catastrophic forgetting). Here the tuning is deliberately harder
than in the lesson (more steps, a larger learning rate) so the damage is easy
to see. Your job: mix narrative text into every fine-tuning batch and measure
what that buys.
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


# --- Pretrain ------------------------------------------------------------------------------
ids = [word_to_id[w] for w in narrative]
split = int(0.9 * len(ids))
Xn, Yn, Mn = windows(ids[:split])
Xv, Yv, Mv = windows(ids[split:])
base = train(new_model(), Xn, Yn, Mn, steps=1500, learning_rate=0.5)

parts = [windows(*chat_template(d), pad=True) for d in train_dialogues]
Xf, Yf, Mf = (np.concatenate([p[k] for p in parts]) for k in range(3))


def report(name, m):
    correct = 0
    for d in held_out:
        prompt, _ = chat_template(d[:1], add_generation_prompt=True)
        correct += generate(m, prompt) == d[1]["content"] + " <|end|>"
    print(f"{name:<28} narrative loss {loss(m, Xv, Yv, Mv):.3f}   dialogue loss "
          f"{loss(m, Xf, Yf, Mf):.3f}   held-out answers {correct} of 4")


report("base model", base)
STEPS, RATE = 600, 0.3
plain = train({k: v.copy() for k, v in base.items()}, Xf, Yf, Mf, steps=STEPS, learning_rate=RATE)
report("tuned on dialogues only", plain)


def mixed_data(share_of_narrative):
    """Return X, Y, mask for a training set in which about `share_of_narrative` of the
    rows drawn by train() are narrative windows and the rest are dialogue windows."""
    wanted_dialogue_rows = len(Yn) * (1 - share_of_narrative) / share_of_narrative
    copies = max(1, round(wanted_dialogue_rows / len(Yf)))
    X = np.concatenate([np.tile(Xf, (copies, 1)), Xn])
    Y = np.concatenate([np.tile(Yf, copies), Yn])
    mask = np.concatenate([np.tile(Mf, copies), Mn])
    return X, Y, mask


for share in (0.1, 0.5, 0.9):
    Xm, Ym, Mm = mixed_data(share)
    mixed = train({k: v.copy() for k, v in base.items()}, Xm, Ym, Mm, steps=STEPS, learning_rate=RATE)
    report(f"tuned, {share:.0%} narrative mixed in", mixed)
```

```text
base model                   narrative loss 0.640   dialogue loss 2.551   held-out answers 0 of 4
tuned on dialogues only      narrative loss 1.201   dialogue loss 0.008   held-out answers 4 of 4
tuned, 10% narrative mixed in narrative loss 0.664   dialogue loss 0.016   held-out answers 4 of 4
tuned, 50% narrative mixed in narrative loss 0.637   dialogue loss 0.067   held-out answers 2 of 4
tuned, 90% narrative mixed in narrative loss 0.632   dialogue loss 0.367   held-out answers 0 of 4
```

With dialogues only, the model answers all four held-out questions and its narrative loss nearly doubles. With 10% narrative in the mix, it still answers all four and the narrative loss stays at 0.664, close to the base model's 0.640. So a small share of general data removes most of the forgetting at almost no cost.

More is not better. At 50% the dialogue loss is higher and only two held-out answers are right; at 90% the model has had too few dialogue updates in 600 steps to learn the format at all. The narrative loss at 50% and 90% even falls slightly below the base model's, because the model is simply continuing its pretraining.

The share is therefore a dial with two failure ends, and the right setting depends on how long you train: with more steps, the 50% mix would learn the dialogues too. In real instruction tuning the same dial exists, the "general data" is usually a broad mixture of other tasks and ordinary text, and the measurement is the same pair of numbers: held-out quality on the new behaviour, and the evals of what the base model could already do.

</details>
