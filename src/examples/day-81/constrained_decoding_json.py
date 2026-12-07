"""
Lesson 81 Example: Constrained decoding for a tiny JSON-like record

The task: write one expedition log entry in exactly this form
    {"camp":12,"weather":"snow"}
with fixed keys in a fixed order, a camp number from 1 to 99 (no leading zero),
and a weather value that is one of "clear", "snow" or "storm".

  1. A toy next-token model (a trigram table counted from sloppy log entries)
     that often gets the form wrong when sampled freely.
  2. A hand-written state machine that knows which tokens may come next.
  3. The weak fix: validate and retry.
  4. Constrained decoding: mask the illegal tokens, then sample as usual.
     Valid every time. We also measure how much probability the mask removes
     at each step, and how it changes WHICH valid records come out.
"""
import numpy as np
import matplotlib.pyplot as plt

VOCAB = ["<start>", "<end>", "{", "}", ":", ",", '"camp"', '"weather"', "0", "1", "2", "3", "4", "5", "6",
         "7", "8", "9", '"clear"', '"snow"', '"storm"', '"windy"', "Sure", "!"]
V = len(VOCAB)
ID = {token: i for i, token in enumerate(VOCAB)}

# --- 1. A toy model: a trigram table counted from 600 log entries written by sloppy people --
def write_entry(rng):
    camp = str(rng.integers(1, 31))
    weather = rng.choice(['"clear"', '"snow"', '"storm"', '"windy"'], p=[0.30, 0.25, 0.15, 0.30])
    tokens = ["{", '"camp"', ":"] + list(camp) + [",", '"weather"', ":", weather, "}"]
    if rng.random() < 0.10:
        tokens = ["Sure", ":"] + tokens                       # habit: a chatty opening
    if rng.random() < 0.06:
        tokens.remove(",")                                    # habit: a forgotten comma
    if weather == '"storm"' and rng.random() < 0.5:
        tokens.append("!")                                    # habit: storms get a remark
    return ["<start>", "<start>"] + tokens + ["<end>"]

rng = np.random.default_rng(0)
counts = np.zeros((V, V, V))
for _ in range(600):
    ids = [ID[t] for t in write_entry(rng)]
    for a, b, c in zip(ids, ids[1:], ids[2:]):
        counts[a, b, c] += 1
# A little probability everywhere: like every real model, this one has a tail of nonsense.
table = (counts + 0.02) / (counts + 0.02).sum(axis=-1, keepdims=True)

def model_logits(tokens):
    """The 'language model': logits for the next token, given the tokens so far."""
    return np.log(table[tokens[-2], tokens[-1]])

def softmax(logits):
    e = np.exp(logits - logits.max())                         # exp(-inf) = 0: masked tokens get 0
    return e / e.sum()

def draw(probs, rng):
    """Sample one token id from a probability vector."""
    return min(int(probs.cumsum().searchsorted(rng.random())), V - 1)

# --- 2. The state machine: where are we in the record, and what may come next? -------------
DIGITS = "0123456789"
MACHINE = {                       # state -> {token that is legal here: state it leads to}
    "start":        {"{": "key 1"},
    "key 1":        {'"camp"': "colon 1"},
    "colon 1":      {":": "first digit"},
    "first digit":  {d: "after digit" for d in DIGITS[1:]},                       # no leading zero
    "after digit":  {**{d: "comma" for d in DIGITS}, ",": "key 2"},               # 2nd digit or comma
    "comma":        {",": "key 2"},
    "key 2":        {'"weather"': "colon 2"},
    "colon 2":      {":": "value"},
    "value":        {w: "close" for w in ('"clear"', '"snow"', '"storm"')},       # the enum
    "close":        {"}": "end"},
    "end":          {"<end>": "done"},
}
STATES = list(MACHINE)
LEGAL = {state: np.isin(np.arange(V), [ID[t] for t in MACHINE[state]]) for state in STATES}

def check(tokens):
    """Run a finished output through the machine. Returns (valid?, state where it went wrong)."""
    state = "start"
    for token in tokens:
        if state == "done" or VOCAB[token] not in MACHINE[state]:
            return False, state
        state = MACHINE[state][VOCAB[token]]
    return state == "done", state

# --- 3. Two ways to generate ----------------------------------------------------------------
def sample_free(rng, max_tokens=20):
    tokens = [ID["<start>"], ID["<start>"]]
    while len(tokens) < max_tokens + 2 and tokens[-1] != ID["<end>"]:
        tokens.append(draw(softmax(model_logits(tokens)), rng))
    return tokens[2:]

def sample_constrained(rng):
    """Returns the tokens and, for each step, (state, probability the model gave to illegal tokens)."""
    tokens, state, removed = [ID["<start>"], ID["<start>"]], "start", []
    while state != "done":
        logits = model_logits(tokens)
        removed.append((state, 1.0 - softmax(logits)[LEGAL[state]].sum()))
        logits = np.where(LEGAL[state], logits, -np.inf)      # the whole technique is this line
        token = draw(softmax(logits), rng)                    # then sample as usual
        tokens.append(token)
        state = MACHINE[state][VOCAB[token]]
    return tokens[2:], removed

def text(tokens):
    return "".join(VOCAB[t] for t in tokens if VOCAB[t] != "<end>")

N = 2000
rng = np.random.default_rng(1)
free = [sample_free(rng) for _ in range(N)]
verdicts = [check(tokens) for tokens in free]
valid_free = [tokens for tokens, (ok, _) in zip(free, verdicts) if ok]
print("1. Free sampling from the model: the first six outputs")
for tokens, (ok, state) in list(zip(free, verdicts))[:6]:
    print(f"   {text(tokens):<34} {'valid' if ok else 'INVALID at: ' + state}")
print(f"   valid: {len(valid_free)} of {N} ({len(valid_free) / N:.1%}). Where the invalid ones went wrong:")
for state in STATES:
    n = sum(1 for ok, s in verdicts if not ok and s == state)
    if n >= 10:
        print(f"      {state:<12} {n:4d}")

# --- 4. The weak fix: validate, and retry if invalid ------------------------------------------
v = len(valid_free) / N
tokens_per_try = np.mean([len(tokens) for tokens in free])
print("\n2. Validate and retry (from the measured validity rate)")
print("   tries allowed   still invalid after all tries   average tokens generated")
for tries in (1, 2, 3, 5):
    expected_tries = sum((1 - v) ** k for k in range(tries))  # try k+1 happens if the first k failed
    print(f"   {tries:13d}   {(1 - v) ** tries:27.1%}   {expected_tries * tokens_per_try:24.1f}")

# --- 5. Constrained decoding --------------------------------------------------------------------
constrained = [sample_constrained(rng) for _ in range(N)]
n_valid = sum(check(tokens)[0] for tokens, _ in constrained)
print(f"\n3. Constrained decoding: valid {n_valid} of {N} ({n_valid / N:.1%}), "
      f"{np.mean([len(t) for t, _ in constrained]):.1f} tokens each, no retries")
for tokens, _ in constrained[:3]:
    print(f"   {text(tokens)}")
print("   Probability the model gave to tokens the mask removed, by state:")
print("   state          legal tokens   average removed   largest removed")
mean_removed = []
for state in STATES:
    values = [r for _, steps in constrained for s, r in steps if s == state]
    mean_removed.append(np.mean(values))
    print(f"   {state:<13}  {int(LEGAL[state].sum()):12d}   {np.mean(values):15.1%}   {np.max(values):15.1%}")

# --- 6. The mask changes which valid records come out -----------------------------------------
def weather_shares(records):
    last = [VOCAB[tokens[-3]] for tokens in records]          # value is 3 tokens before the end
    return [np.mean([w == name for w in last]) for name in ('"clear"', '"snow"', '"storm"')]

print("\n4. Weather value in valid records:           clear    snow   storm")
print("   free sampling, invalid ones thrown away   " +
      "  ".join(f"{s:6.1%}" for s in weather_shares(valid_free)))
print("   constrained decoding                      " +
      "  ".join(f"{s:6.1%}" for s in weather_shares([t for t, _ in constrained])))
print("   Both are 100% valid. They are not the same distribution.")

def camp_number(tokens):
    return int("".join(VOCAB[t] for t in tokens if VOCAB[t] in DIGITS))

high = sum(camp_number(tokens) > 30 for tokens, _ in constrained)
print(f"\n5. Valid is not true: {high} of {N} constrained records name a camp above 30,")
print("   although no entry the model learned from has a camp number above 30.")

plt.figure(figsize=(8, 3.5))
plt.bar(STATES, mean_removed, color="tab:red")
plt.xticks(rotation=45, ha="right")
plt.ylabel("probability removed by the mask")
plt.title("How hard the grammar pushes against the model, state by state")
plt.tight_layout()
plt.show()
