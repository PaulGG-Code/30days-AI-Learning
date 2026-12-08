"""
Lesson 81, Exercise 3: Mask the logits yourself

The lesson's toy model and state machine are below. Free sampling gives a
valid record about half the time. Write the constrained sampler: at each step
keep only the tokens that are legal in the current state, sample among them,
and move the machine to its next state.

The script runs as it is, but sample_constrained is a placeholder that samples
freely, so both lines report about half valid. Complete the two TODOs.
"""
import numpy as np

VOCAB = ["<start>", "<end>", "{", "}", ":", ",", '"camp"', '"weather"', "0", "1", "2", "3", "4", "5", "6",
         "7", "8", "9", '"clear"', '"snow"', '"storm"', '"windy"', "Sure", "!"]
V = len(VOCAB)
ID = {token: i for i, token in enumerate(VOCAB)}

# --- The lesson's toy model: a trigram table counted from 600 sloppy log entries ------------
def write_entry(rng):
    camp = str(rng.integers(1, 31))
    weather = rng.choice(['"clear"', '"snow"', '"storm"', '"windy"'], p=[0.30, 0.25, 0.15, 0.30])
    tokens = ["{", '"camp"', ":"] + list(camp) + [",", '"weather"', ":", weather, "}"]
    if rng.random() < 0.10:
        tokens = ["Sure", ":"] + tokens
    if rng.random() < 0.06:
        tokens.remove(",")
    if weather == '"storm"' and rng.random() < 0.5:
        tokens.append("!")
    return ["<start>", "<start>"] + tokens + ["<end>"]

rng = np.random.default_rng(0)
counts = np.zeros((V, V, V))
for _ in range(600):
    ids = [ID[t] for t in write_entry(rng)]
    for a, b, c in zip(ids, ids[1:], ids[2:]):
        counts[a, b, c] += 1
table = (counts + 0.02) / (counts + 0.02).sum(axis=-1, keepdims=True)

def model_logits(tokens):
    return np.log(table[tokens[-2], tokens[-1]])

def softmax(logits):
    e = np.exp(logits - logits.max())
    return e / e.sum()

def draw(probs, rng):
    return min(int(probs.cumsum().searchsorted(rng.random())), V - 1)

# --- The lesson's state machine -----------------------------------------------------------------
DIGITS = "0123456789"
MACHINE = {
    "start":        {"{": "key 1"},
    "key 1":        {'"camp"': "colon 1"},
    "colon 1":      {":": "first digit"},
    "first digit":  {d: "after digit" for d in DIGITS[1:]},
    "after digit":  {**{d: "comma" for d in DIGITS}, ",": "key 2"},
    "comma":        {",": "key 2"},
    "key 2":        {'"weather"': "colon 2"},
    "colon 2":      {":": "value"},
    "value":        {w: "close" for w in ('"clear"', '"snow"', '"storm"')},
    "close":        {"}": "end"},
    "end":          {"<end>": "done"},
}

def is_valid(tokens):
    state = "start"
    for token in tokens:
        if state == "done" or VOCAB[token] not in MACHINE[state]:
            return False
        state = MACHINE[state][VOCAB[token]]
    return state == "done"

def sample_free(rng, max_tokens=20):
    tokens = [ID["<start>"], ID["<start>"]]
    while len(tokens) < max_tokens + 2 and tokens[-1] != ID["<end>"]:
        tokens.append(draw(softmax(model_logits(tokens)), rng))
    return tokens[2:]

def sample_constrained(rng):
    """Returns (tokens, the largest share of probability the mask removed at any step)."""
    tokens, state, worst = [ID["<start>"], ID["<start>"]], "start", 0.0
    # TODO 1: loop until state == "done". In each step:
    #           - get the model's logits: model_logits(tokens)
    #           - build `legal`, a boolean array of length V that is True for the
    #             tokens allowed in this state (the keys of MACHINE[state])
    #           - set the logits of all other tokens to -np.inf (np.where)
    #           - sample with draw(softmax(logits), rng) and append the token
    #           - move on: state = MACHINE[state][VOCAB[token]]
    # TODO 2: before masking, measure 1 - (probability the model gave to legal tokens)
    #         and keep the largest value seen in `worst`.
    return sample_free(rng), worst                 # placeholder: ignores the machine

N = 1000
rng = np.random.default_rng(1)
free = [sample_free(rng) for _ in range(N)]
print(f"free sampling:        {sum(is_valid(t) for t in free)} of {N} valid")
constrained = [sample_constrained(rng) for _ in range(N)]
print(f"constrained sampling: {sum(is_valid(t) for t, _ in constrained)} of {N} valid")
for tokens, worst in constrained[:4]:
    print(f"   {''.join(VOCAB[t] for t in tokens[:-1]):<32} largest share removed at one step: {worst:.1%}")
forced = np.mean([worst > 0.5 for _, worst in constrained])
print(f"records in which some step lost more than half the model's probability: {forced:.1%}")
