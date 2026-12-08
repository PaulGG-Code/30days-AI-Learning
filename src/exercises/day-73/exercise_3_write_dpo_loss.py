"""
Lesson 73, Exercise 3: Write the DPO loss and its gradient

The lesson's toy world, rater and comparisons are set up for you. The DPO loss
function returns a placeholder and the training step pushes nothing, so the
"trained" policy is still the starting policy. Fill in the two TODOs.
"""
import numpy as np

rng = np.random.default_rng(0)

# --- The world and the rater, exactly as in lesson 72 -----------------------------------
IDEAL_LENGTH = np.array([2, 4, 5])
CONTENT = ["wrong", "vague", "correct"]
content = np.repeat(np.arange(3), 10)
length = np.tile(np.arange(1, 11), 3)
N_REPLIES = len(content)
short = np.maximum(0, IDEAL_LENGTH[:, None] - length[None, :])
over = np.maximum(0, length[None, :] - IDEAL_LENGTH[:, None])
true_quality = np.array([-2.0, 0.0, 2.0])[content][None, :] - 1.0 * short - 0.5 * over
rater_taste = true_quality + 1.0 * np.minimum(over, 3) - 1.0 * np.maximum(over - 3, 0)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


start_logits = np.array([-1.0, 0.3, 1.0])[content][None, :] - 0.9 * np.abs(length[None, :] - IDEAL_LENGTH[:, None])
start_policy = softmax(start_logits)            # also the frozen REFERENCE model for DPO
knob_features = np.column_stack([np.eye(3)[content], length / 3.0])     # (30 replies, 4 knobs)


def policy_from(knobs):
    return softmax(start_logits + knobs @ knob_features.T)


def measure(policy):
    """True quality, extra length, KL from the start, and how often a fresh rater prefers it."""
    quality = (policy * true_quality).sum(axis=1).mean()
    extra = (policy * (length[None, :] - IDEAL_LENGTH[:, None])).sum(axis=1).mean()
    kl = (policy * (np.log(policy + 1e-12) - np.log(start_policy))).sum(axis=1).mean()
    gap = rater_taste[:, :, None] - rater_taste[:, None, :]
    wins = (policy[:, :, None] * start_policy[:, None, :] / (1 + np.exp(-gap))).sum(axis=(1, 2)).mean()
    return quality, extra, kl, wins


# --- The comparisons (same random draws as lesson 72, so the same data) ---------------------
n = 4000
prompts = rng.integers(0, 3, n)
a = np.array([rng.choice(N_REPLIES, p=start_policy[p]) for p in prompts])
b = np.array([rng.choice(N_REPLIES, p=start_policy[p]) for p in prompts])
keep = a != b
prompts, a, b = prompts[keep], a[keep], b[keep]
a_wins = rng.random(len(a)) < 1 / (1 + np.exp(-(rater_taste[prompts, a] - rater_taste[prompts, b])))
winners, losers = np.where(a_wins, a, b), np.where(a_wins, b, a)
print(f"{len(prompts)} (prompt, preferred, rejected) triples")

# --- B. DPO ------------------------------------------------------------------------------------
def dpo_loss(logp_w, logp_l, ref_logp_w, ref_logp_l, beta):
    """The DPO loss for a batch of triples. logp_w / logp_l: the policy's log-probability
    of the preferred / rejected reply. ref_*: the same from the frozen reference model."""
    # TODO 1: compute
    #     margin = beta * ((logp_w - ref_logp_w) - (logp_l - ref_logp_l))
    # and return -log(sigmoid(margin)), where sigmoid(x) = 1 / (1 + exp(-x)).
    return np.full(len(logp_w), np.log(2.0))               # placeholder: "no opinion"


def train_dpo(beta, steps=1500, batch=128, seed=1):
    r = np.random.default_rng(seed)
    knobs = np.zeros((3, 4))
    # The gradient below is proportional to beta, and the knobs it must reach to 1 / beta,
    # so plain gradient descent needs a step of 1 / beta**2 to train every beta equally far.
    # (Adam, which real training uses, rescales its steps and needs no such care.)
    learning_rate = 0.3 / beta ** 2
    ref_logp = np.log(start_policy)                        # computed once: the reference is frozen
    losses = []
    for _ in range(steps):
        i = r.integers(0, len(prompts), batch)             # a mini-batch of triples
        p, win, lose = prompts[i], winners[i], losers[i]
        logp = np.log(policy_from(knobs))
        margin = beta * ((logp[p, win] - ref_logp[p, win]) - (logp[p, lose] - ref_logp[p, lose]))
        losses.append(dpo_loss(logp[p, win], logp[p, lose], ref_logp[p, win], ref_logp[p, lose], beta).mean())
        # Gradient. d(loss)/d(margin) = -(1 - sigmoid(margin)). And for two replies to the
        # SAME prompt, logp_w - logp_l = logit_w - logit_l (the softmax's normaliser cancels),
        # so the margin's gradient at the logits is +beta on the winner and -beta on the loser.
        # TODO 2: the size of the push is beta * (1 - sigmoid(margin)): large when the
        # policy still has this pair the wrong way round, near 0 when it already agrees.
        push = np.zeros(batch)                             # placeholder: no learning
        grad = np.zeros_like(start_logits)
        np.add.at(grad, (p, win), push)                    # raise the preferred reply
        np.add.at(grad, (p, lose), -push)                  # lower the rejected reply
        knobs += learning_rate * (grad @ knob_features) / batch      # = descent on the loss
    return policy_from(knobs), losses


def row(name, policy):
    quality, extra, kl, wins = measure(policy)
    print(f"    {name:<32} {quality:>12.2f}   {extra:>+12.2f}   {kl:>13.2f}   {wins:>15.1%}")


HEADER = "    method                           true quality   extra length   KL from start   rater prefers it"
HEADER = "    method                           true quality   extra length   KL from start   rater prefers it"

print("\nA check by hand: logp_w=-12, logp_l=-9, ref_logp_w=-14, ref_logp_l=-8, beta=0.1")
check = dpo_loss(np.array([-12.0]), np.array([-9.0]), np.array([-14.0]), np.array([-8.0]), 0.1)[0]
print(f"    loss = {check:.3f}   (expected 0.554)")

print("\n" + HEADER)
row("starting policy", start_policy)
dpo_policy, dpo_losses = train_dpo(beta=1.0)
row("DPO, beta 1", dpo_policy)
print(f"DPO loss: first step {dpo_losses[0]:.3f}, last 100 steps {np.mean(dpo_losses[-100:]):.3f}")
