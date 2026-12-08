"""
Lesson 73 Example: Direct preference optimisation (DPO) next to lesson 72's pipeline

Same toy world, same simulated rater and the SAME 3,459 comparisons as lesson 72.
Two ways to turn those comparisons into a better policy:

  A. Lesson 72's two stages: fit a reward model, then policy-gradient training
     against it with a KL penalty.
  B. DPO: one supervised loss on (prompt, preferred, rejected) triples, comparing
     the policy's log-probabilities with those of a frozen reference copy.

The file prints the quality each reaches, how each behaves as its "leash" setting
changes, and how much each varies from one random seed to the next.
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

# --- A. Lesson 72: reward model, then policy gradient ----------------------------------------
features = np.zeros((3, N_REPLIES, 5))
features[:, np.arange(N_REPLIES), content] = 1
features[:, :, 3], features[:, :, 4] = short, over
diff = (features[prompts, winners] - features[prompts, losers])[:int(0.8 * len(prompts))]
w = np.zeros(5)
for _ in range(500):
    w += ((1 - 1 / (1 + np.exp(-(diff @ w))))[:, None] * diff).mean(axis=0)
reward_table = features @ w


def train_rlhf(kl_weight, steps=1500, learning_rate=0.1, batch=128, seed=1):
    r = np.random.default_rng(seed)
    knobs, baseline = np.zeros((3, 4)), np.zeros(3)
    for _ in range(steps):
        policy = policy_from(knobs)
        p = r.integers(0, 3, batch)
        cumulative = np.cumsum(policy[p], axis=1)
        reply = np.minimum((cumulative < r.random(batch)[:, None]).sum(axis=1), N_REPLIES - 1)
        reward = reward_table[p, reply] - kl_weight * (np.log(policy[p, reply]) - np.log(start_policy[p, reply]))
        advantage = reward - baseline[p]
        grad = np.zeros_like(start_logits)
        np.add.at(grad, (p, reply), advantage)
        grad -= np.bincount(p.astype(int), weights=advantage, minlength=3)[:, None] * policy
        knobs += learning_rate * (grad @ knob_features) / batch
        for k in range(3):
            if (p == k).any():
                baseline[k] = 0.9 * baseline[k] + 0.1 * reward[p == k].mean()
    return policy_from(knobs)


# --- B. DPO ------------------------------------------------------------------------------------
def dpo_loss(logp_w, logp_l, ref_logp_w, ref_logp_l, beta):
    """The DPO loss for a batch of triples. logp_w / logp_l: the policy's log-probability
    of the preferred / rejected reply. ref_*: the same from the frozen reference model."""
    margin = beta * ((logp_w - ref_logp_w) - (logp_l - ref_logp_l))
    return -np.log(1 / (1 + np.exp(-margin)))             # -log(sigmoid(margin))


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
        push = beta * (1 - 1 / (1 + np.exp(-margin)))
        grad = np.zeros_like(start_logits)
        np.add.at(grad, (p, win), push)                    # raise the preferred reply
        np.add.at(grad, (p, lose), -push)                  # lower the rejected reply
        knobs += learning_rate * (grad @ knob_features) / batch      # = descent on the loss
    return policy_from(knobs), losses


def row(name, policy):
    quality, extra, kl, wins = measure(policy)
    print(f"    {name:<32} {quality:>12.2f}   {extra:>+12.2f}   {kl:>13.2f}   {wins:>15.1%}")


HEADER = "    method                           true quality   extra length   KL from start   rater prefers it"
print("\nSide by side:")
print(HEADER)
row("starting policy", start_policy)
row("reward model + RL, no penalty", train_rlhf(kl_weight=0.0))
row("reward model + RL, KL weight 1", train_rlhf(kl_weight=1.0))
dpo_policy, dpo_losses = train_dpo(beta=1.0)
row("DPO, beta 1", dpo_policy)
print(f"DPO loss: {dpo_losses[0]:.3f} at the first step (log 2 = 0.693), "
      f"{np.mean(dpo_losses[-100:]):.3f} averaged over the last 100")

# DPO trained no reward model, yet it contains one: beta * log(policy / reference).
implicit_reward = 1.0 * (np.log(dpo_policy) - np.log(start_policy))
for name, table in (("lesson 72's reward model", reward_table), ("DPO's implicit reward", implicit_reward)):
    agree = (table[prompts, winners] > table[prompts, losers]).mean()
    print(f"{name} ranks the preferred reply higher in {agree:.1%} of the triples")
print(f"Replies generated and scored during training: reward model + RL {1500 * 128:,}, DPO 0")

print("\nThe leash dial of each method (setting 1 is in the table above):")
print(HEADER)
for setting in (0.1, 0.3, 3.0):
    row(f"reward model + RL, KL weight {setting}", train_rlhf(kl_weight=setting))
for setting in (0.1, 0.3, 3.0):
    row(f"DPO, beta {setting}", train_dpo(beta=setting)[0])

print("\nFour random seeds each (true quality: lowest, highest):")
for name, run in (("reward model + RL, KL weight 1", lambda s: train_rlhf(1.0, seed=s)),
                  ("DPO, beta 1", lambda s: train_dpo(1.0, seed=s)[0])):
    qualities = [measure(run(s))[0] for s in range(1, 5)]
    print(f"    {name:<32} {min(qualities):.3f}, {max(qualities):.3f}")

how_to = int(dpo_policy[1].argmax())
print(f"\nDPO's most likely reply to a 'how-to' prompt (it needs length 4): "
      f"{CONTENT[content[how_to]]}, length {length[how_to]} (probability {dpo_policy[1, how_to]:.2f})")
