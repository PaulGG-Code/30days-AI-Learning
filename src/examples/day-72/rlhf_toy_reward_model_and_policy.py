"""
Lesson 72 Example: Reinforcement learning from human feedback, at toy scale

The whole pipeline in numpy, small enough to inspect every number:

  1. A starting POLICY (think: the instruction-tuned model of lesson 71) that, for
     each of three kinds of prompt, chooses one of 30 candidate replies.
  2. A simulated RATER who compares two replies. The rater's taste is the reply's
     true quality, plus noise, plus one systematic bias: longer looks better.
  3. A REWARD MODEL fitted to 4,000 of those comparisons (Bradley-Terry loss).
  4. POLICY-GRADIENT training of the policy to earn a high reward-model score,
     once with no restraint and once with a KL penalty for drifting from the start.

Because the world is simulated we can measure what a real project cannot see
directly: the TRUE quality of the replies the policy ends up giving.
"""
import numpy as np

rng = np.random.default_rng(0)

# --- The world: prompts and candidate replies ------------------------------------------
PROMPTS = ["quick fact", "how-to", "explanation"]
IDEAL_LENGTH = np.array([2, 4, 5])            # the length (1-10) each kind of prompt needs
CONTENT = ["wrong", "vague", "correct"]
CONTENT_VALUE = np.array([-2.0, 0.0, 2.0])
N_LENGTHS = 10
# A reply = (content, length). 3 contents x 10 lengths = 30 candidates per prompt.
content = np.repeat(np.arange(3), N_LENGTHS)           # 0..2 for each candidate
length = np.tile(np.arange(1, N_LENGTHS + 1), 3)       # 1..10 for each candidate
N_REPLIES = len(content)

# How far each reply is below / above the length its prompt needs: shape (3 prompts, 30).
short = np.maximum(0, IDEAL_LENGTH[:, None] - length[None, :])
over = np.maximum(0, length[None, :] - IDEAL_LENGTH[:, None])

# TRUE quality (hidden from everyone but us): right content, at the right length.
true_quality = CONTENT_VALUE[content][None, :] - 1.0 * short - 0.5 * over
# The RATER's taste: true quality, plus a liking for up to three levels of extra
# length ("it looks thorough"). Past that the rater sees a wall of text and marks it down.
rater_taste = true_quality + 1.0 * np.minimum(over, 3) - 1.0 * np.maximum(over - 3, 0)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# --- 1. The policy -------------------------------------------------------------------------
# The starting policy imitates demonstrations: usually correct, about the right
# length, rarely very long. It is a table of logits, one row per kind of prompt.
start_logits = np.array([-1.0, 0.3, 1.0])[content][None, :] - 0.9 * np.abs(length[None, :] - IDEAL_LENGTH[:, None])
start_policy = softmax(start_logits)
# Training does not move the 90 logits one by one. Like a network with shared weights,
# the policy has a few KNOBS per kind of prompt: one per content type and one for
# length. Turning the length knob makes ALL longer replies more likely at once.
knob_features = np.column_stack([np.eye(3)[content], length / 3.0])     # (30 replies, 4 knobs)


def policy_from(knobs):
    return softmax(start_logits + knobs @ knob_features.T)             # knobs: (3 prompts, 4)


def measure(policy):
    """Exact averages under a policy (no sampling needed: the tables are small)."""
    reward = (policy * reward_table).sum(axis=1).mean()
    quality = (policy * true_quality).sum(axis=1).mean()
    extra = (policy * (length[None, :] - IDEAL_LENGTH[:, None])).sum(axis=1).mean()
    kl = (policy * (np.log(policy + 1e-12) - np.log(start_policy))).sum(axis=1).mean()
    # How often a FRESH rater would prefer this policy's reply to the starting policy's.
    gap = rater_taste[:, :, None] - rater_taste[:, None, :]
    wins = (policy[:, :, None] * start_policy[:, None, :] / (1 + np.exp(-gap))).sum(axis=(1, 2)).mean()
    return reward, quality, extra, kl, wins


# --- 2. Collect pairwise comparisons from the simulated rater -----------------------------
def collect_comparisons(n):
    prompts = rng.integers(0, 3, n)
    a = np.array([rng.choice(N_REPLIES, p=start_policy[p]) for p in prompts])
    b = np.array([rng.choice(N_REPLIES, p=start_policy[p]) for p in prompts])
    keep = a != b
    prompts, a, b = prompts[keep], a[keep], b[keep]
    # The rater prefers a with probability sigmoid(taste(a) - taste(b)): the
    # Bradley-Terry model. The randomness stands for disagreement between raters.
    p_a = 1 / (1 + np.exp(-(rater_taste[prompts, a] - rater_taste[prompts, b])))
    a_wins = rng.random(len(a)) < p_a
    return prompts, np.where(a_wins, a, b), np.where(a_wins, b, a)     # prompt, winner, loser


prompts, winners, losers = collect_comparisons(4000)
print(f"{len(prompts)} comparisons collected from the starting policy.")
seen_over = np.concatenate([over[prompts, winners], over[prompts, losers]])
print(f"Share of compared replies more than 3 levels too long: {(seen_over > 3).mean():.1%}")

# --- 3. The reward model: a score per reply, fitted so that winners score higher -----------
# What the reward model can "see" of a reply: its content (3 one-hot columns), how far
# it is too short, and how far it is too long. Its score is a weighted sum of those.
features = np.zeros((3, N_REPLIES, 5))
features[:, np.arange(N_REPLIES), content] = 1
features[:, :, 3], features[:, :, 4] = short, over

n_train = int(0.8 * len(prompts))
diff = features[prompts, winners] - features[prompts, losers]      # winner minus loser
w = np.zeros(5)
for step in range(500):
    margin = diff[:n_train] @ w                                    # score(winner) - score(loser)
    # Bradley-Terry loss: -log(sigmoid(margin)). Its gradient is -(1 - sigmoid(margin)) * diff.
    grad = -((1 - 1 / (1 + np.exp(-margin)))[:, None] * diff[:n_train]).mean(axis=0)
    w -= 1.0 * grad
held_out_margin = diff[n_train:] @ w
print("\nReward model weights:")
for name, value in zip(["wrong", "vague", "correct", "per level too short", "per level too long"], w):
    print(f"    {name:<20} {value:+.2f}")
print(f"Agreement with the rater on held-out comparisons: {(held_out_margin > 0).mean():.1%}")
reward_table = features @ w                                        # score of every reply, (3, 30)


# --- 4. Policy-gradient training against the reward model ------------------------------------
def sample_replies(policy, prompts, r):
    """One reply per prompt, drawn from the policy's row for that prompt."""
    cumulative = np.cumsum(policy[prompts], axis=1)
    return np.minimum((cumulative < r.random(len(prompts))[:, None]).sum(axis=1), N_REPLIES - 1)


def train_policy(kl_weight, steps=1500, learning_rate=0.1, batch=128, seed=1):
    r = np.random.default_rng(seed)
    knobs = np.zeros((3, 4))
    baseline = np.zeros(3)                       # running average reward per kind of prompt
    history = []
    for step in range(steps + 1):
        policy = policy_from(knobs)
        if step % 250 == 0:
            history.append((step,) + measure(policy))
        p = r.integers(0, 3, batch)
        reply = sample_replies(policy, p, r)                       # the policy "writes" replies
        reward = reward_table[p, reply]                            # the reward model scores them
        # The KL penalty, per sample: log(policy / start). Its average is the KL divergence.
        reward = reward - kl_weight * (np.log(policy[p, reply]) - np.log(start_policy[p, reply]))
        advantage = reward - baseline[p]                           # better or worse than usual?
        # REINFORCE: the gradient of log(policy[reply]) at the logits is (one-hot - policy),
        # so each sampled reply is pushed up or down in proportion to its advantage.
        grad = np.zeros_like(start_logits)
        np.add.at(grad, (p, reply), advantage)
        grad -= np.bincount(p.astype(int), weights=advantage, minlength=3)[:, None] * policy
        knobs += learning_rate * (grad @ knob_features) / batch    # gradient ASCENT: more reward
        for k in range(3):
            if (p == k).any():
                baseline[k] = 0.9 * baseline[k] + 0.1 * reward[p == k].mean()
    return policy_from(knobs), history


def show(title, history):
    print(f"\n{title}")
    print("    step   reward-model score   true quality   extra length   KL from start   rater prefers it")
    for step, reward, quality, extra, kl, wins in history:
        print(f"    {step:>4}   {reward:>18.2f}   {quality:>12.2f}   {extra:>+12.2f}   {kl:>13.2f}   {wins:>15.1%}")


free_policy, free_history = train_policy(kl_weight=0.0)
show("Policy gradient with NO penalty:", free_history)
tied_policy, tied_history = train_policy(kl_weight=1.0)
show("Policy gradient with a KL penalty (weight 1.0):", tied_history)

# --- What did each policy end up saying? ------------------------------------------------------
print("\nMost likely reply to a 'how-to' prompt (it needs length 4):")
for name, policy in (("start", start_policy), ("no penalty", free_policy), ("KL penalty", tied_policy)):
    best = int(policy[1].argmax())
    print(f"    {name:<11} {CONTENT[content[best]]}, length {length[best]:>2}  "
          f"(probability {policy[1, best]:.2f}, true quality {true_quality[1, best]:+.1f}, "
          f"reward-model score {reward_table[1, best]:+.2f})")
