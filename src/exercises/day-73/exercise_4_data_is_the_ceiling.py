"""
Lesson 73, Exercise 4: The data is the ceiling

The same toy world, with both training methods wrapped in functions that take a
set of comparisons. You will make three versions of the preference data (from a
careful rater, from the lesson's biased rater, and from the biased rater with a
share of careless labels) and train DPO and the reward-model pipeline on each.
"""
import numpy as np

# --- The world, as in the lesson -------------------------------------------------------------
IDEAL_LENGTH = np.array([2, 4, 5])
content = np.repeat(np.arange(3), 10)
length = np.tile(np.arange(1, 11), 3)
N_REPLIES = len(content)
short = np.maximum(0, IDEAL_LENGTH[:, None] - length[None, :])
over = np.maximum(0, length[None, :] - IDEAL_LENGTH[:, None])
true_quality = np.array([-2.0, 0.0, 2.0])[content][None, :] - 1.0 * short - 0.5 * over
biased_taste = true_quality + 1.0 * np.minimum(over, 3) - 1.0 * np.maximum(over - 3, 0)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


start_logits = np.array([-1.0, 0.3, 1.0])[content][None, :] - 0.9 * np.abs(length[None, :] - IDEAL_LENGTH[:, None])
start_policy = softmax(start_logits)
knob_features = np.column_stack([np.eye(3)[content], length / 3.0])
rm_features = np.zeros((3, N_REPLIES, 5))
rm_features[:, np.arange(N_REPLIES), content] = 1
rm_features[:, :, 3], rm_features[:, :, 4] = short, over


def policy_from(knobs):
    return softmax(start_logits + knobs @ knob_features.T)


def sample(policy, p, r):
    cumulative = np.cumsum(policy[p], axis=1)
    return np.minimum((cumulative < r.random(len(p))[:, None]).sum(axis=1), N_REPLIES - 1)


def collect(taste, careless_share, n=4000, seed=0):
    """Comparisons of replies from the starting policy, judged by a rater with the
    given taste table. A careless label is a coin flip that ignores the replies."""
    r = np.random.default_rng(seed)
    p = r.integers(0, 3, n)
    a, b = sample(start_policy, p, r), sample(start_policy, p, r)
    a_wins = r.random(n) < 1 / (1 + np.exp(-(taste[p, a] - taste[p, b])))
    # TODO 1: make a share of the labels careless. Draw a boolean array that is True
    # with probability careless_share, and where it is True replace a_wins with a
    # coin flip (r.random(n) < 0.5). Until then, careless_share has no effect.
    keep = a != b
    return p[keep], np.where(a_wins, a, b)[keep], np.where(a_wins, b, a)[keep]


def train_dpo(triples, beta=1.0, steps=1500, batch=128, seed=1):
    p_all, w_all, l_all = triples
    r = np.random.default_rng(seed)
    knobs, ref_logp = np.zeros((3, 4)), np.log(start_policy)
    for _ in range(steps):
        i = r.integers(0, len(p_all), batch)
        p, win, lose = p_all[i], w_all[i], l_all[i]
        logp = np.log(policy_from(knobs))
        margin = beta * ((logp[p, win] - ref_logp[p, win]) - (logp[p, lose] - ref_logp[p, lose]))
        push = beta * (1 - 1 / (1 + np.exp(-margin)))
        grad = np.zeros_like(start_logits)
        np.add.at(grad, (p, win), push)
        np.add.at(grad, (p, lose), -push)
        knobs += (0.3 / beta ** 2) * (grad @ knob_features) / batch
    return policy_from(knobs)


def train_reward_model_then_rl(triples, kl_weight=1.0, steps=1500, batch=128, seed=1):
    p_all, w_all, l_all = triples
    diff = rm_features[p_all, w_all] - rm_features[p_all, l_all]
    w = np.zeros(5)
    for _ in range(500):
        w += ((1 - 1 / (1 + np.exp(-(diff @ w))))[:, None] * diff).mean(axis=0)
    reward_table = rm_features @ w
    r = np.random.default_rng(seed)
    knobs, baseline = np.zeros((3, 4)), np.zeros(3)
    for _ in range(steps):
        policy = policy_from(knobs)
        p = r.integers(0, 3, batch)
        reply = sample(policy, p, r)
        reward = reward_table[p, reply] - kl_weight * (np.log(policy[p, reply]) - np.log(start_policy[p, reply]))
        advantage = reward - baseline[p]
        grad = np.zeros_like(start_logits)
        np.add.at(grad, (p, reply), advantage)
        grad -= np.bincount(p.astype(int), weights=advantage, minlength=3)[:, None] * policy
        knobs += 0.1 * (grad @ knob_features) / batch
        for k in range(3):
            if (p == k).any():
                baseline[k] = 0.9 * baseline[k] + 0.1 * reward[p == k].mean()
    return policy_from(knobs)


def quality_and_length(policy):
    quality = (policy * true_quality).sum(axis=1).mean()
    extra = (policy * (length[None, :] - IDEAL_LENGTH[:, None])).sum(axis=1).mean()
    return f"{quality:>5.2f} ({extra:+.2f})"


print(f"starting policy: true quality (extra length) {quality_and_length(start_policy)}\n")
print("preference data                          DPO, beta 1      reward model + RL, KL 1")
datasets = [
    ("biased rater (the lesson's)", collect(biased_taste, 0.0)),
    # TODO 2: add four more rows:
    #   a careful rater, whose taste is true_quality itself;
    #   the biased rater with 30% careless labels, and with 60%;
    #   the biased rater with only about 100 comparisons (n=115 gives 101 usable ones).
]
for name, triples in datasets:
    print(f"{name:<38}   {quality_and_length(train_dpo(triples)):<15}  "
          f"{quality_and_length(train_reward_model_then_rl(triples))}   [{len(triples[0])} triples]")
