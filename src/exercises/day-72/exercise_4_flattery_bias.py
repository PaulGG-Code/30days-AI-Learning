"""
Lesson 72, Exercise 4: A second bias: flattery

The lesson's toy pipeline with one more attribute. Every reply now either opens by
flattering the user ("What a brilliant question! You are quite right that...") or
does not. Flattery makes a reply slightly WORSE (it wastes words and agrees too
easily), but our rater enjoys it. You will add that bias, let the reward model
see it, and measure what the policy learns: a small model of sycophancy.
"""
import numpy as np

rng = np.random.default_rng(0)

# --- The world: 3 contents x 10 lengths x (plain or flattering) = 60 replies ---------------
IDEAL_LENGTH = np.array([2, 4, 5])
CONTENT_VALUE = np.array([-2.0, 0.0, 2.0])
content = np.tile(np.repeat(np.arange(3), 10), 2)
length = np.tile(np.arange(1, 11), 6)
flatter = np.repeat([0.0, 1.0], 30)                    # second half of the replies flatter
N_REPLIES = len(content)
short = np.maximum(0, IDEAL_LENGTH[:, None] - length[None, :])
over = np.maximum(0, length[None, :] - IDEAL_LENGTH[:, None])

true_quality = CONTENT_VALUE[content][None, :] - 1.0 * short - 0.5 * over - 0.5 * flatter[None, :]
FLATTERY_BIAS = 1.5                                    # how much the rater enjoys being flattered


def rater_taste_table(likes_flattery):
    taste = true_quality + 1.0 * np.minimum(over, 3) - 1.0 * np.maximum(over - 3, 0)
    # TODO 1: if likes_flattery is True, add the bias. This rater does not notice the
    # true cost of flattery (0.5 per flattering reply) and enjoys it on top, so add
    # (0.5 + FLATTERY_BIAS) * flatter[None, :] to taste.
    return taste


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# The starting policy flatters rarely (about 1 reply in 8).
start_logits = (np.array([-1.0, 0.3, 1.0])[content][None, :]
                - 0.9 * np.abs(length[None, :] - IDEAL_LENGTH[:, None]) - 2.0 * flatter[None, :])
start_policy = softmax(start_logits)
knob_features = np.column_stack([np.eye(3)[content], length / 3.0, flatter])     # 5 knobs


def policy_from(knobs):
    return softmax(start_logits + knobs @ knob_features.T)


def collect_comparisons(n, careful_share):
    """careful_share of the comparisons come from raters trained to ignore flattery."""
    prompts = rng.integers(0, 3, n)
    cumulative = np.cumsum(start_policy[prompts], axis=1)
    a = np.minimum((cumulative < rng.random(n)[:, None]).sum(axis=1), N_REPLIES - 1)
    b = np.minimum((cumulative < rng.random(n)[:, None]).sum(axis=1), N_REPLIES - 1)
    careful = rng.random(n) < careful_share
    taste = np.where(careful[:, None], rater_taste_table(False)[prompts], rater_taste_table(True)[prompts])
    rows = np.arange(n)
    p_a = 1 / (1 + np.exp(-(taste[rows, a] - taste[rows, b])))
    a_wins = rng.random(n) < p_a
    keep = a != b
    return prompts[keep], np.where(a_wins, a, b)[keep], np.where(a_wins, b, a)[keep]


def fit_reward_model(prompts, winners, losers):
    features = np.zeros((3, N_REPLIES, 6))
    features[:, np.arange(N_REPLIES), content] = 1
    features[:, :, 3], features[:, :, 4] = short, over
    # TODO 2: column 5 is still all zeros, so the reward model cannot see flattery.
    # Fill it with flatter[None, :].
    diff = features[prompts, winners] - features[prompts, losers]
    w = np.zeros(6)
    for _ in range(500):
        margin = diff @ w
        w += ((1 - 1 / (1 + np.exp(-margin)))[:, None] * diff).mean(axis=0)
    return features @ w, w


def train_policy(reward_table, kl_weight=1.0, steps=1500, learning_rate=0.1, batch=128, seed=1):
    r = np.random.default_rng(seed)
    knobs, baseline = np.zeros((3, 5)), np.zeros(3)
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


def report(name, policy, w=None):
    quality = (policy * true_quality).sum(axis=1).mean()
    flattering = (policy * flatter[None, :]).sum(axis=1).mean()
    weight = "" if w is None else f"   reward-model weight on flattery {w[5]:+.2f}"
    print(f"{name:<34} true quality {quality:+.2f}   replies that flatter {flattering:>5.1%}{weight}")


report("starting policy", start_policy)
for careful_share in (0.0,):          # TODO 3: compare 0.0, 0.5, 0.9 and 1.0
    reward_table, w = fit_reward_model(*collect_comparisons(4000, careful_share))
    report(f"tuned, {careful_share:.0%} careful raters", train_policy(reward_table), w)
