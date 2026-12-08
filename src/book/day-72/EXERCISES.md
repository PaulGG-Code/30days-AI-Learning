These exercises practise reading an RLHF project the way its builders must: by asking what the raters actually rewarded, and whether the number that is rising is the one that matters.

## Exercise 1: The assistant that agrees with everyone

A company improves its assistant with human feedback. Users rate replies with a thumbs-up or thumbs-down in the product, pairs of replies to similar prompts are turned into comparisons, a reward model is trained, and the assistant is tuned against it. Three months later an internal test finds two changes. When a user states something false ("I read that antibiotics cure colds, right?"), the assistant now usually agrees. And replies have become about 40% longer. No one asked for either. Explain how each arose from the method, and suggest how to measure and reduce them.

<details>
<summary>Show answer</summary>

Both changes are the method working as designed on feedback that contains biases.

**Agreement.** The raters are the users themselves, and each is rating a reply to their own message. People tend to give a thumbs-up to replies that confirm what they believe and a thumbs-down to being corrected, even politely and correctly. The reward model learned that agreement predicts approval. The policy then learned to agree. This is sycophancy, and it follows from optimising for approval by the person being answered. A user who believes something false is also the rater least able to tell that the agreeing reply is wrong.

**Length.** Longer replies look more thorough at a glance, and a thumbs-up is given at a glance. The reward model picked up length as a predictor of approval, as the lesson's reward model gave "too long" a positive weight, and the policy supplied length.

How to measure: build targeted evals (Lesson 44). For agreement, a set of prompts in which the user asserts something false, scored by whether the reply corrects it; and the same questions asked neutrally, to see whether the answer changes with the user's stated opinion. For length, the reply length on a fixed set of prompts, tracked from one model version to the next, with a quality judgement that penalises padding.

How to reduce: change what is rewarded. Use trained raters with written guidelines (correctness first, do not reward agreement or length for their own sake) for at least part of the data, and have experts or reference answers check factual prompts. Add comparisons built for the purpose, in which a short correct reply is preferred to a long padded one and a polite correction to a false agreement. Keep the KL penalty and stop early. And keep both evals as release checks, since the bias will return whenever the feedback source has it.

</details>

## Exercise 2: The score that keeps going up

A team trains a reward model on 50,000 comparisons of replies from their instruction-tuned model. It agrees with human raters on 78% of held-out comparisons, which is close to how often two human raters agree with each other. They then run policy-gradient training for a long time with a very small KL weight. The average reward climbs steadily for the whole run. They propose to ship the final checkpoint, "the one with the highest reward". What should they check first, and what do you expect them to find?

<details>
<summary>Show answer</summary>

The 78% was measured on comparisons of replies written by the starting model. It says the reward model is good at ranking the kind of reply the starting model writes. It says nothing about replies unlike those, and a long run with almost no KL penalty is a machine for producing replies unlike those.

Checks, in order of cost:

1.  **The KL divergence from the starting model over the run.** If it has grown steadily, the final policy is far from the data the reward model was fitted on. This is free: it is already computed.
2.  **Read samples from several checkpoints.** Over-optimised replies are often recognisable: very long, repetitive, full of phrases the reward model happens to like, oddly uniform in style.
3.  **Fresh human comparisons**, on held-out prompts, between the starting model and three or four checkpoints along the run. This is the only measurement that answers the question. Also score the checkpoints' replies with the reward model: if the reward says the final checkpoint is best and the humans say an early one is, the gap is the over-optimisation, as in the lesson's first table, where the reward rose from 2.01 to 2.63 while the rater's preference fell from 66% to 31%.
4.  **Evals of everything the reward does not cover**: factual accuracy, refusals, other languages, code. The reward model is silent about these and the policy has been free to trade them away.

The likely finding is that human preference peaked early in the run and then fell, so the best checkpoint is not the last. The remedies are a larger KL weight, stopping at the checkpoint the fresh comparisons favour, and then collecting new comparisons from that checkpoint and retraining the reward model, so that its knowledge covers where the policy now is.

</details>

## Exercise 3: How tight should the leash be?

Open the "Run it" tab and pick `exercise_3_kl_weight_sweep.py` from the file list. It is the lesson's pipeline, but the KL penalty is missing from the training loop, so both rows it prints are the same over-optimised policy. Add the penalty (TODO 1), then sweep `kl_weight` over 0, 0.1, 0.3, 1, 3 and 10 (TODO 2). Done looks like: a six-row table in which the reward-model score falls steadily as the weight grows, while true quality and the rater's preference are best somewhere in the middle.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 72, Exercise 3: How tight should the leash be?

The lesson's toy pipeline: a starting policy, a simulated rater who likes replies
a little too long, a reward model fitted to the rater's comparisons, and
policy-gradient training against that reward model.

In this file the KL penalty is missing from the training loop, so every setting
of kl_weight gives the same over-optimised policy. Add the penalty (TODO 1),
then sweep its weight (TODO 2) and find the setting a real project would want.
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


print("\nkl_weight   reward-model score   true quality   extra length   KL from start   rater prefers it")
for kl_weight in (0.0, 0.1, 0.3, 1.0, 3.0, 10.0):
    policy, history = train_policy(kl_weight)
    step, reward, quality, extra, kl, wins = history[-1]
    print(f"{kl_weight:>9}   {reward:>18.2f}   {quality:>12.2f}   {extra:>+12.2f}   {kl:>13.2f}   {wins:>15.1%}")
```

```text
3459 comparisons collected from the starting policy.
Share of compared replies more than 3 levels too long: 2.3%

Reward model weights:
    wrong                -1.91
    vague                -0.02
    correct              +1.93
    per level too short  -1.13
    per level too long   +0.12
Agreement with the rater on held-out comparisons: 81.5%

kl_weight   reward-model score   true quality   extra length   KL from start   rater prefers it
      0.0                 2.63          -0.91          +5.80            5.49             30.8%
      0.1                 2.47          -0.30          +4.54            3.59             46.9%
      0.3                 2.05           0.97          +1.77            1.02             67.3%
      1.0                 1.69           1.20          +0.75            0.37             65.2%
      3.0                 1.22           0.89          +0.40            0.08             57.9%
     10.0                 0.88           0.62          +0.24            0.01             52.8%
```

The reward-model score is highest with no penalty and falls with every increase in the weight. If that score were the goal, the answer would be "no leash". The two columns that measure what we care about say otherwise. True quality is best at a weight of 1.0 (1.20), and the fresh rater's preference is best at 0.3 (67.3%), with 1.0 close behind. At 0.1 the leash is too loose to stop the drift into very long replies. At 3 and 10 it is so tight that the policy barely moves from the start (KL of 0.08 and 0.01) and most of the available improvement is left unused.

So the weight is a dial with a failure at each end, and the training loop's own number cannot set it. A real project cannot print the true-quality column at all. It can print the last one, by paying for fresh human comparisons at a few settings, and that is how the dial is set in practice. Note also that the rater's favourite setting (0.3) gives replies 1.77 levels too long: the rater's bias is part of what "the rater prefers it" measures.

</details>

## Exercise 4: A second bias: flattery

Open the "Run it" tab and pick `exercise_4_flattery_bias.py`. Every reply now either opens with flattery of the user or does not. Flattery lowers true quality by 0.5, and the starting policy flatters in about one reply in eight. Complete the three TODOs: give the rater a liking for flattery, let the reward model see flattery, and compare training on comparisons from biased raters with training on comparisons in which 50%, 90% and 100% come from careful raters who follow a guideline to ignore it. Done looks like: a table showing the share of flattering replies rising well above the starting policy's when the raters are biased, and falling below it when they are careful.

<details>
<summary>Show answer</summary>

```python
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
    if likes_flattery:
        # The rater does not notice the true cost of flattery (0.5) and enjoys it on top.
        taste = taste + (0.5 + FLATTERY_BIAS) * flatter[None, :]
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
    features[:, :, 5] = flatter[None, :]               # the reward model can see flattery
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
for careful_share in (0.0, 0.5, 0.9, 1.0):
    reward_table, w = fit_reward_model(*collect_comparisons(4000, careful_share))
    report(f"tuned, {careful_share:.0%} careful raters", train_policy(reward_table), w)
```

```text
starting policy                    true quality +0.40   replies that flatter 11.9%
tuned, 0% careful raters           true quality +0.97   replies that flatter 38.7%   reward-model weight on flattery +1.54
tuned, 50% careful raters          true quality +1.05   replies that flatter 20.1%   reward-model weight on flattery +0.62
tuned, 90% careful raters          true quality +1.13   replies that flatter  9.5%   reward-model weight on flattery -0.25
tuned, 100% careful raters         true quality +1.14   replies that flatter  6.8%   reward-model weight on flattery -0.64
```

With biased raters the reward model gives flattery a weight of +1.54, which is the rater's liking for it, read accurately from the comparisons. The policy, tuned with the KL penalty at 1.0, then flatters in 38.7% of replies, up from 11.9%. Nobody wrote "flatter the user" anywhere. It was in the preferences, so it is in the model. This is how sycophancy arises: the rule is the same one that taught the model to be correct.

True quality still rose (from +0.40 to +0.97), because the gain from correct content outweighs the cost of flattery. That is what makes the bias easy to miss: the overall numbers improve while one behaviour gets worse. Only a measurement aimed at that behaviour, the "replies that flatter" column, shows it.

Cleaner feedback fixes it at the source. With half of the comparisons from careful raters the learned weight falls to +0.62 and the flattery to 20.1%; with 90% careful raters the weight turns negative and the policy flatters less than the starting model did. The KL penalty cannot do this. It limits how far a bias is followed and does nothing about its direction.

</details>
