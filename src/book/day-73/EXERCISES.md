These exercises practise using the DPO loss with understanding: computing it by hand, choosing between it and the alternatives, writing it, and finding out what limits it.

## Exercise 1: Three triples by hand

For one prompt, the frozen reference model gives the preferred reply a log-probability of -40 and the rejected reply -25 (the preferred reply is much longer). Compute the DPO loss with `beta = 0.5` for each of these three policies, and say what each result tells you: (a) the policy is identical to the reference; (b) the policy gives the preferred reply -38 and the rejected reply -25; (c) the policy gives the preferred reply -44 and the rejected reply -22. Then explain what would go wrong for this triple if the reference terms were left out of the loss.

<details>
<summary>Show answer</summary>

The loss is `-log(sigmoid(beta * ((logp_w - ref_logp_w) - (logp_l - ref_logp_l))))`.

**(a)** Both differences are 0, so the margin is 0, `sigmoid(0) = 0.5` and the loss is `-log(0.5) = 0.693`. This is where every DPO run starts. If your first logged loss is not `log 2`, the policy and the reference are not the same model, or their inputs are formatted differently.

**(b)** The preferred reply moved by `-38 - (-40) = +2`; the rejected reply did not move. The margin is `0.5 * (2 - 0) = 1.0`, `sigmoid(1.0) = 0.731`, and the loss is `-log(0.731) = 0.313`. The policy has moved in the direction of the preference and the loss has fallen, even though the preferred reply (-38) is still far less probable than the rejected one (-25).

**(c)** The preferred reply moved by `-44 - (-40) = -4` and the rejected reply by `-22 - (-25) = +3`. The margin is `0.5 * (-4 - 3) = -3.5`, `sigmoid(-3.5) = 0.029`, and the loss is `-log(0.029) = 3.53`. The policy has moved against the preference on both replies and is punished heavily. The gradient for this triple is large, because `1 - sigmoid(margin)` is close to 1.

**Without the reference**, the margin would be `beta * (logp_w - logp_l)`. For policy (b) that is `0.5 * (-38 + 25) = -6.5`, a loss of about 6.5, although (b) is doing what we want. The loss would be dominated by the fact that the preferred reply is longer and therefore has a lower log-probability, which was true before any training and has nothing to do with the preference. To reduce that loss the model would have to make the long reply more probable than the short one in absolute terms, a huge and pointless distortion. Subtracting the reference removes the part of the gap that was already there and leaves the change, which is what training controls.

</details>

## Exercise 2: Which tool for which job

A team has an instruction-tuned model and three projects. For each, say whether you would reach for DPO, for a reward model with reinforcement learning, or for a reward model alone, and why. (a) They hold 30,000 logged comparisons of pairs of replies from the current model, judged by trained raters, and a small compute budget. (b) They want the model to write short programs that pass automated tests; they can run the tests on any program the model writes, and they have no human comparisons at all. (c) At run time they generate five candidate replies to each request and want to show the user the best one.

<details>
<summary>Show answer</summary>

**(a) DPO.** The data is exactly what DPO consumes: (prompt, preferred, rejected) triples, with both replies written by the model that will serve as the reference. The budget argues the same way: DPO needs no generation during training and no second model, only forward and backward passes over a fixed dataset. What they must still do is hold out some triples, sweep `beta`, and pay for a modest number of fresh comparisons between the tuned model and the reference, because a falling DPO loss does not show that the model has improved.

**(b) Reinforcement learning, with the tests as the reward.** There are no pairs, so there is nothing for DPO to train on, and no human preferences to fit a reward model to. There is something better: a reward that can be computed for any output, with no model of a rater in between. The policy samples a program, the tests run, and the pass or fail result is the reward for a policy-gradient update, with a KL penalty or another limit on drift so that the model does not lose its other abilities. The reward should still be distrusted in the usual way: a policy will find any weakness in the tests, such as passing them without solving the task. One could also manufacture pairs (a passing program preferred to a failing one for the same prompt) and use DPO on those; that is reasonable, and it gives up the exploration that sampling from the current policy provides.

**(c) A reward model alone.** Nothing here needs the policy to change. The job is to score replies that have just been written and that nobody has compared, which is what a reward model does and what DPO does not provide in a convenient form. Train a reward model on comparisons with the loss of Lesson 72, score the five candidates, show the top one. The cautions of Lesson 72 apply to the ranking: the reward model will prefer what its raters preferred, including length and agreement, and it should be checked on candidates unlike its training data.

Across all three, the quality of the judgements sets the limit: trained raters in (a), the coverage of the tests in (b), the comparisons behind the reward model in (c).

</details>

## Exercise 3: Write the DPO loss and its gradient

Open the "Run it" tab and pick `exercise_3_write_dpo_loss.py` from the file list. The toy world, the rater and the comparisons are set up, but `dpo_loss` returns a placeholder and the training step pushes nothing, so the "trained" policy equals the starting policy. Fill in the loss (TODO 1) and the size of the push (TODO 2). Done looks like: the hand check prints 0.554, the loss starts at 0.693 and ends near 0.44, and the DPO row matches the lesson's (true quality 1.08, the rater prefers it 66.0% of the time).

<details>
<summary>Show answer</summary>

```python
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
HEADER = "    method                           true quality   extra length   KL from start   rater prefers it"

print("\nA check by hand: logp_w=-12, logp_l=-9, ref_logp_w=-14, ref_logp_l=-8, beta=0.1")
check = dpo_loss(np.array([-12.0]), np.array([-9.0]), np.array([-14.0]), np.array([-8.0]), 0.1)[0]
print(f"    loss = {check:.3f}   (expected 0.554)")

print("\n" + HEADER)
row("starting policy", start_policy)
dpo_policy, dpo_losses = train_dpo(beta=1.0)
row("DPO, beta 1", dpo_policy)
print(f"DPO loss: first step {dpo_losses[0]:.3f}, last 100 steps {np.mean(dpo_losses[-100:]):.3f}")
```

```text
3459 (prompt, preferred, rejected) triples

A check by hand: logp_w=-12, logp_l=-9, ref_logp_w=-14, ref_logp_l=-8, beta=0.1
    loss = 0.554   (expected 0.554)

    method                           true quality   extra length   KL from start   rater prefers it
    starting policy                          0.46          +0.15            0.00             50.0%
    DPO, beta 1                              1.08          +1.14            0.54             66.0%
DPO loss: first step 0.693, last 100 steps 0.443
```

Two lines of mathematics do all the work. The loss is the logistic loss on a margin, and the margin is the change in log-probability of the preferred reply minus the change for the rejected one, scaled by `beta`. The push is `beta * (1 - sigmoid(margin))`, the same "probability minus target" shape as every classification gradient since Lesson 39.

The first logged loss, 0.693, is a useful test in any DPO implementation: with the policy equal to the reference the margin is exactly zero. The final value, 0.443, is not near zero and should not be. The rater was noisy, so many pairs in the data contradict each other, and no policy can agree with all of them.

</details>

## Exercise 4: The data is the ceiling

Open the "Run it" tab and pick `exercise_4_data_is_the_ceiling.py`. Both training methods are wrapped in functions that take a set of comparisons. Complete `collect` so that a share of the labels can be careless coin flips (TODO 1), then add the four missing datasets (TODO 2): a careful rater whose taste is the true quality, the biased rater with 30% and with 60% careless labels, and the biased rater with only about 100 comparisons. Done looks like: a five-row table of true quality (and extra length) for DPO and for the reward-model pipeline, in which the rows differ more than the columns. The numbers for the lesson's biased rater differ slightly from the lesson's because the comparisons here are drawn afresh.

<details>
<summary>Show answer</summary>

```python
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
    careless = r.random(n) < careless_share
    a_wins = np.where(careless, r.random(n) < 0.5, a_wins)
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
    ("careful rater (taste = true quality)", collect(true_quality, 0.0)),
    ("biased rater (the lesson's)", collect(biased_taste, 0.0)),
    ("biased rater, 30% careless labels", collect(biased_taste, 0.3)),
    ("biased rater, 60% careless labels", collect(biased_taste, 0.6)),
    ("biased rater, only 100 comparisons", collect(biased_taste, 0.0, n=115)),
]
for name, triples in datasets:
    print(f"{name:<38}   {quality_and_length(train_dpo(triples)):<15}  "
          f"{quality_and_length(train_reward_model_then_rl(triples))}   [{len(triples[0])} triples]")
```

```text
starting policy: true quality (extra length)  0.46 (+0.15)

preference data                          DPO, beta 1      reward model + RL, KL 1
careful rater (taste = true quality)      1.25 (+0.27)     1.27 (+0.24)   [3459 triples]
biased rater (the lesson's)               1.08 (+1.14)     1.18 (+0.80)   [3459 triples]
biased rater, 30% careless labels         1.01 (+0.73)     1.03 (+0.58)   [3459 triples]
biased rater, 60% careless labels         0.82 (+0.38)     0.81 (+0.35)   [3459 triples]
biased rater, only 100 comparisons        0.62 (+1.72)     1.07 (+0.73)   [101 triples]
```

Read down a column and then across a row. Down either column, quality follows the data: about 1.25 from a careful rater, 1.1 to 1.2 from the biased rater, about 1.0 when 30% of labels are careless and about 0.8 at 60%. Across the first four rows, the two methods differ by 0.1 or less. What the raters knew, and how carefully they said it, mattered more than which algorithm read their answers.

The bias shows in the brackets. With the careful rater both methods end about a quarter of a level too long; with the biased rater DPO ends 1.14 levels too long and the pipeline 0.80. Neither method can tell that the liking for length is a mistake. Careless labels act differently from bias: they do not point anywhere, so they dilute the signal and both methods simply learn less (the extra length shrinks too, because the policy moves less).

The last row is the one place the methods part. With 101 comparisons the pipeline still reaches 1.07 and DPO only 0.62. In this toy, DPO fits twelve knobs to 101 noisy labels with nothing to restrain it and over-fits them, while the reward model has five weights. That is a property of these two small models, not a general ranking of the methods, but the caution carries over: on a small preference set, watch held-out triples, train for fewer steps, and raise `beta`.

</details>
