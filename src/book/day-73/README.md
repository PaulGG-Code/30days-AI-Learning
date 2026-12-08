
# Lesson 73: Preference optimisation without a reward model

## The baker who read the ballots

Back in the village of Lesson 72, our explorer watches the bread contest run for a second year. Last year the bakers hired a clerk, who studied the judges' ballots, built a scorecard that predicted them, and then scored each trial loaf so the bakers could adjust. This year one baker skips the clerk. She takes the ballots themselves, each one a pair of loaves with a mark against the better, and changes her recipe a little after each: more like the loaf that won, less like the loaf that lost. She never leaves her usual recipe far behind. At the end of the season her bread is about as good as the clerk's clients', and she has done far less work.

Lesson 72's pipeline had two stages: fit a reward model to human comparisons, then run reinforcement learning against it. This lesson is about a method, published in 2023 under the name **direct preference optimisation** (DPO), that reaches a similar place in one stage, with a loss that looks like classification. We write the loss, take it apart, and run it on Lesson 72's toy problem with the same simulated rater and the same comparisons, so the two can be read side by side.

## The observation that collapses two stages into one

Recall what Lesson 72's second stage was asked to find: a policy that earns a high reward while staying close, in KL divergence, to the starting model. Written as one objective:

`maximise:  average reward  -  beta * KL(policy || reference)`

Here the **reference** is the frozen starting model and `beta` is the weight of the penalty (Lesson 72 called it `kl_weight`). This problem has a known exact solution. The best policy takes the reference's probabilities and tilts them by the reward:

`best_policy(reply) is proportional to reference(reply) * exp(reward(reply) / beta)`

Now read that equation backwards. If we know a policy and the reference, we can recover the reward that the policy is the best answer to:

`reward(reply) = beta * (log policy(reply) - log reference(reply))   + a constant for that prompt`

So every policy carries a reward model inside it: how much more (or less) likely it makes a reply than the reference did, times `beta`. The two-stage pipeline trained a reward model so that preferred replies scored higher, with the loss `-log(sigmoid(score(preferred) - score(rejected)))`. DPO substitutes the hidden reward into that same loss. The constant is the same for both replies to one prompt, so it cancels in the difference. What remains contains only log-probabilities from the policy and the reference. There is nothing left to sample and no second model to train.

## The loss, in one function

```python
def dpo_loss(logp_w, logp_l, ref_logp_w, ref_logp_l, beta):
    """The DPO loss for a batch of triples. logp_w / logp_l: the policy's log-probability
    of the preferred / rejected reply. ref_*: the same from the frozen reference model."""
    margin = beta * ((logp_w - ref_logp_w) - (logp_l - ref_logp_l))
    return -np.log(1 / (1 + np.exp(-margin)))             # -log(sigmoid(margin))
```

The training data is the comparisons themselves, as triples of (prompt, preferred reply, rejected reply). The subscript `w` is for the winner and `l` for the loser. For a language model, the log-probability of a reply is the sum of the log-probabilities of its tokens given the prompt, which is the quantity the next-token loss already computes (Lesson 53).

Take the loss apart, using one triple as the worked example. Suppose for some prompt the reference gave the preferred reply a log-probability of -14 and the rejected reply -8, and the policy being trained now gives them -12 and -9.

*   `logp_w - ref_logp_w = -12 - (-14) = +2`: the policy has made the preferred reply more likely than the reference did.
*   `logp_l - ref_logp_l = -9 - (-8) = -1`: it has made the rejected reply less likely.
*   The margin is `beta * (2 - (-1)) = beta * 3`. With `beta = 0.1` that is 0.3, and the loss is `-log(sigmoid(0.3)) = 0.554`.

A policy identical to the reference has a margin of 0 and a loss of `-log(0.5) = 0.693`, which is `log 2`: the loss of a coin flip. Training pushes the margin up. Notice that in the example the policy still thinks the rejected reply is more likely than the preferred one (-9 against -12), and the loss is nevertheless below 0.693. DPO does not ask that the preferred reply be more probable in absolute terms. It asks that the policy has moved, relative to the reference, in the direction of the preference.

## What the reference model is for

Delete the reference terms and the loss becomes `-log(sigmoid(beta * (logp_w - logp_l)))`: simply make the winner more likely than the loser. That loss can be driven toward zero forever by making losers vanishingly unlikely, and it rewards the model for properties that have nothing to do with the preference. A long reply has a far lower log-probability than a short one, only because it has more tokens, so a raw comparison of log-probabilities is mostly a comparison of length.

Subtracting the reference removes what was already true before training. What is left is the change. The reference is also the anchor: it is the model the KL penalty of Lesson 72 measured distance from, and it plays the same role here without a KL term being written anywhere. It must be frozen. In practice it is a copy of the model taken before preference training begins, usually the instruction-tuned model of Lesson 71, and its log-probabilities for every triple can be computed once in advance.

## What beta does

`beta` is the leash of Lesson 72 in a different place in the formula. The hidden reward is `beta * (log policy - log reference)`. The comparisons determine roughly how large a reward gap is needed to explain them. With a large `beta`, a small change in log-probability already supplies that gap, so the policy ends near the reference. With a small `beta`, the policy must move a long way to explain the same preferences. Small `beta` means a loose leash.

## Training it

In the toy, the policy is Lesson 72's: for each of three kinds of prompt, a probability for each of 30 replies (three contents, ten lengths), adjusted through four shared knobs. The reference is the starting policy. One training step takes a mini-batch of triples:

```python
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
```

The size of the push is `1 - sigmoid(margin)`: large for a pair the policy still has the wrong way round, close to zero for a pair it already agrees with. That is the behaviour of logistic regression, and it is why the method is described as classification-style. Compare this loop with Lesson 72's. Nothing is sampled from the policy. There is no reward, no baseline and no advantage. It is supervised learning on a fixed dataset, and everything Lessons 68 to 70 said about running and watching a training loop applies unchanged.

## Side by side

```text
Side by side:
    method                           true quality   extra length   KL from start   rater prefers it
    starting policy                          0.46          +0.15            0.00             50.0%
    reward model + RL, no penalty           -0.91          +5.80            5.49             30.8%
    reward model + RL, KL weight 1           1.20          +0.75            0.37             65.2%
    DPO, beta 1                              1.08          +1.14            0.54             66.0%
DPO loss: 0.693 at the first step (log 2 = 0.693), 0.443 averaged over the last 100
```

The columns are Lesson 72's: true quality (visible only because the world is simulated), how many levels too long the replies are, the KL divergence from the starting policy, and how often a fresh rater prefers the new policy's reply to the old one's.

**Quality reached.** DPO lands close to the two-stage pipeline: true quality 1.08 against 1.20, and the rater prefers it 66.0% of the time against 65.2%. It is a little longer-winded. The reason is specific to the toy and worth understanding. DPO's reward model is the policy, and this policy has a single length knob per prompt, so "too short is bad" and "a bit too long is nice" must share one slope. Lesson 72's separate reward model had a feature for each. At scale the policy is a full transformer and is not the cruder model of the two. The paper that introduced DPO reported results that matched or exceeded PPO-based training on its tasks; later comparisons vary with the task and the tuning.

**Stability.** Across four random seeds, the true quality reached varies by about 0.01 or less for both methods:

```text
Four random seeds each (true quality: lowest, highest):
    reward model + RL, KL weight 1   1.194, 1.196
    DPO, beta 1                      1.084, 1.095
```

The toy is too small to show the instability that reinforcement learning is known for at scale, where rewards arrive only after hundreds of sampled tokens, and it would be dishonest to claim it did. What the toy does show is in the next table.

```text
The leash dial of each method (setting 1 is in the table above):
    method                           true quality   extra length   KL from start   rater prefers it
    reward model + RL, KL weight 0.1        -0.30          +4.54            3.59             46.9%
    reward model + RL, KL weight 0.3         0.97          +1.77            1.02             67.3%
    reward model + RL, KL weight 3.0         0.89          +0.40            0.08             57.9%
    DPO, beta 0.1                           -1.12          +6.24            6.67             22.8%
    DPO, beta 0.3                           -0.19          +4.36            3.72             48.2%
    DPO, beta 3.0                            0.87          +0.43            0.08             57.8%
```

**DPO over-optimises too.** With `beta = 0.1` it produces the same disaster as Lesson 72's run with no penalty: replies six levels too long, true quality below the start. Removing the separate reward model did not remove the reward model's flaw. The hidden reward was fitted on the same comparisons, of replies the starting policy wrote, and is no better informed about very long replies than the explicit one was. `beta` needs tuning by fresh human comparisons exactly as the KL weight did. The value that works depends on the model and the data and does not carry over from one setting to another.

**Simplicity.** Here the difference is large, and it is the main reason the method spread:

```text
lesson 72's reward model ranks the preferred reply higher in 81.2% of the triples
DPO's implicit reward ranks the preferred reply higher in 80.6% of the triples
Replies generated and scored during training: reward model + RL 192,000, DPO 0
```

The first two lines confirm the claim of the second section: the quantity `beta * (log policy - log reference)`, read off the DPO-trained policy, ranks the comparisons almost as well as the reward model that was trained for that purpose. The third line is the practical point. Generating text is the expensive operation for a language model, and reinforcement learning needs fresh samples at every step, plus a second model to score them and a set of delicate settings. DPO needs two forward passes of the policy per triple and a stored number from the reference.

## When a separate reward model is still useful

DPO learns only from the replies in its dataset. That is a strength and a limit, and it leaves real uses for an explicit reward model and for reinforcement learning.

*   **Scoring new replies.** A reward model can rate text nobody has compared: to rank several candidates at run time, to filter synthetic training data, or to monitor quality in use. DPO's hidden reward can be read out, as above, but only as a difference between two models.
*   **Exploration.** Reinforcement learning samples from the current policy, so it can discover and reinforce replies that are not in any dataset. DPO can only shift probability among kinds of reply it has been shown.
*   **Feedback that is not a pair.** When the signal is a score from a checker (a program's tests pass, a calculation is right), there are no triples. Reinforcement learning uses such rewards directly.
*   **Reuse.** One reward model can serve several generations of policy. A set of triples can too, but it ages: it compares replies an old model wrote.

A middle path described in published work is to run DPO in rounds: train, sample replies from the new model, collect fresh comparisons of those, and train again.

## The data is the ceiling

Neither method knows anything that is not in the comparisons. Both learned the simulated rater's liking for length: the DPO policy with `beta = 1` writes replies 1.14 levels too long. If the raters reward flattery, both will flatter. Exercise 4 measures this directly by changing the data and leaving the methods alone. With a careful rater both methods reach a true quality of about 1.25; with the lesson's biased rater 1.1 to 1.2; with 60% of labels given carelessly, about 0.8. The spread between kinds of data is larger than the spread between methods. The choice of algorithm decides how cheaply and stably you reach the ceiling. The preference data decides where the ceiling is.

## Common mistakes, and how to know it is working

*   **A reference that moves.** If the reference is accidentally the same object as the policy being trained, the margin is always zero, the loss sits at 0.693 and nothing is learned.
*   **Reading the loss as quality.** A DPO loss that keeps falling means the policy is separating the pairs in its dataset further. Past some point that is over-fitting to the raters, and published follow-up work has reported exactly this. Judge with held-out triples, and above all with fresh human comparisons and the targeted evals of Lesson 44.
*   **Copying `beta` from elsewhere.** Sweep it. Track the KL divergence from the reference, or simply how different the replies have become.
*   **Mismatched formatting.** The log-probabilities must be computed with the same chat template (Lesson 71) for the policy and the reference, on the reply tokens only.
*   **Stale or narrow pairs.** If both replies in most pairs are poor, or all pairs come from one kind of prompt, the model learns a narrow lesson.

It is working when the loss starts at 0.693 and falls, when accuracy on held-out triples rises above 50%, when samples read better and not merely longer, and when fresh comparisons favour the new model over the reference.

When not to use it: when you have no preference pairs, when the behaviour can simply be demonstrated (supervised fine-tuning is simpler still), or when you need what the previous section listed.

## Where this leads

Our explorer has now seen three ways to shape a model: show it what to say (Lesson 71), score what it says (Lesson 72), or hand it the ballots (this lesson). All three faithfully transmit whatever the examples and the judges contain. None of them says what the judges ought to be looking for. Lesson 74 takes up that question: how developers write down the behaviour they intend, in documents with names such as a model specification or a constitution, how those documents are turned into training data and tests, and how the balance between refusing too little and refusing too much is measured.

---

*"You can skip the scorecard, but never the ballots: what the judges preferred is all the baker ever learns."*

**End of Lesson 73**

---
