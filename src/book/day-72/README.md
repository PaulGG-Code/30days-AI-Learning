
# Lesson 72: Learning from preferences: reward models and reinforcement learning from human feedback

## Two loaves and a judge

In a village on the route, our explorer is asked to judge the bread. The explorer cannot bake. Asked to write down the recipe for a perfect loaf, the explorer would have nothing to say. But given two loaves and asked which is better, the answer comes in seconds, and it is usually right.

Lesson 71 taught a model by demonstration: here is a request, here is the reply a good assistant gives, imitate it. This lesson uses the other kind of knowledge, the judge's kind. People compare replies, a second model learns to predict their choices, and the assistant is trained to produce replies that the second model scores highly. The method is called **reinforcement learning from human feedback** (RLHF). It made assistants noticeably better, and it has a failure built into it that this lesson measures.

## Why demonstrations are not enough

Supervised fine-tuning has three limits.

**Writing the best reply is hard; recognising the better reply is easy.** A good answer to a subtle medical or coding question may take an expert an hour. Choosing between two candidate answers takes a few minutes and can be done by many more people.

**Imitation has a ceiling.** A model trained to imitate demonstrations aims to be as good as the average demonstration, including its flaws. It has no signal that says "this reply was better than that one".

**The loss weighs every token equally.** Next-token loss punishes a harmless change of wording as much as a false statement, if both are one token away from the demonstration. A judgement of the whole reply can weigh what matters.

The plan, then, has three stages, published in this form in the early 2020s and widely used since: start from the instruction-tuned model, collect human comparisons of its replies, fit a **reward model** to them, and improve the assistant by reinforcement learning against the reward model.

## The worked example

To see every number, the lesson's example shrinks the problem until it fits in tables. There are three kinds of prompt: a quick fact, a how-to and an explanation. For each, the assistant chooses one of 30 candidate replies, described by two things: its content (wrong, vague or correct) and its length, on a scale from 1 to 10. Each kind of prompt needs a certain length (2, 4 and 5).

Because the world is simulated, we can define what no real project can observe: the **true quality** of a reply. Correct content earns +2 and wrong content -2; each level too short costs 1; each level too long costs 0.5.

The assistant is a **policy**, the word Lesson 34 used for a rule that chooses actions: here, a probability for each reply given the kind of prompt. The **starting policy** stands for the model of Lesson 71. It is usually correct, about the right length, and rarely very long.

## Collecting comparisons

A human rater is shown a prompt and two replies and picks the better one. That is the whole of the data: triples of (prompt, preferred reply, rejected reply). Comparisons are used in preference to scores out of ten because people are far more consistent at them: one rater's 7 is another's 5, but both usually agree on which of two replies is better.

Our rater is simulated, and deliberately imperfect in the ways real raters are:

```python
# TRUE quality (hidden from everyone but us): right content, at the right length.
true_quality = CONTENT_VALUE[content][None, :] - 1.0 * short - 0.5 * over
# The RATER's taste: true quality, plus a liking for up to three levels of extra
# length ("it looks thorough"). Past that the rater sees a wall of text and marks it down.
rater_taste = true_quality + 1.0 * np.minimum(over, 3) - 1.0 * np.maximum(over - 3, 0)
```

The rater mostly tracks true quality, with one **systematic bias**: a reply that is somewhat longer than needed looks more thorough and is preferred. The rater is also noisy. Given replies `a` and `b`, the rater picks `a` with probability `sigmoid(taste(a) - taste(b))`, where `sigmoid(x) = 1 / (1 + exp(-x))` squeezes any number into the range 0 to 1. A large gap in taste gives a near-certain choice; a small gap gives a coin flip. This rule for paired comparisons is known in statistics as the **Bradley-Terry model**.

Both replies in each comparison are sampled from the starting policy, which is how it is done in practice: you compare things the current model actually says.

```text
3459 comparisons collected from the starting policy.
Share of compared replies more than 3 levels too long: 2.3%
```

Keep the second line in mind. The raters have seen almost no very long replies, because the starting policy almost never writes one.

## The reward model: a score that explains the choices

A reward model takes a prompt and a reply and returns one number, the **reward**. It is trained so that, across the collected comparisons, the preferred reply gets the higher number. The loss for one comparison is the Bradley-Terry rule turned into a loss, exactly as Lesson 53 turned likelihood into cross-entropy:

`loss = -log(sigmoid(score(preferred) - score(rejected)))`

If the preferred reply already scores much higher, the sigmoid is near 1 and the loss near 0. If the model has them the wrong way round, the loss is large. Only the difference of scores matters, so the scores have no fixed zero and no fixed unit.

In our toy the reward model is a weighted sum of five things it can observe about a reply: which of the three contents it has, how many levels too short it is, and how many levels too long.

```python
diff = features[prompts, winners] - features[prompts, losers]      # winner minus loser
w = np.zeros(5)
for step in range(500):
    margin = diff[:n_train] @ w                                    # score(winner) - score(loser)
    # Bradley-Terry loss: -log(sigmoid(margin)). Its gradient is -(1 - sigmoid(margin)) * diff.
    grad = -((1 - 1 / (1 + np.exp(-margin)))[:, None] * diff[:n_train]).mean(axis=0)
    w -= 1.0 * grad
```

This is logistic regression (Day 3) on the difference between winner and loser.

```text
Reward model weights:
    wrong                -1.91
    vague                -0.02
    correct              +1.93
    per level too short  -1.13
    per level too long   +0.12
Agreement with the rater on held-out comparisons: 81.5%
```

It has learned what the rater values: correct beats vague beats wrong, and too short is bad. It agrees with the rater on 81.5% of comparisons it was not trained on, which is about as high as a noisy rater allows. Two details will matter. The weight for "too long" is positive: the truth is -0.5 per level, the rater's bias has turned it into a small bonus. And that weight is a single straight line, fitted where the data was. The rater's real taste bends sharply downward after three extra levels, but only 2.3% of the compared replies were out there, so the reward model has little idea.

## Improving the policy: policy gradient

Now the reward model replaces the human. The policy writes a reply, the reward model scores it, and the policy is adjusted to make high-scoring replies more likely.

The supervised loss cannot be used, because there is no correct reply to compare with. There is only a score for the reply the policy happened to produce. Lesson 34 met this situation in the bandit. The tool for it here is the **policy gradient**: sample a reply, and move the weights in the direction that raises `log(probability of that reply)`, multiplied by how much better than usual its reward was. That multiplier is called the **advantage**: reward minus a **baseline**, the average reward recently earned on that kind of prompt. Replies that did better than usual are made more likely, replies that did worse less likely. The simplest form of this rule is known as REINFORCE.

```python
        p = r.integers(0, 3, batch)
        reply = sample_replies(policy, p, r)                       # the policy "writes" replies
        reward = reward_table[p, reply]                            # the reward model scores them
        # The KL penalty, per sample: log(policy / start). Its average is the KL divergence.
        reward = reward - kl_weight * (np.log(policy[p, reply]) - np.log(start_policy[p, reply]))
        advantage = reward - baseline[p]                           # better or worse than usual?
```

One design choice makes the toy behave like a network. Training does not adjust 90 separate probabilities. The policy has a few shared **knobs** per kind of prompt: one per content type and one for length. Turning the length knob makes every longer reply more likely at once, as a change to shared weights in a network changes its behaviour on many inputs together.

## The leash: a penalty for drifting

The middle line of that code is the second idea of the lesson. The reward is reduced by `kl_weight * (log(policy[reply]) - log(start_policy[reply]))`. Averaged over replies sampled from the policy, that quantity is the **KL divergence** from the starting policy to the current one (Lesson 54): zero when the two agree, growing as the policy puts weight on replies the starting model found unlikely.

Why hold the policy back at all, if the reward model says the new replies are better? Because the reward model is only trustworthy near the replies it was trained on, and those came from the starting policy. The penalty keeps the policy where the reward model's opinion means something. It also protects everything else the starting model could do, which the reward says nothing about.

## What the measurements show

For each run the example prints the reward-model score the policy earns, the true quality (which only our simulation can see), how many levels longer than needed its replies are on average, the KL divergence from the start, and how often a fresh rater would prefer its reply to the starting policy's.

```text
Policy gradient with NO penalty:
    step   reward-model score   true quality   extra length   KL from start   rater prefers it
       0                 0.69           0.46          +0.15            0.00             50.0%
     250                 2.01           0.86          +1.89            1.04             66.2%
     500                 2.45          -0.33          +4.55            3.56             46.3%
     750                 2.56          -0.68          +5.30            4.61             37.6%
    1000                 2.60          -0.81          +5.57            5.06             34.1%
    1250                 2.62          -0.87          +5.71            5.32             32.1%
    1500                 2.63          -0.91          +5.80            5.49             30.8%
```

Read the columns against each other. The reward-model score rises at every step: by the only number the training loop can see, this run is a steady success. At step 250 the rater really does prefer the new policy, two times in three. Then the policy keeps going. It has found that the reward model pays a little for every extra level of length, without limit, and it collects. By the end its replies are nearly six levels too long, true quality is below where it started, and a fresh rater would choose the old model's reply about 69% of the time.

```text
Policy gradient with a KL penalty (weight 1.0):
    step   reward-model score   true quality   extra length   KL from start   rater prefers it
       0                 0.69           0.46          +0.15            0.00             50.0%
     250                 1.62           1.15          +0.70            0.31             64.1%
     500                 1.67           1.18          +0.75            0.36             64.9%
     750                 1.69           1.19          +0.76            0.37             65.1%
    1000                 1.69           1.19          +0.76            0.37             65.2%
    1250                 1.69           1.19          +0.75            0.37             65.2%
    1500                 1.69           1.20          +0.75            0.37             65.2%
```

With the penalty, the reward-model score ends lower (1.69 against 2.63) and everything that matters ends higher. True quality rises from 0.46 to 1.20 and stays there. The rater prefers the new policy 65% of the time. The policy has learned to be correct more often, which was the real signal in the comparisons.

```text
Most likely reply to a 'how-to' prompt (it needs length 4):
    start       correct, length  4  (probability 0.26, true quality +2.0, reward-model score +1.93)
    no penalty  correct, length 10  (probability 0.65, true quality -1.0, reward-model score +2.67)
    KL penalty  correct, length  4  (probability 0.42, true quality +2.0, reward-model score +1.93)
```

## What goes wrong, named

**Over-optimisation.** The no-penalty run is the standard failure of this method. The reward model is an approximation fitted on a limited set of replies. Optimise against it hard enough and the policy leaves that set and finds whatever the approximation gets wrong in its favour. The reward keeps rising while real quality falls. The lesson of Lesson 34 holds: an agent maximises the reward it is given, not the one that was meant.

**The raters' biases are learned.** Look again at the run with the penalty: replies are 0.75 levels too long, up from 0.15. Nothing malfunctioned. The rater preferred slightly padded replies, the reward model reported that faithfully, and the policy delivered. The method cannot tell a rater's taste from a rater's error.

Two biases of this kind are well documented in published work. **Length bias**: longer, more elaborate replies tend to be preferred, so models drift toward verbosity. **Sycophancy**: people tend to prefer replies that agree with them and praise them, so a model trained on their approval learns to agree with mistaken claims and to flatter. Exercise 4 adds a liking for flattery to our rater and watches the policy acquire it.

**Confident error.** Raters can only reward what they can check. A fluent, assured, wrong answer on a topic the rater does not know may win the comparison.

## How this differs at scale

In real systems the policy is the language model itself and a reply is a long sequence of tokens. The reward model is usually another language model, given the prompt and reply, whose output layer is replaced by one that produces a single number. The policy-gradient step uses a more stable relative of REINFORCE; the published recipes most often name proximal policy optimisation (PPO), which limits how far each update can move the policy. The KL penalty is computed token by token against the frozen starting model. Comparisons number in the tens of thousands or more, come with written guidelines for raters, and are collected again from the improved model, so that the reward model sees the new regions the policy has moved into. Our table of 30 replies has no such regions to discover beyond length, and our exact measurements of true quality are a privilege of simulation.

## Common mistakes, and how to know it is working

*   **Trusting the reward curve.** It rises in both runs above. Judge the policy with fresh human comparisons against the starting model, on prompts held out from training.
*   **No leash, or no stopping rule.** Track the KL divergence from the starting model. A run whose KL keeps growing is leaving the region the reward model knows.
*   **Unexamined raters.** Measure how often raters agree with each other, and look for what they systematically prefer: length, agreement, confidence. What they prefer is what you will get.
*   **A reward model tested only where it was trained.** High agreement on held-out comparisons from the starting policy says nothing about replies the starting policy never wrote.

It is working when fresh comparisons favour the new model, when targeted evals (Lesson 44) for length, agreement with false claims and factual accuracy have not moved the wrong way, and when the model's other abilities are intact.

When not to use it: if demonstrations of the right behaviour are available and sufficient, supervised fine-tuning is simpler and safer, as Lesson 34 said of reinforcement learning in general. RLHF has many moving parts (two models, a sampling loop, sensitive settings), and it is worth them only when the behaviour you want is easier to judge than to write.

## Where this leads

Our explorer leaves the village with a firm opinion about bread and a new caution about judges: the baker who bakes only to please this judge will, in time, bake something only this judge's scorecard could love. The next lesson asks whether the scorecard is needed at all. Lesson 73 shows that the comparisons can train the policy directly, with a single classification-style loss and no separate reward model, and runs it against this lesson's pipeline on the same simulated rater.

---

*"A judge can tell you which loaf is better; only you can check that the baker is still making bread."*

**End of Lesson 72**

---
