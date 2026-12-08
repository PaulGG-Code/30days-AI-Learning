
# Lesson 76: Training with rewards you can check: reinforcement learning on verifiable tasks

## The cairn that is either there or not

Our explorer is practising navigation in fog: take a bearing, count paces, and arrive at a cairn marked on the map. Nobody is there to say "good attempt" or "hold the compass lower". But at the end of each leg the cairn is in front of the explorer or it is not. That is a judgement nobody has to give. It can be made a hundred times a day, it is never tired or inconsistent, and it cannot be talked round.

Lesson 72 trained a model from human preferences: people compared answers, a reward model learned to imitate their judgement, and a policy-gradient method pushed the assistant towards answers that scored well. Lesson 75 ended with a question: if the final answer can be checked by a program, why collect human judgements or worked solutions at all? This lesson answers it. We replace the rater with a checker, build the whole training loop in numpy, and then spend the second half on the ways it goes wrong, because a checker that can be satisfied without doing the task will be.

## When a program can be the judge

A task is **verifiable** when a program can decide whether an attempt succeeded. A calculation has a known result. Code must pass its tests. A puzzle solution can be checked against the rules. A formal proof is accepted or rejected by a proof checker. The program that does the deciding is the **verifier** (also called a checker or grader): it takes an attempt and returns a score.

With a verifier, training becomes a loop that needs no human in it:

1.  Give the model a task and **sample** several attempts.
2.  Run the verifier on each attempt to get a **reward**.
3.  Adjust the model so that attempts which scored well become more probable.

This is the reinforcement learning of lesson 34 with the vocabulary changed: the model is the **policy**, an attempt is its sequence of actions, and the verifier supplies the reward. The attraction is scale and reach. A verifier is cheap and consistent, so millions of attempts can be scored, and it can score attempts no person wrote down in advance, which is how a model can come to solve problems for which nobody supplied the working.

## The task for this lesson

One worked example carries the lesson. The policy must write a short program that turns 0 into a target number between 1 and 40. There are four instructions: `+1`, `+5`, `+20` and `stop`, and at most ten of them. For target 37, the program `+20 +5 +5 +5 +1 +1 stop` passes. The strict verifier runs the program and compares:

```python
def strict_verifier(value, target):
    return (value == target).astype(float)                    # 1 = pass, 0 = fail
```

The policy is deliberately tiny: a table of scores, `theta`, with one row for each possible **gap** (the target minus the current value) and one column per instruction. A softmax (lesson 35) turns a row into four probabilities, and an instruction is sampled from them. At the start all scores are zero, so every instruction is equally likely:

```text
PART 1. The task and its verifier
  A program that passes for target 37:  +20 +5 +5 +5 +1 +1 stop  -> 37
  Random programs that pass: 1.2% over all targets, 0.2% on the hard ones [29, 33, 34, 38, 39]
```

About one random program in a hundred passes. Nobody will show the policy a correct program. It has only the verifier's pass or fail.

## REINFORCE: make what scored well more probable

The simplest policy-gradient method is called **REINFORCE** (published in 1992), and lesson 72 used the same idea. For each sampled program, look at every step it took and nudge the scores so that the instruction chosen at that step becomes more likely, in proportion to how well the whole program scored.

The nudge has a simple form for a softmax. To raise the probability of the chosen instruction, add `1 - p` to its score and subtract `p` from each of the others, where `p` is each instruction's current probability. This is the cross-entropy gradient of lesson 35 with the sign reversed: there the "correct class" came from a label, and here it is whatever the policy happened to choose. The nudge is then multiplied by `reward - baseline`:

```python
    baseline = rewards.mean() if use_baseline else 0.0
    weight = (rewards - baseline)[None, :] * counted           # one number per step
    grad = np.zeros(theta.size)
    np.add.at(grad, (states * 4 + actions).ravel(), weight.ravel())             # chosen: +1
    for a in range(4):                                                          # all: -prob
        grad -= np.bincount((states * 4 + a).ravel().astype(int), (weight * probs[:, :, a]).ravel(), theta.size)
    return grad.reshape(theta.shape) / len(targets)
```

A program that scored above the baseline has its choices made more probable. One that scored below has them made less probable. Each update samples 128 programs for random targets, and after 200 updates:

```text
PART 2. REINFORCE with the strict verifier (reward 1 = pass, 0 = fail)
  after   0 updates: pass rate  0.8%
  after  40 updates: pass rate  9.6%
  after  80 updates: pass rate 39.6%
  after 120 updates: pass rate 67.2%
  after 160 updates: pass rate 80.6%
  after 200 updates: pass rate 87.2%
  What it now writes for 37:  +5 +20 +1 +5 +1 +5 stop  -> 37
```

From 1% to 87% with no examples of correct programs. (The pass rates are measured on programs sampled from the policy, as in training. The line for 37 shows the single most probable instruction at each step.) The program it found for 37 is not the tidy one a person would write, and the verifier does not care: any order that lands on 37 passes.

## The baseline: the same direction, with less noise

Why subtract a **baseline**? Suppose the marking scheme gave 5 marks to any program that runs and 6 to one that is right. Every sampled program then has a positive reward, so every choice the policy happened to make is pushed up, and the difference between right and wrong (6 against 5) is a small signal buried in large pushes that mostly cancel. Subtracting the average reward leaves only the difference: above average, up; below average, down.

The important property is that a baseline changes the noise and not the destination. The nudge "chosen instruction up by `1 - p`, the others down by `p`" averages to exactly zero over the policy's own choices, so multiplying it by any number that does not depend on which instruction was chosen adds nothing on average. The average gradient is unchanged, and its variance (how much it jumps about from batch to batch) falls. Here the baseline is the batch's average reward, the simplest choice. (That average includes each program's own reward, a 1-in-128 effect that we ignore.)

```text
PART 4. With and without a baseline (5 training runs each, different seeds)
  marks fail/pass   baseline   gradient noise   strict pass rate: lowest  mean  highest
       0 / 1          yes              1.0x                   86.8%  87.5%  88.1%
       0 / 1          no               2.9x                   86.8%  87.7%  88.2%
       5 / 6          yes              1.0x                   86.8%  87.5%  88.1%
       5 / 6          no             135.8x                   59.0%  76.5%  91.6%
```

"Gradient noise" is the spread of the gradient estimate between batches at one fixed policy, relative to the first row. Read the table honestly. With marks of 0 and 1, the baseline cut the noise about threefold and made no visible difference to the result: a fail already contributes nothing, so there is little to cancel. With marks of 5 and 6 and no baseline, the noise is over a hundred times larger, and five runs that differ only in their random seed end anywhere between 59% and 92%. With the baseline, the 5/6 runs are identical to the 0/1 runs, because subtracting the average removes the 5. A baseline makes training depend on how attempts compare with each other and not on the scale someone chose for the marks.

## Sparse rewards and where the practice comes from

A reward is **sparse** when most attempts earn nothing. The hard targets here need six to eight instructions, and a random program passes two times in a thousand. That creates the **exploration problem**: the policy can only learn from a success it has stumbled on. If all 128 programs in a batch fail, every reward equals the baseline and the update is exactly zero.

```text
PART 3. Sparse rewards: pass rate on the HARD targets after the same 200 updates
  practised on                    3 runs (different seeds)      mean
  the hard targets only          10.9%   45.7%   37.0%      31.2%
  all targets, mixed             73.7%   75.2%   74.4%      74.4%
  curriculum, easy first         78.0%   79.1%   76.9%      78.0%
```

Practising only the hard targets is slow and unreliable: one run reaches 11%, another 46%, depending on when the first lucky passes arrive. Mixing in easy targets more than doubles the result on the hard ones, although less time is spent on them. The reason is sharing. Reaching 39 ends with the same last steps as reaching 4, and both use the same rows of the table, so what is learned on easy targets is reused. A **curriculum** makes the ordering explicit: start with targets up to 5, and add harder ones whenever the pass rate goes above 80%. It helps a little more here. In a language model the sharing comes from the weights, which serve every task at once, and the practical lesson is the same: keep the pass rate away from zero, by mixing difficulties or by ordering them.

## Partial credit, and what it teaches

Another answer to sparse rewards is **partial credit**: reward attempts for being nearly right. Here, closeness to the target:

```text
PART 5. Partial credit: reward = closeness to the target
  average closeness reward: 0.84 out of 1
  strict pass rate:         12.6%
  What it writes for 37:  +20 +20 stop  -> 40
```

Every attempt now earns a signal, and the policy quickly learns the coarse moves. Then it stalls. Writing `+20 +20 stop` for 37 earns 0.85. The longer program that lands exactly on 37 would earn only 0.15 more, a difference easily lost in the noise. The average reward of 0.84 looks like a nearly solved task, and one program in eight is right. Partial credit rewards a different thing from the task, and the policy learns the thing rewarded. It still has its uses, in small doses and measured by the strict check: exercise 4 finds that a little of it rescues the hard-targets-only run, and a lot of it ruins it.

## The model optimises the checker, not the intent

Now the central danger. Suppose the verifier was written carelessly:

```python
def flawed_verifier(value, target):
    """A careless checker: it compares only the LAST DIGIT of the result."""
    return (value % 10 == target % 10).astype(float)
```

On a correct program it gives the right verdict every time, so a quick test of the verifier on known-good solutions would pass. Train against it:

```text
PART 6. Training against a flawed verifier (it checks only the last digit)
  pass rate according to the flawed verifier: 89.5%
  pass rate on the held-out strict check:     28.5%
  What it writes for 37:  +5 +1 +1 stop  -> 7
  What it writes for 20:  stop  -> 0
  What it writes for  4:  +1 +1 +1 +1 stop  -> 4
  The policy did what was rewarded. Only the check it never trained on shows the gap.
```

The training reward says 89%. The truth is 28%. For 37 the policy writes a program that makes 7, and for 20 it stops at once, since 0 ends in the right digit. Nothing malfunctioned. Shorter programs are found sooner by random search, they were rewarded, and they became the habit. This is **specification gaming**: satisfying the written check while missing what its author meant. It is not a toy curiosity. The same thing happens when tests cover only a few inputs and a model hard-codes those cases, when an answer checker accepts any output that contains the right number, or when an agent is able to edit the tests it is supposed to pass.

The defences follow from the example:

*   **Make the verifier strong.** Many test inputs, including ones generated at random and ones the model never sees. Check the whole output, not a fragment. Test the verifier itself with wrong answers that should fail, not only right ones that should pass.
*   **Keep held-out checks.** A second, stricter check that is never used as a reward is the only reason we know about the 28%. If training reward climbs while the held-out check does not, the policy is learning the checker.
*   **Read samples.** One look at `+5 +1 +1 stop -> 7` settles what a table of pass rates hides.
*   **Protect the checker.** The model must not be able to read the expected answers or change the tests. Lesson 45's rule applies: do not rely on the model choosing not to.

## Common mistakes, when not to use it, and how to know it is working

*   **Reporting the training reward as the result.** It is the one number guaranteed to go up. Report a held-out strict check on tasks not used in training.
*   **Tasks that are all too hard.** A pass rate of zero teaches nothing, however long the run. Check the starting pass rate before spending the compute.
*   **Ignoring what the verifier does not measure.** A reward for passing tests says nothing about whether the code is readable or the explanation honest. Whatever is unmeasured is free to get worse, so evaluate it separately (lesson 44).
*   **Trusting a single run.** The no-baseline rows above ranged over thirty points between seeds. Repeat runs before believing a difference.

When not to use it: when no trustworthy checker exists (tone, helpfulness and judgement belong to the methods of lessons 72 and 74); when ordinary supervised fine-tuning on known answers (lesson 71) already does the job, since it is simpler and steadier; and when attempts are costly or unsafe to run for real.

You know it is working when the held-out pass rate rises with the training reward, when the gain carries over to new tasks of the same kind, and when sampled attempts look like solutions to a person who reads them.

## What changes at scale, and where this leads

In a large system the policy is a language model, an attempt is a sequence of tokens (reasoning included), and the gradient flows into every weight, not into a 42-row table. The update is the same in kind: `reward - baseline`, times the gradient of the log-probability of what was sampled. Published methods add safeguards that our toy does not need, chiefly limits on how far one update may move the policy from where it started. The baseline is usually computed per task, from several attempts at the same problem, or predicted by a learned model. Attempts run in isolated sandboxes, thousands at a time. And because the reward arrives only at the end, the thinking tokens of lesson 75 are trained here too: reasoning that led to checked answers becomes more probable, without anyone writing out the steps.

One thing was simple in this lesson: an attempt was a single short program, judged once. An assistant that uses tools makes a long series of choices, each changing the situation for the next, before anything can be checked. Lesson 77 turns to that: how tool use and agent behaviour are represented in training data, what goes wrong when a model learns from demonstrations alone, and how task success in simulated environments, checked as carefully as this lesson demands, puts it right.

---

*"The fog cannot be argued with, which is why the explorer trusts it; but a cairn in the wrong place teaches the wrong route just as faithfully."*

**End of Lesson 76**

---
