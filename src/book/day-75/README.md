
# Lesson 75: Teaching a model to reason: thinking before answering

## Counting lanterns in the dark

A long line of lanterns hangs along the trail, some lit and some dark, and the keeper of the next hut asks our explorer one question: is the number of lit lanterns odd or even? Nobody can answer that at a glance once the line is long. Yet it is easy to do while walking: mutter "odd" at the first lit lantern, "even" at the second, and say whatever word you are on when the line ends. The task did not get easier. The explorer got somewhere to keep an intermediate result.

Lesson 74 shaped what an assistant values. This lesson and the next three are about how it works through a problem. The idea today is small and has large consequences: a language model that writes intermediate steps before its answer can solve problems that the same model cannot solve when it must answer at once. We will see why, build the effect with two small numpy networks, and then look at what it costs and where it fails.

## Why writing steps helps a next-token predictor

Two facts about the transformer of lessons 40 and 41 explain everything in this lesson.

**Each token is produced by a bounded amount of computation.** To produce one token, the input passes once through a fixed stack of layers. There is no loop inside: a model with 12 layers does 12 rounds of attention and arithmetic, then must commit to a token. A problem that needs more steps in sequence than the stack can perform in one pass cannot be worked out inside that pass. The model can only fall back on something that resembles a memorised answer.

**Generated tokens are fed back in.** Lesson 39 built the generation loop: predict a token, append it to the context, predict the next. Once a token is written, every later pass can read it through attention. So written tokens act as **working memory**: a place to put an intermediate result where later computation can find it. A stretch of output used this way is called a **scratchpad**.

Put together: one pass is bounded, but a hundred passes that each read what the earlier ones wrote are not bounded in the same way. The total computation is the per-token computation times the number of tokens written. "Thinking", for a language model, is ordinary token generation whose purpose is to hold intermediate results.

Our worked example is the lantern question in its plainest form. A string of bits (0s and 1s) has **parity** 1 if it contains an odd number of 1s and parity 0 otherwise. Parity is a deliberately awkward task: flipping any single bit flips the answer, so no part of the string gives a hint on its own.

## One step: the experiment

First, a network that must answer at once. It is the kind of network lesson 35 built: the bits go in, 16 hidden units with `tanh`, one output read as a probability. For each length we train on 4,000 random strings with their answers and test on 2,000 fresh ones.

```python
for length in LENGTHS:
    train_bits, train_answer = make_strings(4000, length, seed=length)
    test_bits, test_answer = make_strings(2000, length, seed=1000 + length)
    one_shot = train_network(signed(train_bits), train_answer)
    accuracy = (predict(one_shot, signed(test_bits)) == test_answer).mean()
    print(f"  length {length:2d}: accuracy {accuracy:6.1%}")
```

```text
PART 1. One step: the whole string in, the answer out
  (4000 training strings and 2000 fresh test strings per length)
  length  2: accuracy 100.0%
  length  4: accuracy 100.0%
  length  8: accuracy 100.0%
  length 12: accuracy  96.3%
  length 16: accuracy  48.9%
  length 32: accuracy  49.4%
  Guessing scores 50%.
```

Short strings are fine. At 16 bits the network is guessing. There are `2**16 = 65,536` different strings of 16 bits and the network saw 4,000, so it cannot have memorised the answers. It would have to discover the rule, and this rule gives gradient descent nothing to climb: every bit matters equally and any one flip reverses the answer, so a network that has half-learned parity scores no better than one that has learned nothing. (Weights that compute 16-bit parity in one pass do exist for a network of this size. Training did not find them.)

More hidden units, more data and longer training would move the cliff further out. They would not remove it: the work that one pass can do is fixed, and the work the problem needs grows with its length.

## One small step, many times

Now give the same kind of network (16 hidden units, the same number of training updates) a different job. It does not answer the question. It learns one small step: given the running parity so far and the next bit, produce the new running parity. There are only four cases to learn.

The training data changes to match. In place of (string, answer) pairs we use **worked solutions**: each training string comes with the running parity after every bit, and so yields 32 small examples.

```python
train_bits, _ = make_strings(4000, 32, seed=32)
running = np.cumsum(train_bits, axis=1) % 2                  # the worked solution
before = np.hstack([np.zeros((len(running), 1), dtype=int), running[:, :-1]])
step_inputs = np.stack([before.ravel(), train_bits.ravel()], axis=1)
step_net = train_network(signed(step_inputs), running.ravel())
```

To answer a question, the step is applied once per bit. Each result is written to the scratchpad, and the next step reads it:

```python
def solve_step_by_step(bits, slip=0.0, rng=None):
    """Read one bit at a time. The scratchpad holds every intermediate result;
    each step reads the last entry and the next bit, and writes a new entry."""
    scratchpad = np.zeros((bits.shape[0], bits.shape[1] + 1), dtype=int)
    for position in range(bits.shape[1]):
        step_input = np.stack([scratchpad[:, position], bits[:, position]], axis=1)
        written = predict(step_net, signed(step_input))
        if slip > 0:                                         # an occasional wrong step
            written = np.where(rng.random(len(written)) < slip, 1 - written, written)
        scratchpad[:, position + 1] = written
    return scratchpad[:, 1:]                                 # the last column is the answer
```

```text
PART 2. The same kind of network, one small step at a time
  The step it learned (running parity, next bit -> new running parity):
    (0,0)->0,  (0,1)->1,  (1,0)->1,  (1,1)->0
  One string worked through:
    bits         1 0 1 1 0 1 1 1 0 0 1 0
    scratchpad   1 1 0 1 1 0 1 0 0 0 1 1
    answer: 1  (the string has 7 ones)
  length   2: accuracy 100.0%   steps written: 2
  length   4: accuracy 100.0%   steps written: 4
  length   8: accuracy 100.0%   steps written: 8
  length  12: accuracy 100.0%   steps written: 12
  length  16: accuracy 100.0%   steps written: 16
  length  32: accuracy 100.0%   steps written: 32
  length  64: accuracy 100.0%   steps written: 64
  length 256: accuracy 100.0%   steps written: 256
```

The step network is right at every length, including 64 and 256, which are longer than any string it was trained on. It never had to solve a long problem. It solved a tiny one and wrote the result down, 256 times. The price is in the last column: the answer to a 256-bit question now takes 256 written steps where the one-step network wrote one.

Be clear about what is toy here. We told the step network what to read (the last scratchpad entry and the next bit) and what to write. A real language model is told neither. It has to learn, from text that contains worked solutions, which intermediate results are worth writing, and its attention layers have to find the right earlier entries among thousands of tokens. The principle carries over. The neat four-case step does not.

## From a prompt trick to a trained habit

**Chain-of-thought prompting**, met in lesson 17, is the cheapest way to get this effect: ask the model to work through the problem step by step before giving its answer, or show it a few examples that do. Published in 2022, it raised accuracy on arithmetic and multi-step questions without changing a single weight. It works because the model's training text already contains a great many worked solutions, and the prompt steers it towards continuing in that style.

**Training on worked solutions** makes it a habit. In the instruction-tuning format of lesson 71, the assistant's turn in each training example contains the reasoning first and the final answer last. The loss is the usual next-token loss, so the model learns to produce the steps as well as the answer, just as our step network learned from running parities. Lesson 76 adds a second ingredient: when the final answer can be checked automatically, reasoning that leads to correct answers can be rewarded directly.

**A separate thinking section.** Many assistants now mark the reasoning off from the reply. Special tokens (lesson 71) open and close a thinking section, and the visible answer comes after it. The application can then treat the two parts differently: show the reasoning, summarise it, or hide it. Nothing new happens inside the model. The thinking section is generated by the same next-token loop as everything else.

**A budget.** Because thinking is generation, it can be capped: the application sets a maximum number of thinking tokens, or the model is trained to scale its effort to the difficulty of the question. This is a real dial with a real trade-off, and exercise 4 turns it: allow our step network fewer written steps, so that each step must digest more bits, and accuracy holds for a while and then collapses.

## Long chains accumulate errors

Our step network is perfect, which no real model is. So we make it fallible on purpose: each written step is flipped with probability 2%.

```text
PART 3. Each written step is wrong 2% of the time
  length   4: every step right  92.6% (0.98**4 = 92.2%)   final answer right  92.8%
  length   8: every step right  85.2% (0.98**8 = 85.1%)   final answer right  86.3%
  length  16: every step right  73.2% (0.98**16 = 72.4%)   final answer right  76.4%
  length  32: every step right  52.5% (0.98**32 = 52.4%)   final answer right  63.3%
  length  64: every step right  27.6% (0.98**64 = 27.4%)   final answer right  53.3%
  length 128: every step right   7.6% (0.98**128 =  7.5%)   final answer right  50.2%
  Parity forgives an even number of slips, so the answer drifts towards 50%, not 0%.
```

A step that is right 98% of the time sounds reliable. A chain of 32 such steps contains no error only about half the time, because the chance that all `n` steps are right is `0.98**n`. Every later step builds on a wrong entry as trustingly as on a right one. (Parity is unusually forgiving, because two slips cancel. In most tasks a wrong intermediate result stays wrong, and the final answer follows the "every step right" column.) This arithmetic returns in lesson 78, where the steps are actions in a long task.

## Self-consistency: several chains, one vote

If single chains are unreliable but their slips fall in different places, run several and compare. **Self-consistency**, also published in 2022, does exactly that: sample `k` independent reasoning chains for the same question, take each chain's final answer, and return the most common one. The chains must differ, so they are sampled with a temperature above zero (lesson 41).

```python
for k in [1, 3, 5, 11, 21, 41]:
    votes_for_one = answers[:, :k].sum(axis=1)
    majority = (votes_for_one * 2 > k).astype(int)           # k is odd, so no ties
    accuracy = (majority == test_answer).mean()
    print(f"  k = {k:2d}: accuracy {accuracy:6.1%}   steps written per question: {k * LENGTH:5d}")
```

```text
PART 4. Self-consistency on strings of length 32: k chains, majority answer
  k =  1: accuracy  62.7%   steps written per question:    32
  k =  3: accuracy  69.2%   steps written per question:    96
  k =  5: accuracy  73.9%   steps written per question:   160
  k = 11: accuracy  82.0%   steps written per question:   352
  k = 21: accuracy  89.1%   steps written per question:   672
  k = 41: accuracy  96.0%   steps written per question:  1312
  The same, when 15% of questions are misread identically by every chain:
  k =  1: accuracy  59.1%
  k = 11: accuracy  71.5%
  k = 41: accuracy  81.7%
  Voting removes independent slips. It cannot remove a mistake all chains share.
```

Voting lifts a 63% solver to 96%, at 41 times the cost. Each extra chain buys less than the one before. The second table is the important limit. A vote only cancels errors that are **independent**: different chains wrong in different ways. If the model misunderstands the question, every chain misunderstands it identically, and the vote confidently returns the shared mistake. With 15% of questions misread, no number of chains can pass 85%.

Self-consistency also needs answers that can be compared: a number, a choice, a label. Forty essays cannot be put to a vote.

## Checking the work

Voting is one way to spend extra computation. **Verification** is another, and often a better one. Many problems are much easier to check than to solve: substitute the solution back into the equation, run the code against its tests, add the column a second time from the bottom up. A model that writes "let me check" and then actually performs the check is using its scratchpad for a second, independent computation.

The strength of a check depends on its independence. A model re-reading its own reasoning tends to approve it, since the same weights that made the mistake are judging it. A check by different means is worth more: a different method, or better still a tool (lesson 45) such as a calculator or a code runner, whose result does not depend on the model's judgement at all.

## The written reasoning is not a window into the model

In our toy, the scratchpad is the computation. Nothing else carries information from one step to the next. In a large language model that is not so. The answer is computed from all the activations inside the network, and the written reasoning is one of several things that influence it.

Published studies have shown the gap directly. In one kind of experiment, a hint is planted in the prompt (for instance, the examples are arranged so that the right answer is always option A). The model's answers shift towards the hint, while its written reasoning gives other grounds and never mentions the hint. The reasoning reads well and is not the real cause. A written chain of reasoning that describes what actually drove the answer is called **faithful**, and faithfulness is not guaranteed.

The practical rule: treat written reasoning as useful evidence, good for debugging and for spotting a wrong step, and not as proof of how the answer was reached.

## When not to use it, common mistakes, and how to know it is working

Thinking is not free and not always useful. Skip it for questions the model already answers correctly in one step (a lookup, a simple classification, a rewrite), and wherever the reply must be immediate. Every thinking token costs time and computation like any other generated token.

Common mistakes:

*   **Answer first, reasons after.** If the prompt or the output format puts the answer before the explanation, the explanation cannot help: tokens written after the answer cannot influence it. Reasoning must come first.
*   **Judging the reasoning by how it reads.** Fluent steps feel convincing. What counts is accuracy on a golden set (lesson 44), measured with thinking and without.
*   **Voting over identical chains.** At temperature zero every chain is the same, and `k` chains cost `k` times as much for nothing.
*   **Forgetting the budget.** Thinking tokens take up room like any others and usually count against the limit on output length. A generous thinking allowance with a tight output limit can leave no room for the answer.

You know it is working when, on held-out questions, accuracy rises by more than the noise (lesson 44's bootstrap), when the gain is concentrated on the multi-step questions, and when the extra time and tokens are worth that gain to the people using it.

## What changes at scale, and where this leads

The toy and the real thing differ in four ways worth remembering. Our steps were designed by hand, and a large model must discover its own. Our scratchpad entry was one bit, and a real one is free text that the model must also learn to read back. Our slips were independent by construction, and real errors are often shared across chains. And our worked solutions were free, because a line of numpy produced them, while collecting or generating good worked solutions for hard problems is expensive.

That last point opens the next lesson. If the final answer can be checked by a program, there is no need for anyone to write the steps out. The model can try, the checker can score the attempt, and training can favour whatever reasoning led to answers that passed. Lesson 76 builds that loop: reinforcement learning on tasks with rewards you can check, and what goes wrong when the checker is weaker than it looks.

---

*"The explorer who mutters 'odd, even, odd' along the lanterns is not slower than the one who guesses at a glance; only one of them arrives with the right answer."*

**End of Lesson 75**

---
