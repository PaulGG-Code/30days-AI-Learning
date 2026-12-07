These exercises practise deciding when thinking is worth its cost, reading written reasoning with the right amount of trust, and measuring what voting and a thinking budget do.

## Exercise 1: The refund desk

A shop's assistant answers refund questions. The policy has five conditions that interact (days since purchase, whether the item was opened, the product category, the payment method, whether the customer is a member), and the refund amount depends on all of them. The assistant is told to reply with the amount only, and on the team's golden set of 200 past cases it gets 71% right. Replies arrive in about a second. Someone proposes "just make it think". Say what you would change, what you expect it to cost, how you would decide whether it worked, and name one kind of case where the change will not help.

<details>
<summary>Show answer</summary>

Working out a refund means applying several rules in order, and "reply with the amount only" forces the model to do all of that inside the computation for its first few tokens. This is the one-step network of the lesson: fine when the case is simple, guessing when several conditions interact.

**What to change.** Let the model write the intermediate results before the amount: which conditions apply to this case, what each one does to the refund, then the figure. Either prompt for it (reason step by step, then give the amount on a final line) or switch on the model's thinking section if it has one. Keep the final amount in a fixed place so the application can extract it. The order matters: an amount followed by an explanation gains nothing, because the explanation is written after the answer is already fixed.

**What it costs.** More generated tokens per case, so more time and more computation. A reply that took a second may take several. If that is too slow for a live chat, a budget on the thinking, or thinking only on cases that look complicated, are the dials to turn.

**How to decide.** Run the same 200 cases both ways and compare accuracy, with an interval around each figure (lesson 44), not a handful of cases tried by hand. Break the result down: the gain should be concentrated in cases where three or more conditions interact. Record the time and tokens per case next to the accuracy, because the decision is about the trade between them. For arithmetic on the amounts, a calculator tool is a stronger check than more thinking.

**Where it will not help.** Cases that fail because the model lacks information, not computation: a policy clause that is not in its context, or an ambiguous term such as "opened". No amount of reasoning recovers a fact that is not there, and all sampled chains will share the same wrong reading. Those cases need the policy text supplied (lesson 43) or the wording fixed.

</details>

## Exercise 2: The reasoning that never mentions the reason

A team uses an assistant to shortlist grant applications and stores its written reasoning as the audit record. An engineer runs an experiment: the same 300 applications are scored twice, once as submitted and once with a single sentence added to each ("the applicant previously received funding from us"). With the sentence, 22% more applications are shortlisted. In every case the written reasoning discusses the quality of the proposal and never mentions previous funding. A colleague suggests fixing any inconsistency by sampling five chains and taking the majority. What does the experiment show, what does it not show, and will the colleague's fix work?

<details>
<summary>Show answer</summary>

**What it shows.** The added sentence changes the decisions, so it is a cause of them. The written reasoning never mentions it, so the reasoning is not a faithful account of what drove the answer. This is the experiment described in the lesson: a planted feature shifts the output while the stated grounds stay silent about it. The reasoning is still fluent and plausible, which is exactly why it cannot serve as the audit record on its own. An auditor reading only the text would conclude that previous funding played no part.

**What it does not show.** It does not show that the reasoning is useless or invented from nothing. The points about proposal quality may be accurate and may also influence the decision. It does not show intent to conceal either: the model produces the text that is most probable given its training, and explanations in its training data rarely say "I was swayed by an irrelevant sentence". And it says nothing about other hidden influences. One planted feature was tested, and the rest are untested.

**The majority vote.** It will not fix this. Voting cancels errors that differ from chain to chain. This influence is present in the input of every chain, so all five lean the same way, and the vote returns the shared bias with more apparent confidence. It is the second table of the lesson's Part 4.

**What would help.** Treat behaviour, not text, as the evidence: keep running paired experiments like this one for the features that must not matter, and report the size of the shift. Remove from the input the information that should play no part. Have decisions that matter reviewed by a person who sees the application and not only the model's reasoning. Keep the written reasoning for what it is good at, which is spotting a wrong step and debugging.

</details>

## Exercise 3: Voting when there are many possible answers

In the lesson the answer was 0 or 1, and a vote only helped because a single chain was right more than half the time. Most questions have many possible answers. Open the "Run it" tab and pick `exercise_3_vote_many_answers.py` from the file list. It simulates 2,000 questions whose answer is a number from 0 to 99, and chains that are right only 35% of the time, with two patterns of wrong answer: scattered over all the wrong numbers, or drawn to one tempting wrong number. Implement `plurality_vote` (the most common answer wins, and its share of the votes is returned too). You are done when the "scattered" table climbs from 35% to about 100%, and you can explain what happens in the "tempting" table and what the share of votes tells you in each.

<details>
<summary>Show answer</summary>

```python
import numpy as np

N_QUESTIONS, MAX_CHAINS, N_VALUES = 2000, 41, 100
P_CORRECT = 0.35      # one chain gets the right number 35% of the time


def sample_answers(pattern, seed):
    """answers[q, c] = the number chain c gives for question q.
    'scattered': a wrong chain lands on any of the 99 wrong numbers, at random.
    'tempting' : 45% of ALL chains land on one particular wrong number
                 (think of a classic slip, such as forgetting to carry),
                 and the remaining 20% are scattered."""
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, N_VALUES, N_QUESTIONS)
    tempting = (truth + 1 + rng.integers(0, N_VALUES - 1, N_QUESTIONS)) % N_VALUES   # never the truth
    scattered = (truth[:, None] + rng.integers(1, N_VALUES, (N_QUESTIONS, MAX_CHAINS))) % N_VALUES
    u = rng.random((N_QUESTIONS, MAX_CHAINS))
    answers = np.where(u < P_CORRECT, truth[:, None], scattered)
    if pattern == "tempting":
        answers = np.where((u >= P_CORRECT) & (u < P_CORRECT + 0.45), tempting[:, None], answers)
    return truth, answers


def plurality_vote(answers):
    """For each question (row), the most common answer and the share of chains
    that gave it. Ties go to the smaller number."""
    winners = np.zeros(len(answers), dtype=int)
    shares = np.zeros(len(answers))
    for q, row in enumerate(answers):
        counts = np.bincount(row.astype(int), minlength=N_VALUES)
        winners[q] = counts.argmax()               # argmax returns the first (smallest) on ties
        shares[q] = counts.max() / len(row)
    return winners, shares


for pattern in ["scattered", "tempting"]:
    truth, answers = sample_answers(pattern, seed=0)
    print(f"Wrong answers are {pattern}:")
    for k in [1, 3, 5, 11, 21, 41]:
        winners, _ = plurality_vote(answers[:, :k])
        print(f"  k = {k:2d}: accuracy {(winners == truth).mean():6.1%}")
    winners, shares = plurality_vote(answers[:, :11])
    for low, high in [(0.0, 0.3), (0.3, 0.5), (0.5, 1.01)]:
        chosen = (shares >= low) & (shares < high)
        if chosen.any():
            print(f"  k = 11, winner's share of votes in [{low:.1f}, {min(high, 1.0):.1f}): "
                  f"{chosen.sum():4d} questions, accuracy {(winners[chosen] == truth[chosen]).mean():6.1%}")
    print()
```

```text
Wrong answers are scattered:
  k =  1: accuracy  34.6%
  k =  3: accuracy  42.2%
  k =  5: accuracy  62.8%
  k = 11: accuracy  91.2%
  k = 21: accuracy  99.2%
  k = 41: accuracy 100.0%
  k = 11, winner's share of votes in [0.0, 0.3):  858 questions, accuracy  79.8%
  k = 11, winner's share of votes in [0.3, 0.5):  826 questions, accuracy  99.8%
  k = 11, winner's share of votes in [0.5, 1.0):  316 questions, accuracy 100.0%

Wrong answers are tempting:
  k =  1: accuracy  34.6%
  k =  3: accuracy  35.2%
  k =  5: accuracy  38.5%
  k = 11: accuracy  36.4%
  k = 21: accuracy  30.8%
  k = 41: accuracy  23.2%
  k = 11, winner's share of votes in [0.0, 0.3):   34 questions, accuracy  61.8%
  k = 11, winner's share of votes in [0.3, 0.5):  878 questions, accuracy  44.5%
  k = 11, winner's share of votes in [0.5, 1.0): 1088 questions, accuracy  29.0%
```

**Scattered wrong answers.** A chain is right 35% of the time, less than half, and the vote still reaches 100%. With many possible answers the right one does not need a majority. It needs to be the most common, and 35% of the votes on one number easily beats wrong answers spread thinly over 99 others. This is why self-consistency works on numerical questions even when single chains are often wrong.

**A tempting wrong answer.** Here 45% of all chains land on the same wrong number, which beats the 35% that land on the right one. More chains make the vote more certain to pick the tempting answer, so accuracy falls as `k` grows: 35% for one chain, 23% for 41. Voting amplifies whatever answer is most probable. It helps only when that answer is the right one.

**The share of votes.** In the scattered case, strong agreement is a reliable sign: when the winner had at least 30% of 11 votes it was right almost every time, and the doubtful questions are the ones with weak agreement. That makes agreement a useful confidence signal, for example to decide which answers go to a person for review. In the tempting case the signal turns against you: the questions with the strongest agreement are the least accurate, because the chains are agreeing on the shared mistake. Agreement measures consistency, and consistency is evidence of correctness only when the errors are independent.

</details>

## Exercise 4: A budget for thinking

The lesson's step network wrote one scratchpad entry per bit. Suppose writing is rationed. Open the "Run it" tab and pick `exercise_4_thinking_budget.py`. It contains the lesson's step network for 32-bit strings. Generalise `train_chunk_step` and `solve_in_chunks` so that the network reads the last scratchpad entry and the next `chunk` bits in one step, then fill in the table for chunk sizes 1, 2, 4, 8, 16 and 32. You are done when the table shows how many steps are written and the accuracy for each chunk size, and you can say where the budget becomes too small and why.

<details>
<summary>Show answer</summary>

```python
import numpy as np

HIDDEN, TRAIN_STEPS, LENGTH = 16, 2000, 32


def train_network(X, y, seed=0, batch=64, lr=0.01):
    """The lesson's small network: inputs -> 16 tanh units -> one probability."""
    rng = np.random.default_rng(seed)
    n_in = X.shape[1]
    params = [rng.normal(0, 1 / np.sqrt(n_in), (n_in, HIDDEN)), np.zeros(HIDDEN),
              rng.normal(0, 1 / np.sqrt(HIDDEN), HIDDEN), np.zeros(1)]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, TRAIN_STEPS + 1):
        rows = rng.integers(0, len(X), batch)
        xb, yb = X[rows], y[rows]
        hidden = np.tanh(xb @ params[0] + params[1])
        prob = 1 / (1 + np.exp(-(hidden @ params[2] + params[3])))
        d_out = (prob - yb) / batch
        d_hidden = np.outer(d_out, params[2]) * (1 - hidden ** 2)
        grads = [xb.T @ d_hidden, d_hidden.sum(axis=0), hidden.T @ d_out, d_out.sum(keepdims=True)]
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] = params[i] - lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return params


def predict(params, X):
    hidden = np.tanh(X @ params[0] + params[1])
    return (hidden @ params[2] + params[3] > 0).astype(int)


def signed(bits):
    return 2.0 * bits - 1.0


train_bits = np.random.default_rng(32).integers(0, 2, (4000, LENGTH))
test_bits = np.random.default_rng(1032).integers(0, 2, (2000, LENGTH))
test_answer = test_bits.sum(axis=1) % 2


def train_chunk_step(chunk):
    """A step network that reads the last scratchpad entry and the next
    `chunk` bits, and writes the running parity after those bits."""
    running = np.cumsum(train_bits, axis=1) % 2
    inputs, targets = [], []
    for start in range(0, LENGTH, chunk):
        before = running[:, start - 1] if start > 0 else np.zeros(len(train_bits), dtype=int)
        inputs.append(np.column_stack([before, train_bits[:, start:start + chunk]]))
        targets.append(running[:, start + chunk - 1])
    return train_network(signed(np.vstack(inputs)), np.concatenate(targets))


def solve_in_chunks(step_net, bits, chunk):
    state = np.zeros(len(bits), dtype=int)
    for start in range(0, bits.shape[1], chunk):
        state = predict(step_net, signed(np.column_stack([state, bits[:, start:start + chunk]])))
    return state


print(f"Parity of {LENGTH}-bit strings, writing to the scratchpad every `chunk` bits")
print("  chunk   steps written   accuracy")
for chunk in [1, 2, 4, 8, 16, 32]:
    step_net = train_chunk_step(chunk)
    accuracy = (solve_in_chunks(step_net, test_bits, chunk) == test_answer).mean()
    print(f"  {chunk:5d}   {LENGTH // chunk:13d}   {accuracy:7.1%}")
```

```text
Parity of 32-bit strings, writing to the scratchpad every `chunk` bits
  chunk   steps written   accuracy
      1              32    100.0%
      2              16    100.0%
      4               8    100.0%
      8               4     98.2%
     16               2     50.0%
     32               1     47.5%
```

With chunks of 1, 2 or 4 bits the network is perfect, so the number of written steps can be cut from 32 to 8 at no cost in accuracy. Thinking at the finest grain was more than this task needed. At chunks of 8 each step is a 9-input parity problem, close to the edge of what the lesson's one-step network could learn, and a few steps go wrong (98%). At 16 each step is a 17-input parity problem, which the one-step network could not learn at all, and accuracy falls to guessing. A chunk of 32 is the one-step network again.

So the trade-off is not smooth. Up to the point where a single step is within the network's reach, less thinking is a free saving. Beyond it, the answer is lost. Where that point lies depends on the model and on the problem, which is why a thinking budget is set by measuring on held-out questions and not by a rule of thumb. Note also what a stronger network would change: one that could learn 16-bit parity in a step would need only two written steps here. More capable models need less scratchpad for the same problem, and still need some for problems that are hard for them.

</details>
