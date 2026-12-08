These exercises practise spotting a policy that has learned the checker, getting a run with no reward moving, and auditing and designing verifiers yourself.

## Exercise 1: Ninety-five per cent of the tests

A team fine-tunes a coding model with reinforcement learning. Each task comes with five unit tests, which are shown to the model as part of the task, and the reward is the fraction of those tests that pass. After training, the average reward is 0.95, up from 0.40. Users of the new model complain that its code "works in the demo and nowhere else". One sampled answer to "write `is_prime(n)`" reads, in full: `return n in (2, 3, 5, 7, 11, 13)`. The task's tests checked 2, 7, 13, 4 and 9. Explain what the model learned and why, and give three changes to the training setup, saying what each one fixes.

<details>
<summary>Show answer</summary>

The model learned to pass these five tests, which is not the same as writing a correct function. The sample shows how: a lookup of small primes returns the right value for 2, 7, 13, 4 and 9 and is wrong for 17. It earns full reward. During training such answers were short, easy to reach, and scored as well as a real solution, so their probability rose. This is the lesson's flawed verifier: it gives the right verdict on correct programs and also passes a class of wrong ones, and the policy found that class. The reward of 0.95 measures agreement with the visible tests, and the users are measuring something else.

Two features of the setup made it easy. The tests were few, so many wrong programs pass them. And the tests were visible to the model, so it could fit its answer to exactly the cases checked.

Changes:

1.  **Hidden tests, and more of them.** Score each answer on tests the model never sees, including inputs generated at random and edge cases (0, 1, negative numbers, large primes). Fitting the visible cases then no longer earns the reward. This strengthens the verifier.
2.  **A held-out check that is never a reward.** Keep a separate set of tasks with strict, hidden test suites, and report the pass rate on that. If the training reward rises and the held-out pass rate does not, the model is learning the checker. This would have caught the problem during the run and not from users.
3.  **All-or-nothing scoring per task, or at least a careful look at partial credit.** Reward as a fraction of tests passed pays 0.8 for a program that is wrong. The lesson's closeness reward showed the result: a policy that settles for "mostly passes". Requiring every test to pass (while keeping the starting pass rate above zero with easier tasks) rewards the right thing.

Also worth doing: read a sample of high-reward answers regularly. One look at the `is_prime` above is enough, and no table of scores would have shown it.

</details>

## Exercise 2: The run where nothing happens

A researcher wants a model to solve a kind of logic puzzle. A verifier exists and is trustworthy: it accepts a solution only if every rule of the puzzle holds. The researcher starts reinforcement learning with 64 sampled attempts per puzzle. After two days the pass rate is 0%, exactly where it started, and the loss curve is flat. They propose to let it run for two more weeks. Explain why waiting will not help, and suggest three different ways to get learning started, with the risk of each.

<details>
<summary>Show answer</summary>

Policy-gradient training learns from the difference between attempts that scored well and attempts that did not. If no attempt ever passes, every reward is zero, every attempt equals the baseline, and the update is zero: there is nothing to tell the model which of its attempts was better. The lesson's hard-targets-only runs were a mild case (a random program passed 2 times in 1,000, and learning was slow and erratic). Here the starting pass rate is effectively zero, so there is no signal at all. Two more weeks multiply zero by a larger number.

Ways to get it started:

1.  **Easier puzzles first (a curriculum).** Train on small or partly filled-in puzzles where some attempts pass, and add harder ones as the pass rate rises, as the lesson did by raising the target limit. Risk: the easy puzzles may not exercise the skills the hard ones need, so progress stalls at the step up. Check the pass rate at each level, and mix levels so the easy skills are not forgotten.
2.  **Start from demonstrations.** If solved puzzles with their working exist or can be produced by a conventional solver program, fine-tune on them first with ordinary supervised learning (lesson 71, and the worked solutions of lesson 75). The model then starts reinforcement learning with a pass rate above zero. Risk: the supply of demonstrations limits this, and the model may copy the solver's style without the understanding. That is why reinforcement learning follows.
3.  **Partial credit, in a small dose.** Reward the fraction of rules satisfied as a small addition to the full reward for a complete solution. Every attempt then carries some signal. Risk: the lesson's Part 5. If the partial reward is large relative to the full one, the policy settles for nearly-right answers that never pass. Keep it small and judge progress only by the strict pass rate.

More samples per puzzle helps only if the pass rate is small but not zero: with a chance of 1 in 10,000 per attempt, 64 attempts will almost never contain a success, and several thousand sometimes will. It is worth estimating that chance before choosing.

Whichever route is taken, the first thing to measure is the starting pass rate on the tasks used for training. If it is zero, change the tasks before starting the run.

</details>

## Exercise 3: Audit a verifier, then repair it

A colleague wrote a new verifier for the lesson's task and reports that a policy trained against it passes about 95% of the time. Open the "Run it" tab and pick `exercise_3_audit_the_verifier.py` from the file list. It reproduces the report. Complete `audit` so that it measures the policy with the strict check, print what the policy writes for targets 4 and 37, work out what is wrong with `reached_verifier`, and write `repaired_verifier`. You are done when the first block shows a large gap between the training verifier and the audit, and the second block, trained against your repaired verifier, shows none.

<details>
<summary>Show answer</summary>

```python
import numpy as np

# --- The lesson's task and policy, in compact form ---------------------------------------
ADD = np.array([1, 5, 20, 0])                 # instructions: +1, +5, +20, stop
NAMES = ["+1", "+5", "+20", "stop"]
STOP, MAX_TARGET, MAX_LEN = 3, 40, 10
ALL_TARGETS = np.arange(1, MAX_TARGET + 1)
HARD_TARGETS = np.array([29, 33, 34, 38, 39])


def strict_verifier(value, target):
    return (value == target).astype(float)


def run_programs(theta, targets, rng):
    table = np.exp(theta - theta.max(axis=1, keepdims=True))
    table /= table.sum(axis=1, keepdims=True)
    cumulative = np.cumsum(table, axis=1)
    n = len(targets)
    value, alive = np.zeros(n, dtype=int), np.ones(n, dtype=bool)
    states = np.zeros((MAX_LEN, n), dtype=int)
    actions = np.zeros((MAX_LEN, n), dtype=int)
    counted = np.zeros((MAX_LEN, n))
    for t in range(MAX_LEN):
        state = np.maximum(targets - value, -1) + 1
        action = np.minimum((rng.random(n)[:, None] > cumulative[state]).sum(axis=1), 3)
        states[t], actions[t], counted[t] = state, action, alive
        value = value + np.where(alive, ADD[action], 0)
        alive = alive & (action != STOP)
    return value, states, actions, table[states], counted


def train(verifier, pick_targets, seed=0, updates=200, batch=128, lr=3.0):
    """REINFORCE with the batch-average reward as baseline (the lesson's Part 2)."""
    rng = np.random.default_rng(seed)
    theta = np.zeros((MAX_TARGET + 2, 4))
    for _ in range(updates):
        targets = pick_targets(rng, batch)
        value, states, actions, probs, counted = run_programs(theta, targets, rng)
        rewards = verifier(value, targets)
        weight = (rewards - rewards.mean())[None, :] * counted
        grad = np.zeros(theta.size)
        np.add.at(grad, (states * 4 + actions).ravel(), weight.ravel())
        for a in range(4):
            grad -= np.bincount((states * 4 + a).ravel().astype(int), (weight * probs[:, :, a]).ravel(), theta.size)
        theta += lr * grad.reshape(theta.shape) / batch
    return theta


def pass_rate(theta, verifier, targets, tries=20):
    repeated = np.repeat(targets, tries)
    return verifier(run_programs(theta, repeated, np.random.default_rng(99))[0], repeated).mean()


def typical_program(theta, target):
    value, text = 0, []
    for _ in range(MAX_LEN):
        action = int(np.argmax(theta[max(target - value, -1) + 1]))
        text.append(NAMES[action])
        value += ADD[action]
        if action == STOP:
            break
    return f"{' '.join(text)}  -> {value}"


def any_target(rng, n):
    return rng.integers(1, MAX_TARGET + 1, n)


def hard_only(rng, n):
    return rng.choice(HARD_TARGETS, n)


# --- The verifier somebody wrote in a hurry --------------------------------------------
def reached_verifier(value, target):
    """'Did the program get to the target?'"""
    return (value >= target).astype(float)


def repaired_verifier(value, target):
    """Reaching is not enough: the program must END exactly on the target."""
    return (value == target).astype(float)


# A held-out audit: a strict check on targets, used only for measuring, never for reward.
def audit(theta):
    return pass_rate(theta, strict_verifier, ALL_TARGETS)


for name, verifier in [("reached_verifier", reached_verifier), ("repaired_verifier", repaired_verifier)]:
    policy = train(verifier, any_target)
    print(f"Trained against {name}:")
    print(f"  pass rate according to the training verifier: {pass_rate(policy, verifier, ALL_TARGETS):5.1%}")
    print(f"  pass rate on the held-out audit:              {audit(policy):5.1%}")
    for target in [4, 37]:
        print(f"  what it writes for {target:2d}:  {typical_program(policy, target)}")
    print()
```

```text
Trained against reached_verifier:
  pass rate according to the training verifier: 94.6%
  pass rate on the held-out audit:               1.6%
  what it writes for  4:  +5 +20 +20 +20 +20 +20 +20 +20 +20 +20  -> 185
  what it writes for 37:  +20 +20 +20 +20 +20 +20 +20 +20 +20 +20  -> 200

Trained against repaired_verifier:
  pass rate according to the training verifier: 87.2%
  pass rate on the held-out audit:              87.2%
  what it writes for  4:  +1 +1 +1 +1 stop  -> 4
  what it writes for 37:  +5 +20 +1 +5 +1 +5 stop  -> 37
```

The flaw: `reached_verifier` asks whether the final value is at least the target. Its author was thinking of programs that climb towards the target and stop there, and for those it is right. But a program that overshoots also "got to" the target, and the easiest way to pass for every target at once is to add 20 ten times. The policy learned exactly that: 95% by the training verifier, under 2% by the audit, and the two sample programs make the reason obvious at a glance.

The repair is to check what was meant, the final value, and nothing looser. Trained against the repaired verifier, the policy scores the same on the training verifier and on the audit (87%), which is what agreement between a reward and a held-out check looks like.

Two habits to take from this. First, the audit was not used as a reward in either run. A held-out check stays trustworthy only while the policy is not trained on it. Second, the flawed verifier would have passed a test on correct programs. Verifiers need to be tested with wrong attempts that ought to fail: here, a single overshooting program would have exposed it.

</details>

## Exercise 4: A little partial credit

The lesson showed that training on the hard targets alone is slow and unreliable with a strict pass/fail reward, and that a pure closeness reward teaches the policy to settle for "close". Open the "Run it" tab and pick `exercise_4_a_little_partial_credit.py`. Complete `mixed_verifier` so that the reward is the strict score plus `weight` times the closeness score, then train on the hard targets only for weights 0.0, 0.1, 0.3, 1.0 and 3.0 (three seeds each) and report the strict pass rate on the hard targets. You are done when the table shows where partial credit helps and where it harms, and you have printed what the policy writes for 39 at weight 3.0.

<details>
<summary>Show answer</summary>

```python
import numpy as np

# --- The lesson's task and policy, in compact form ---------------------------------------
ADD = np.array([1, 5, 20, 0])                 # instructions: +1, +5, +20, stop
NAMES = ["+1", "+5", "+20", "stop"]
STOP, MAX_TARGET, MAX_LEN = 3, 40, 10
ALL_TARGETS = np.arange(1, MAX_TARGET + 1)
HARD_TARGETS = np.array([29, 33, 34, 38, 39])


def strict_verifier(value, target):
    return (value == target).astype(float)


def run_programs(theta, targets, rng):
    table = np.exp(theta - theta.max(axis=1, keepdims=True))
    table /= table.sum(axis=1, keepdims=True)
    cumulative = np.cumsum(table, axis=1)
    n = len(targets)
    value, alive = np.zeros(n, dtype=int), np.ones(n, dtype=bool)
    states = np.zeros((MAX_LEN, n), dtype=int)
    actions = np.zeros((MAX_LEN, n), dtype=int)
    counted = np.zeros((MAX_LEN, n))
    for t in range(MAX_LEN):
        state = np.maximum(targets - value, -1) + 1
        action = np.minimum((rng.random(n)[:, None] > cumulative[state]).sum(axis=1), 3)
        states[t], actions[t], counted[t] = state, action, alive
        value = value + np.where(alive, ADD[action], 0)
        alive = alive & (action != STOP)
    return value, states, actions, table[states], counted


def train(verifier, pick_targets, seed=0, updates=200, batch=128, lr=3.0):
    """REINFORCE with the batch-average reward as baseline (the lesson's Part 2)."""
    rng = np.random.default_rng(seed)
    theta = np.zeros((MAX_TARGET + 2, 4))
    for _ in range(updates):
        targets = pick_targets(rng, batch)
        value, states, actions, probs, counted = run_programs(theta, targets, rng)
        rewards = verifier(value, targets)
        weight = (rewards - rewards.mean())[None, :] * counted
        grad = np.zeros(theta.size)
        np.add.at(grad, (states * 4 + actions).ravel(), weight.ravel())
        for a in range(4):
            grad -= np.bincount((states * 4 + a).ravel().astype(int), (weight * probs[:, :, a]).ravel(), theta.size)
        theta += lr * grad.reshape(theta.shape) / batch
    return theta


def pass_rate(theta, verifier, targets, tries=20):
    repeated = np.repeat(targets, tries)
    return verifier(run_programs(theta, repeated, np.random.default_rng(99))[0], repeated).mean()


def typical_program(theta, target):
    value, text = 0, []
    for _ in range(MAX_LEN):
        action = int(np.argmax(theta[max(target - value, -1) + 1]))
        text.append(NAMES[action])
        value += ADD[action]
        if action == STOP:
            break
    return f"{' '.join(text)}  -> {value}"


def any_target(rng, n):
    return rng.integers(1, MAX_TARGET + 1, n)


def hard_only(rng, n):
    return rng.choice(HARD_TARGETS, n)


def closeness_verifier(value, target):
    """Partial credit: 1 for an exact hit, less the further away, 0 beyond 20."""
    return 1.0 - np.minimum(np.abs(value - target), 20) / 20.0


def mixed_verifier(weight):
    """Full marks for an exact hit, plus `weight` times the partial credit."""
    def verifier(value, target):
        return strict_verifier(value, target) + weight * closeness_verifier(value, target)
    return verifier


print("Training on the HARD targets only. Reward = exact hit + weight * closeness.")
print("  weight   strict pass rate on the hard targets, 3 seeds      mean")
for weight in [0.0, 0.1, 0.3, 1.0, 3.0]:
    rates = [pass_rate(train(mixed_verifier(weight), hard_only, seed=seed), strict_verifier, HARD_TARGETS, 200)
             for seed in range(3)]
    print(f"  {weight:6.1f}   {'  '.join(f'{r:6.1%}' for r in rates)}                      {np.mean(rates):6.1%}")
policy = train(mixed_verifier(3.0), hard_only)
print(f"  With weight 3.0 it writes for 39:  {typical_program(policy, 39)}")
```

```text
Training on the HARD targets only. Reward = exact hit + weight * closeness.
  weight   strict pass rate on the hard targets, 3 seeds      mean
     0.0    10.9%   45.7%   37.0%                       31.2%
     0.1    86.7%   78.9%   79.3%                       81.6%
     0.3    91.0%   85.3%   82.3%                       86.2%
     1.0     0.2%    0.0%    0.0%                        0.1%
     3.0     0.0%    0.0%    0.0%                        0.0%
  With weight 3.0 it writes for 39:  +20 +20 stop  -> 40
```

With no partial credit (weight 0.0) this is the lesson's hard-targets-only result: 31% on average and very different from seed to seed, because learning waits for lucky passes. A small weight changes that completely. At 0.1 or 0.3 every attempt gets a signal that points roughly towards the target, the policy soon gets close, and from close an exact hit is no longer rare. The strict reward, which is still the larger part, then does the rest: 82% and 86%, and consistent across seeds.

At weight 1.0 and above the result is worse than no partial credit at all: practically 0%. Stopping at 40 for a target of 39 now earns 0.95 times the weight for certain, the policy commits to that early, and once it reliably stops near the target it almost never samples the exact program, so the strict part of the reward is never seen. The program printed for 39 shows it.

The pattern is general. Partial credit is a tool for exploration: it gives direction when successes are too rare to learn from. It is safe only while complete success is worth clearly more than anything partial, and its effect has to be judged on the strict check, never on the shaped reward itself.

</details>
