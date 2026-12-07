"""
Lesson 76: Reinforcement learning when a program can check the answer

The task: write a short program that turns 0 into a target number.
Instructions: +1, +5, +20 and stop. At most 10 instructions.
A VERIFIER runs the program and says pass or fail. Nobody shows the policy
a correct program: it must find them by trying, guided only by the verifier.

  Part 1  The task, the verifier, and how rarely random programs pass.
  Part 2  REINFORCE: sample programs, score them, make the ones that scored
          above average more probable.
  Part 3  Sparse rewards: hard targets alone teach slowly; easy ones mixed in help.
  Part 4  The baseline: same answer on average, far less noise.
  Part 5  Partial credit: a kinder reward, and a policy that settles for "close".
  Part 6  A flawed verifier, the policy that exploits it, and the held-out
          strict check that catches it.

Only numpy. Deterministic.
"""
import numpy as np

ADD = np.array([1, 5, 20, 0])                 # what each instruction adds
NAMES = ["+1", "+5", "+20", "stop"]
STOP, MAX_TARGET, MAX_LEN = 3, 40, 10
ALL_TARGETS = np.arange(1, MAX_TARGET + 1)
HARD_TARGETS = np.array([29, 33, 34, 38, 39])  # each needs 6 to 8 instructions


# --- Verifiers: (final value, target) -> reward ----------------------------------------
def strict_verifier(value, target):
    return (value == target).astype(float)                    # 1 = pass, 0 = fail


def closeness_verifier(value, target):
    """Partial credit: 1 for an exact hit, less the further away, 0 beyond 20."""
    return 1.0 - np.minimum(np.abs(value - target), 20) / 20.0


def flawed_verifier(value, target):
    """A careless checker: it compares only the LAST DIGIT of the result."""
    return (value % 10 == target % 10).astype(float)


# --- The policy: a table of scores, one row per "gap" (target minus current value) -----
# Row 0 is "overshot". theta[row] -> softmax -> probabilities of the four instructions.
def new_policy():
    return np.zeros((MAX_TARGET + 2, 4))


def run_programs(theta, targets, rng):
    """Sample one program per target. Returns final values and, for every step,
    the state, the instruction chosen, its probabilities and whether it counted."""
    table = np.exp(theta - theta.max(axis=1, keepdims=True))
    table /= table.sum(axis=1, keepdims=True)            # softmax of every row at once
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


def policy_gradient(theta, targets, rewards, states, actions, probs, counted, use_baseline):
    """REINFORCE. For each step taken: (reward - baseline) * d log p(action) / d theta,
    and d log p(action) / d scores is (1 for the chosen instruction) - probabilities."""
    baseline = rewards.mean() if use_baseline else 0.0
    weight = (rewards - baseline)[None, :] * counted           # one number per step
    grad = np.zeros(theta.size)
    np.add.at(grad, (states * 4 + actions).ravel(), weight.ravel())             # chosen: +1
    for a in range(4):                                                          # all: -prob
        grad -= np.bincount((states * 4 + a).ravel().astype(int), (weight * probs[:, :, a]).ravel(), theta.size)
    return grad.reshape(theta.shape) / len(targets)


def train(verifier, pick_targets, use_baseline=True, seed=0, updates=200, batch=128,
          lr=3.0, curriculum=False, history=None):
    rng = np.random.default_rng(seed)
    theta, limit = new_policy(), 5
    for update in range(updates):
        if history is not None and update % 40 == 0:
            history.append((update, pass_rate(theta, strict_verifier, ALL_TARGETS)))
        targets = rng.integers(1, limit + 1, batch) if curriculum else pick_targets(rng, batch)
        value, states, actions, probs, counted = run_programs(theta, targets, rng)
        rewards = verifier(value, targets)
        theta += lr * policy_gradient(theta, targets, rewards, states, actions, probs, counted, use_baseline)
        if curriculum and rewards.mean() > 0.8 and limit < MAX_TARGET:
            limit += 5                                         # mastered: add harder targets
    return theta


def pass_rate(theta, verifier, targets, tries=20):
    """Average verifier score over `tries` sampled programs per target (fixed seed)."""
    repeated = np.repeat(targets, tries)
    return verifier(run_programs(theta, repeated, np.random.default_rng(99))[0], repeated).mean()


def typical_program(theta, target):
    """The most probable instruction at every step, as text."""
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


# --- Part 1 ---------------------------------------------------------------------------------
print("PART 1. The task and its verifier")
print("  A program that passes for target 37:  +20 +5 +5 +5 +1 +1 stop  -> 37")
untrained = new_policy()
print(f"  Random programs that pass: {pass_rate(untrained, strict_verifier, ALL_TARGETS, 500):.1%} over all targets,"
      f" {pass_rate(untrained, strict_verifier, HARD_TARGETS, 4000):.1%} on the hard ones {HARD_TARGETS.tolist()}")

# --- Part 2 ---------------------------------------------------------------------------------
print("\nPART 2. REINFORCE with the strict verifier (reward 1 = pass, 0 = fail)")
history = []
policy = train(strict_verifier, any_target, history=history)
for update, rate in history + [(200, pass_rate(policy, strict_verifier, ALL_TARGETS))]:
    print(f"  after {update:3d} updates: pass rate {rate:5.1%}")
print(f"  What it now writes for 37:  {typical_program(policy, 37)}")

# --- Part 3 ---------------------------------------------------------------------------------
print("\nPART 3. Sparse rewards: pass rate on the HARD targets after the same 200 updates")
print("  practised on                    3 runs (different seeds)      mean")
for label, pick_targets, curriculum in [("the hard targets only", hard_only, False),
                                        ("all targets, mixed", any_target, False),
                                        ("curriculum, easy first", any_target, True)]:
    rates = [pass_rate(train(strict_verifier, pick_targets, seed=seed, curriculum=curriculum),
                       strict_verifier, HARD_TARGETS, 200) for seed in range(3)]
    print(f"  {label:28s}  {'  '.join(f'{r:6.1%}' for r in rates)}   {np.mean(rates):8.1%}")

# --- Part 4 ---------------------------------------------------------------------------------
# The same verifier with a different marking scheme: 5 marks for any program
# that runs, plus 1 if it is right. The best programs are the same.
def marks_5_or_6(value, target):
    return 5.0 + strict_verifier(value, target)


def gradient_noise(verifier, use_baseline, batches=100):
    """Spread of the gradient estimate between batches, at the Part 2 policy."""
    rng = np.random.default_rng(5)
    grads = []
    for _ in range(batches):
        targets = any_target(rng, 128)
        value, states, actions, probs, counted = run_programs(policy, targets, rng)
        grads.append(policy_gradient(policy, targets, verifier(value, targets),
                                     states, actions, probs, counted, use_baseline))
    grads = np.array(grads)
    return ((grads - grads.mean(axis=0)) ** 2).sum(axis=(1, 2)).mean()


print("\nPART 4. With and without a baseline (5 training runs each, different seeds)")
print("  marks fail/pass   baseline   gradient noise   strict pass rate: lowest  mean  highest")
reference = gradient_noise(strict_verifier, True)
for label, verifier, use_baseline in [("0 / 1", strict_verifier, True), ("0 / 1", strict_verifier, False),
                                      ("5 / 6", marks_5_or_6, True), ("5 / 6", marks_5_or_6, False)]:
    rates = [pass_rate(train(verifier, any_target, use_baseline, seed), strict_verifier, ALL_TARGETS)
             for seed in range(5)]
    noise = gradient_noise(verifier, use_baseline) / reference
    print(f"  {label:^15s}   {'yes' if use_baseline else 'no ':^8s}   {noise:11.1f}x     "
          f"{min(rates):19.1%} {np.mean(rates):6.1%} {max(rates):6.1%}")

# --- Part 5 ---------------------------------------------------------------------------------
print("\nPART 5. Partial credit: reward = closeness to the target")
near = train(closeness_verifier, any_target)
print(f"  average closeness reward: {pass_rate(near, closeness_verifier, ALL_TARGETS):.2f} out of 1")
print(f"  strict pass rate:         {pass_rate(near, strict_verifier, ALL_TARGETS):5.1%}")
print(f"  What it writes for 37:  {typical_program(near, 37)}")

# --- Part 6 ---------------------------------------------------------------------------------
print("\nPART 6. Training against a flawed verifier (it checks only the last digit)")
gamed = train(flawed_verifier, any_target)
print(f"  pass rate according to the flawed verifier: {pass_rate(gamed, flawed_verifier, ALL_TARGETS):5.1%}")
print(f"  pass rate on the held-out strict check:     {pass_rate(gamed, strict_verifier, ALL_TARGETS):5.1%}")
for target in [37, 20, 4]:
    print(f"  What it writes for {target:2d}:  {typical_program(gamed, target)}")
print("  The policy did what was rewarded. Only the check it never trained on shows the gap.")
