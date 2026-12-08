"""
Lesson 76, Exercise 3: Audit a verifier, then repair it

Same task as the lesson: write a program of +1, +5, +20 and stop that turns
0 into the target. A colleague wrote a new verifier, `reached_verifier`,
trained a policy against it and reports a pass rate of about 95%.

The script runs as it is and reproduces that report. Your job is to find out
what the policy really learned, and to fix the verifier.
"""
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
    # TODO 3: write a verifier without the flaw you found. (Placeholder: the flawed one.)
    return reached_verifier(value, target)


def audit(theta):
    """A held-out check: used only for measuring, never as the training reward."""
    # TODO 1: return the pass rate of this policy on ALL_TARGETS according to
    # strict_verifier (pass_rate does the work). Placeholder: not a number.
    return float("nan")


for name, verifier in [("reached_verifier", reached_verifier), ("repaired_verifier", repaired_verifier)]:
    policy = train(verifier, any_target)
    print(f"Trained against {name}:")
    print(f"  pass rate according to the training verifier: {pass_rate(policy, verifier, ALL_TARGETS):5.1%}")
    print(f"  pass rate on the held-out audit:              {audit(policy):5.1%}")
    # TODO 2: print what the policy writes for targets 4 and 37
    # (typical_program(policy, target) returns it as text).
    print()
