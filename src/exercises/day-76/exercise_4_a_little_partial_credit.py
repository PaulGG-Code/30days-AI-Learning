"""
Lesson 76, Exercise 4: A little partial credit

The lesson showed two failures. Trained on the hard targets only, with a
strict pass/fail reward, the policy rarely sees a reward and learns slowly
and unreliably. Trained on closeness alone, it settles for "close".

Here you mix the two: reward = exact hit + weight * closeness, and you look
for a weight that gets the exploration benefit without the bad habit.

The script runs as it is, but `mixed_verifier` ignores the weight, and only
weight 0.0 is tried.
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


def closeness_verifier(value, target):
    """Partial credit: 1 for an exact hit, less the further away, 0 beyond 20."""
    return 1.0 - np.minimum(np.abs(value - target), 20) / 20.0


def mixed_verifier(weight):
    """Full marks for an exact hit, plus `weight` times the partial credit."""
    def verifier(value, target):
        # TODO 1: add weight * closeness_verifier(value, target) to the strict score.
        return strict_verifier(value, target)
    return verifier


print("Training on the HARD targets only. Reward = exact hit + weight * closeness.")
print("  weight   strict pass rate on the hard targets, 3 seeds      mean")
for weight in [0.0]:                 # TODO 2: try [0.0, 0.1, 0.3, 1.0, 3.0]
    rates = [pass_rate(train(mixed_verifier(weight), hard_only, seed=seed), strict_verifier, HARD_TARGETS, 200)
             for seed in range(3)]
    print(f"  {weight:6.1f}   {'  '.join(f'{r:6.1%}' for r in rates)}                      {np.mean(rates):6.1%}")
# TODO 3: train once more with weight 3.0 and print typical_program(policy, 39)
# to see what the policy settles for.
