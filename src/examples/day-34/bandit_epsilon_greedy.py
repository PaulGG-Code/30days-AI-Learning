"""
Lesson 34 Example (part 1 of 2): The multi-armed bandit and epsilon-greedy

The simplest reinforcement learning problem. Five streams run past the camp.
Each day the explorer pans for gold in ONE of them and either finds a nugget
(reward 1) or does not (reward 0). Each stream has a fixed chance of paying,
but the explorer does not know those chances. The only way to learn them is
to try, and every day spent trying a poor stream is a day's gold lost.

  exploit = go to the stream that looks best so far
  explore = try another stream to learn more about it

Epsilon-greedy: with probability epsilon explore (pick a stream at random),
otherwise exploit. This script compares three values of epsilon.

Runs in the browser: numpy and matplotlib only.
"""
import numpy as np
import matplotlib.pyplot as plt

TRUE_CHANCES = np.array([0.20, 0.35, 0.50, 0.65, 0.80])   # hidden from the agent
N_ARMS = len(TRUE_CHANCES)
BEST_ARM = int(np.argmax(TRUE_CHANCES))
DAYS = 1000


def run_bandit(epsilon, rng):
    """One explorer, 1000 days. Returns the reward and the chosen stream for each day."""
    estimates = np.zeros(N_ARMS)        # the agent's estimate of each stream's chance of paying
    pulls = np.zeros(N_ARMS)            # how many times each stream has been tried
    rewards = np.zeros(DAYS)
    choices = np.zeros(DAYS, dtype=int)

    # All the randomness for the run, drawn up front (faster than drawing one at a time).
    explore_draw = rng.random(DAYS)                    # compared with epsilon each day
    random_arm = rng.integers(0, N_ARMS, size=DAYS)    # the stream to try if we explore
    luck = rng.random(DAYS)                            # decides whether the stream pays
    tie_break = rng.random((DAYS, N_ARMS)) * 1e-6      # tiny numbers: ties are broken at random

    for day in range(DAYS):
        if explore_draw[day] < epsilon:
            arm = random_arm[day]                                   # explore
        else:
            arm = int(np.argmax(estimates + tie_break[day]))        # exploit

        reward = 1.0 if luck[day] < TRUE_CHANCES[arm] else 0.0      # the environment answers

        # Update the estimate for this stream: move it towards the new reward.
        # With step size 1/pulls this is exactly the running average of its rewards.
        pulls[arm] += 1
        estimates[arm] = estimates[arm] + (reward - estimates[arm]) / pulls[arm]

        rewards[day] = reward
        choices[day] = arm
    return rewards, choices, estimates


# --- One explorer, epsilon = 0.1: watch the estimates form --------------------
rng = np.random.default_rng(0)
rewards, choices, estimates = run_bandit(0.1, rng)
print("One explorer with epsilon = 0.1, after 1000 days")
print("  stream   true chance   estimate   days spent there")
for arm in range(N_ARMS):
    print(f"  {arm + 1:6d}   {TRUE_CHANCES[arm]:11.2f}   {estimates[arm]:8.2f}   {int((choices == arm).sum()):16d}")
print(f"  Nuggets found: {int(rewards.sum())} of a possible {DAYS}"
      f" (always choosing the best stream would average {int(TRUE_CHANCES[BEST_ARM] * DAYS)})")

# --- Many explorers: compare three values of epsilon --------------------------
# One run is partly luck, so we average 200 independent explorers per setting.
N_RUNS = 200
print(f"\nAverage over {N_RUNS} explorers")
print("  epsilon   nuggets per day   days on the best stream   explorers who end on the best stream")
curves = {}
for epsilon in [0.0, 0.1, 0.5]:
    all_rewards = np.zeros((N_RUNS, DAYS))
    best_days = 0
    ended_on_best = 0
    for run in range(N_RUNS):
        rewards, choices, estimates = run_bandit(epsilon, rng)
        all_rewards[run] = rewards
        best_days += (choices == BEST_ARM).sum()
        ended_on_best += int(np.argmax(estimates) == BEST_ARM)
    curves[epsilon] = all_rewards.mean(axis=0)          # average reward on each day
    print(f"  {epsilon:7.1f}   {all_rewards.mean():15.3f}   {best_days / (N_RUNS * DAYS):22.0%}"
          f"   {ended_on_best / N_RUNS:35.0%}")

print("\n  epsilon 0.0 never explores: it settles on the first stream that pays and never finds out better.")
print("  epsilon 0.5 finds the best stream but keeps wasting half its days on random ones.")
print("  epsilon 0.1 is the best of the three here: enough exploring to find the best stream, not much more.")

# --- Plot: average reward per day ---------------------------------------------
window = 25
plt.figure(figsize=(7, 4))
for epsilon, curve in curves.items():
    smooth = np.convolve(curve, np.ones(window) / window, mode="valid")
    plt.plot(range(window - 1, DAYS), smooth, label=f"epsilon = {epsilon}")
plt.axhline(TRUE_CHANCES[BEST_ARM], color="gray", linestyle="--", label="best possible")
plt.xlabel("day")
plt.ylabel("average nuggets per day")
plt.title("Explore or exploit? Three explorers on five streams")
plt.legend()
plt.tight_layout()
plt.show()
