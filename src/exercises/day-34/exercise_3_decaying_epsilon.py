"""
Lesson 34, Exercise 3: Explore early, exploit late

The lesson's bandit used a fixed epsilon. With epsilon = 0.1 the explorer
still spends one day in ten on a random stream on day 1000, long after it
knows which stream is best. A better plan: explore a lot at the start and
less and less as the estimates firm up.

The script runs as it is, but epsilon_for_day returns 0.1 every day, so the
"decaying" agent scores the same as the fixed one. Fill in the TODO.
"""
import numpy as np

TRUE_CHANCES = np.array([0.20, 0.35, 0.50, 0.65, 0.80])   # hidden from the agent
N_ARMS = len(TRUE_CHANCES)
BEST_ARM = int(np.argmax(TRUE_CHANCES))
DAYS = 1000
N_RUNS = 200


def fixed_epsilon(day):
    return 0.1


def epsilon_for_day(day):
    """How likely the agent is to explore on this day (day counts from 0)."""
    # TODO: return a value that starts near 1.0 and shrinks as the days pass.
    #   One simple schedule is 1 / (1 + day / 10):
    #   day 0 -> 1.00, day 10 -> 0.50, day 90 -> 0.10, day 990 -> 0.01.
    #   Try it, then try dividing by 5 or by 50 instead of 10 and compare.
    return 0.1                                 # placeholder: no decay yet


def run_bandit(schedule, rng):
    """One explorer, 1000 days, using schedule(day) as its epsilon. Same agent as the lesson."""
    estimates = np.zeros(N_ARMS)
    pulls = np.zeros(N_ARMS)
    rewards = np.zeros(DAYS)
    choices = np.zeros(DAYS, dtype=int)
    explore_draw = rng.random(DAYS)
    random_arm = rng.integers(0, N_ARMS, size=DAYS)
    luck = rng.random(DAYS)
    tie_break = rng.random((DAYS, N_ARMS)) * 1e-6
    for day in range(DAYS):
        if explore_draw[day] < schedule(day):
            arm = random_arm[day]                                   # explore
        else:
            arm = int(np.argmax(estimates + tie_break[day]))        # exploit
        reward = 1.0 if luck[day] < TRUE_CHANCES[arm] else 0.0
        pulls[arm] += 1
        estimates[arm] = estimates[arm] + (reward - estimates[arm]) / pulls[arm]
        rewards[day] = reward
        choices[day] = arm
    return rewards, choices


print(f"Average over {N_RUNS} explorers, {DAYS} days each (best possible: 0.800 nuggets per day)\n")
print("  agent               nuggets per day   days on the best stream   nuggets per day, last 200 days")
for name, schedule in [("fixed epsilon 0.1", fixed_epsilon), ("decaying epsilon", epsilon_for_day)]:
    rng = np.random.default_rng(1)             # the same random numbers for both agents
    all_rewards = np.zeros((N_RUNS, DAYS))
    best_days = 0
    for run in range(N_RUNS):
        rewards, choices = run_bandit(schedule, rng)
        all_rewards[run] = rewards
        best_days += (choices == BEST_ARM).sum()
    print(f"  {name:<18}  {all_rewards.mean():15.3f}   {best_days / (N_RUNS * DAYS):22.0%}"
          f"   {all_rewards[:, -200:].mean():30.3f}")
