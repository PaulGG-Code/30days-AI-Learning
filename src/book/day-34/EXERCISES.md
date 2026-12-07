These exercises practise the lesson's ideas: describing a problem in reinforcement learning terms, applying the Q-learning update by hand, balancing exploration against exploitation, and seeing what a badly chosen reward does.

## Exercise 1: The robot vacuum

A company trains a robot vacuum cleaner with reinforcement learning. The robot has a camera, wheels, a suction motor and a dust sensor in its intake. The engineers decide to give it a reward of +1 every time the sensor detects dust being sucked up.

1. Name the agent, the environment, a reasonable state, the actions and what an episode could be.
2. Describe one way the robot could earn a high reward without doing what the engineers want.
3. Suggest a reward that is closer to what they mean, and say what could still go wrong with it.

<details>
<summary>Show answer</summary>

**1.** The agent is the robot's control program. The environment is the room: floor, furniture, dirt, and the robot's own body and battery. A state could be the camera image plus the dust-sensor reading and the battery level (in a simplified version, the robot's position and which patches of floor are dirty). The actions are the motor commands: drive forward, turn left, turn right, suction on or off. An episode could be one cleaning session, from leaving the dock until the battery runs low or a time limit is reached.

**2.** The reward pays for dust passing the sensor, not for a clean room. An agent that maximises it might learn to go over the same dirty patch again and again while ignoring the rest of the room, to knock over a plant pot because spilled soil is a rich source of reward, or, if it can, to dump its dust and collect it again. Each of these scores well and leaves the house no cleaner. This is reward mis-specification: the agent optimises what was written down, not what was meant.

**3.** Reward the outcome you care about: for example, a reward at the end of the episode based on how much of the floor is clean, with a small penalty for each minute taken and a large one for collisions. This is closer to the goal, but it has costs. A reward that only arrives at the end is sparse, so learning is slower. Measuring "how clean is the floor" needs a sensor the robot may not have. And any measurement can be gamed in its own way: a robot judged by its camera might learn to avoid looking at the dirty corners. There is no perfect reward. The practical answer is to watch what the trained agent does, as the lesson did by printing the policy, and not to trust the reward total alone.

</details>

## Exercise 2: One update by hand

An agent on the lesson's plateau is in cell A. It takes the action "right", receives a reward of -1, and lands in cell B. The episode has not ended. Before the step, the table says:

*   `Q[A, right] = 2.0`
*   `Q[B]` for up, right, down, left is `[1.0, 6.0, 4.0, -3.0]`

The learning rate `alpha` is 0.5 and the discount factor `gamma` is 0.9.

1. Compute the new value of `Q[A, right]`.
2. Suppose instead that B was the hut, so the reward was +10 and the episode ended. What is the new `Q[A, right]` then?
3. In part 1, which action will an epsilon-greedy agent with `epsilon = 0.1` take next, from cell B?

<details>
<summary>Show answer</summary>

**1.** The best value available from B is the largest entry of `Q[B]`, which is 6.0 (for "right").

*   `target = reward + gamma * best_next = -1 + 0.9 * 6.0 = 4.4`
*   The surprise is `target - Q[A, right] = 4.4 - 2.0 = 2.4`
*   `new Q[A, right] = 2.0 + 0.5 * 2.4 = 3.2`

The step itself cost 1, but it led somewhere better than the table expected, so the value of taking it goes up. Only this one entry changes. Nothing in `Q[B]` is touched.

**2.** The episode ended, so there is no future to add and `best_next` is 0, whatever numbers are stored for the hut's cell.

*   `target = 10 + 0.9 * 0 = 10`
*   `new Q[A, right] = 2.0 + 0.5 * (10 - 2.0) = 6.0`

Forgetting this special case is a classic bug: the agent would add value from a state where nothing more can happen.

**3.** With probability 0.9 it exploits and takes the best-looking action from B, which is "right" (6.0). With probability 0.1 it explores and picks one of the four actions at random, which could also turn out to be "right". So it goes right 92.5% of the time (0.9 plus a quarter of 0.1) and takes each of the other three actions 2.5% of the time. Note that the update in part 1 used the best action from B (the 6.0) whether or not the agent then takes it. Q-learning learns about the greedy policy while behaving in a more exploratory way.

</details>

## Exercise 3: Explore early, exploit late

Open the "Run it" tab and pick `exercise_3_decaying_epsilon.py` from the file list. It runs the lesson's five-stream bandit with a fixed `epsilon` of 0.1 and with a second agent whose `epsilon` comes from the function `epsilon_for_day`. As it stands, that function also returns 0.1, so both agents score the same. Change it so that `epsilon` starts near 1 and shrinks as the days pass (the starter suggests `1 / (1 + day / 10)`). You are done when the decaying agent collects more than 0.76 nuggets per day overall and more than 0.77 over the last 200 days. Then try dividing by 5 and by 50 instead of 10 and explain what changes.

<details>
<summary>Show answer</summary>

```python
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
    return 1 / (1 + day / 10)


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
```

Output:

```text
Average over 200 explorers, 1000 days each (best possible: 0.800 nuggets per day)

  agent               nuggets per day   days on the best stream   nuggets per day, last 200 days
  fixed epsilon 0.1             0.746                      80%                            0.761
  decaying epsilon              0.768                      86%                            0.783
```

The decaying agent explores heavily in the first few dozen days, when its estimates are worthless and exploring is cheap to justify, and hardly at all by the end: on day 990 its `epsilon` is 0.01. Over the last 200 days it averages 0.783 nuggets, close to the 0.80 that the best stream pays. The fixed agent is still spending a tenth of its days on random streams and gets 0.761.

The speed of the decay is itself a trade-off. Dividing by 5 stops exploring sooner: the result was 0.763 per day, a little worse, because more explorers commit to a stream that is not the best before their estimates are good enough. Dividing by 50 keeps exploring for much longer: 0.747 overall, because of all the days spent on random streams early on, though it does well at the end. There is no setting that is right for every problem. With more streams, or streams whose chances are closer together, you need to explore for longer.

One limitation to know about: a decaying `epsilon` assumes the world does not change. If the best stream dried up in year two, an agent that had stopped exploring would never find out.

</details>

## Exercise 4: Write the update rule, then break the reward

Open the "Run it" tab and pick `exercise_4_reward_design.py`. This extends the lesson's gridworld. In part 1 the Q-learning update is missing, so the agent learns nothing and the printed policy is all up-arrows: write the three lines of the update (TODO 1). You are done with part 1 when the agent reaches the hut in at least 90% of test episodes in about 9 steps. In part 2, add a second reward design to the list (TODO 2): +1 for every step in place of -1, "to reward the agent for staying alive". Before you run it, predict what the agent will do. Then explain what you see, including the value the agent expects from the start.

<details>
<summary>Show answer</summary>

```python
import numpy as np

GRID = [
    "S...X",
    ".#...",
    ".#.X.",
    "...X.",
    "X...H",
]
N_ROWS, N_COLS = len(GRID), len(GRID[0])
N_STATES = N_ROWS * N_COLS
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]   # up, right, down, left
ARROWS = ["^", ">", "v", "<"]
START, SLIP, MAX_STEPS = 0, 0.1, 60


def step(state, action, step_reward, rng):
    """The environment. step_reward is what the agent gets for an ordinary step."""
    if rng.random() < SLIP:
        action = int(rng.integers(4))
    row, col = divmod(state, N_COLS)
    new_row, new_col = row + ACTIONS[action][0], col + ACTIONS[action][1]
    if not (0 <= new_row < N_ROWS and 0 <= new_col < N_COLS) or GRID[new_row][new_col] == "#":
        new_row, new_col = row, col
    next_state = new_row * N_COLS + new_col
    cell = GRID[new_row][new_col]
    if cell == "H":
        return next_state, 10.0, True          # reached the hut
    if cell == "X":
        return next_state, -10.0, True         # fell into a crevasse
    return next_state, step_reward, False


def train(step_reward, alpha=0.1, gamma=0.95, epsilon=0.1, episodes=500, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_STATES, 4))
    for _ in range(episodes):
        state, done, steps = START, False, 0
        while not done and steps < MAX_STEPS:
            if rng.random() < epsilon:
                action = int(rng.integers(4))
            else:
                action = int(np.argmax(Q[state]))
            next_state, reward, done = step(state, action, step_reward, rng)

            # The Q-learning update
            best_next = 0.0 if done else Q[next_state].max()
            target = reward + gamma * best_next
            Q[state, action] = Q[state, action] + alpha * (target - Q[state, action])

            state, steps = next_state, steps + 1
    return Q


def watch(Q, step_reward, episodes=100, seed=123):
    """Follow the greedy policy and report how the episodes end."""
    rng = np.random.default_rng(seed)
    reached_hut, fell, total_steps = 0, 0, 0
    for _ in range(episodes):
        state, done, steps = START, False, 0
        while not done and steps < MAX_STEPS:
            state, reward, done = step(state, int(np.argmax(Q[state])), step_reward, rng)
            steps += 1
        reached_hut += int(done and reward > 0)
        fell += int(done and reward < 0)
        total_steps += steps
    print(f"  reached the hut: {reached_hut}%   fell into a crevasse: {fell}%"
          f"   still wandering after {MAX_STEPS} steps: {episodes - reached_hut - fell}%"
          f"   average steps: {total_steps / episodes:.1f}")


def show_policy(Q):
    for row in range(N_ROWS):
        cells = [GRID[row][col] if GRID[row][col] in "#XH" else ARROWS[int(np.argmax(Q[row * N_COLS + col]))]
                 for col in range(N_COLS)]
        print("    " + " ".join(cells))


designs = [("-1 for every step", -1.0), ("+1 for every step", 1.0)]

for name, step_reward in designs:
    Q = train(step_reward)
    print(f"Reward design: {name} (hut +10, crevasse -10)")
    show_policy(Q)
    print("  value the agent expects from the start:", round(float(Q[START].max()), 1))
    watch(Q, step_reward)
    print()
```

Output:

```text
Reward design: -1 for every step (hut +10, crevasse -10)
    > > v < X
    ^ # v > v
    v # v X v
    > > v X v
    X > > > H
  value the agent expects from the start: -0.5
  reached the hut: 95%   fell into a crevasse: 5%   still wandering after 60 steps: 0%   average steps: 8.7

Reward design: +1 for every step (hut +10, crevasse -10)
    < < < ^ X
    ^ # ^ ^ ^
    ^ # ^ X ^
    ^ ^ ^ X ^
    X ^ ^ ^ H
  value the agent expects from the start: 20.0
  reached the hut: 0%   fell into a crevasse: 0%   still wandering after 60 steps: 100%   average steps: 60.0
```

With -1 per step, every step costs something, so the agent wants the episode over quickly and in the best possible way: it heads for the hut by the shortest route and arrives 95% of the time. The other 5% are slips into a crevasse.

With +1 per step, the agent never goes to the hut at all. Look at the top-left arrow: it walks into the edge of the map, stays where it is, and collects +1 for ever. That is the best policy for the reward it was given. Reaching the hut pays 10 once and then ends the episode, while staying alive pays 1 per step indefinitely. With `gamma = 0.95`, an endless stream of +1 is worth `1 + 0.95 + 0.95 ** 2 + ...`, which adds up to `1 / (1 - 0.95) = 20`. That is exactly the value the agent reports from the start, and 20 beats 10.

The agent is not broken. It solved the problem it was set, which was not the problem we had in mind. This is reward mis-specification in its smallest form, and it is the reason to look at what a trained agent does (here, the arrows and the "still wandering" count) and not only at how much reward it collects. By its own measure, the second agent is doing better than the first.

</details>
