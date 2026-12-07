"""
Lesson 34, Exercise 4: Write the update rule, then break the reward

This extends the lesson's gridworld (same icy plateau, same rules).

Part 1: the Q-learning update is missing, so the agent learns nothing.
        Write it (TODO 1) and check that the agent finds the hut.

Part 2: someone suggests a "kinder" reward: instead of -1 for every step,
        give +1 for every step, "to reward the agent for staying alive".
        Add that design to the list (TODO 2), predict what the agent will
        do, then run it.

The script runs as it is and shows an agent that has learned nothing.
"""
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

            # TODO 1: the Q-learning update. Three lines:
            #   best_next = 0.0 if the episode is done, otherwise the largest value in Q[next_state]
            #   target    = reward + gamma * best_next
            #   move Q[state, action] a fraction alpha of the way towards target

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


# TODO 2: add a second design to this list: ("+1 for every step", 1.0)
designs = [("-1 for every step", -1.0)]

for name, step_reward in designs:
    Q = train(step_reward)
    print(f"Reward design: {name} (hut +10, crevasse -10)")
    show_policy(Q)
    print("  value the agent expects from the start:", round(float(Q[START].max()), 1))
    watch(Q, step_reward)
    print()
