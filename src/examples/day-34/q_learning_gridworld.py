"""
Lesson 34 Example (part 2 of 2): Q-learning on a small gridworld, in plain numpy

An agent must cross an icy plateau from the start (S) to the hut (H).
Nobody tells it the way. It only receives rewards:

    -1   for every step (so shorter routes are better)
    -10  for falling into a crevasse (X), which ends the episode
    +10  for reaching the hut (H), which ends the episode

Rocks (#) cannot be entered. The ice is slippery: one move in ten goes in a
random direction instead of the chosen one.

The agent keeps a table Q with one number for every (state, action) pair: its
current estimate of the total future reward for taking that action there.
Q-learning improves the table after every single step.

Runs in the browser: numpy and matplotlib only.
"""
import numpy as np
import matplotlib.pyplot as plt

GRID = [
    "S...X",
    ".#...",
    ".#.X.",
    "...X.",
    "X...H",
]
N_ROWS, N_COLS = len(GRID), len(GRID[0])
N_STATES = N_ROWS * N_COLS                     # one state per cell, numbered 0..24
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]   # up, right, down, left (row change, column change)
ARROWS = ["^", ">", "v", "<"]
START = 0                                      # top-left cell
SLIP = 0.1                                     # chance that a move goes in a random direction
MAX_STEPS = 60                                 # give up on an episode after this many steps


def step(state, action, rng):
    """The environment: take an action, get back (next_state, reward, done)."""
    if rng.random() < SLIP:
        action = int(rng.integers(4))          # the ice decides instead
    row, col = divmod(state, N_COLS)
    d_row, d_col = ACTIONS[action]
    new_row, new_col = row + d_row, col + d_col
    # Walking off the edge or into a rock leaves the agent where it was.
    if not (0 <= new_row < N_ROWS and 0 <= new_col < N_COLS) or GRID[new_row][new_col] == "#":
        new_row, new_col = row, col
    next_state = new_row * N_COLS + new_col
    cell = GRID[new_row][new_col]
    if cell == "H":
        return next_state, 10.0, True
    if cell == "X":
        return next_state, -10.0, True
    return next_state, -1.0, False


def train(alpha=0.1, gamma=0.95, epsilon=0.1, episodes=500, seed=0):
    """Run Q-learning. Returns the Q-table and the total reward of each episode."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_STATES, 4))                # the agent starts knowing nothing
    episode_rewards = []
    for _ in range(episodes):
        state, total, done, steps = START, 0.0, False, 0
        while not done and steps < MAX_STEPS:
            # Epsilon-greedy: mostly take the best-looking action, sometimes a random one.
            if rng.random() < epsilon:
                action = int(rng.integers(4))
            else:
                action = int(np.argmax(Q[state]))
            next_state, reward, done = step(state, action, rng)

            # --- The Q-learning update ---
            # target: the reward just received, plus the discounted value of the
            # best action available from where we landed (nothing if the episode ended).
            best_next = 0.0 if done else Q[next_state].max()
            target = reward + gamma * best_next
            # Move the old estimate a fraction alpha of the way towards the target.
            Q[state, action] = Q[state, action] + alpha * (target - Q[state, action])

            state, total, steps = next_state, total + reward, steps + 1
        episode_rewards.append(total)
    return Q, np.array(episode_rewards)


def evaluate(Q, episodes=100, seed=123):
    """Average total reward when the agent always takes its best-looking action."""
    rng = np.random.default_rng(seed)
    totals = []
    for _ in range(episodes):
        state, total, done, steps = START, 0.0, False, 0
        while not done and steps < MAX_STEPS:
            state, reward, done = step(state, int(np.argmax(Q[state])), rng)
            total, steps = total + reward, steps + 1
        totals.append(total)
    return float(np.mean(totals))


def show_policy(Q):
    """Print the best-looking action in every cell as an arrow."""
    for row in range(N_ROWS):
        line = ""
        for col in range(N_COLS):
            cell = GRID[row][col]
            line += " " + (cell if cell in "#XH" else ARROWS[int(np.argmax(Q[row * N_COLS + col]))])
        print("  " + line)


# --- 1. Train -----------------------------------------------------------------
print("The map (S start, H hut, X crevasse, # rock):")
for line in GRID:
    print("   " + " ".join(line))

Q, rewards = train()
print("\n1. Learning: average total reward per episode")
for first in [0, 100, 200, 300, 400]:
    print(f"   episodes {first + 1:3d}-{first + 100:3d}: {rewards[first:first + 100].mean():7.2f}")

# --- 2. What did it learn? ----------------------------------------------------
print("\n2. The learned policy (follow the arrows from the top-left corner):")
show_policy(Q)
print("   Q-values at the start cell (up, right, down, left):", Q[START].round(2))
print(f"   Greedy policy, no exploring, average reward over 100 episodes: {evaluate(Q):.2f}")
print("   (The shortest route takes 8 steps: seven steps at -1, then +10, so about 3 at best.)")

# --- 3. The two dials: learning rate and discount factor ----------------------
# Each setting is trained from scratch with 3 different seeds and averaged.
print("\n3. Learning rate alpha (gamma fixed at 0.95)")
for alpha in [0.01, 0.1, 0.5, 1.0]:
    score = np.mean([evaluate(train(alpha=alpha, seed=s)[0]) for s in range(3)])
    print(f"   alpha = {alpha:<4}  average reward of the learned policy: {score:7.2f}")

print("\n   Discount factor gamma (alpha fixed at 0.1)")
for gamma in [0.0, 0.5, 0.95, 1.0]:
    score = np.mean([evaluate(train(gamma=gamma, seed=s)[0]) for s in range(3)])
    print(f"   gamma = {gamma:<4}  average reward of the learned policy: {score:7.2f}")

# --- 4. The learning curve ----------------------------------------------------
window = 20
smooth = np.convolve(rewards, np.ones(window) / window, mode="valid")
plt.figure(figsize=(7, 4))
plt.plot(rewards, color="lightgray", label="each episode")
plt.plot(range(window - 1, len(rewards)), smooth, color="tab:blue", label=f"average of last {window}")
plt.xlabel("episode")
plt.ylabel("total reward")
plt.title("Q-learning on the icy plateau: reward per episode")
plt.legend()
plt.tight_layout()
plt.show()
