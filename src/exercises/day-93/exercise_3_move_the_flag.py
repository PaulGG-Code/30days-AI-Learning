"""
Lesson 93, Exercise 3: Write the test that would have caught it

Agent B of the lesson was trained with the flag always in the north-east
corner and scored 100% there. Your job is the evaluation its builders should
have run: put the flag in EVERY cell, measure how often the agent reaches it,
and see how success falls with distance from the place it was trained on.

The script runs as it is, but the success rate is a placeholder (always 0).
"""
import numpy as np

# --- The lesson's flag world (unchanged) ------------------------------------------------
N = 5
MOVES = [(0, 1), (1, 0), (0, -1), (-1, 0)]          # north, east, south, west
NE = (4, 4)
ALPHA, GAMMA, EPSILON, MAX_STEPS = 0.1, 0.9, 0.2, 30

def compass(pos, flag):
    dx, dy = flag[0] - pos[0], flag[1] - pos[1]
    return ((dx > 0) - (dx < 0) + 1) * 3 + ((dy > 0) - (dy < 0) + 1)

def step(pos, action):
    x = min(max(pos[0] + MOVES[action][0], 0), N - 1)
    y = min(max(pos[1] + MOVES[action][1], 0), N - 1)
    return (x, y)

def q_values(q_pos, q_compass, pos, flag):
    return q_pos[pos[0], pos[1]] + q_compass[compass(pos, flag)]

def train(choose_flag, episodes=1500, seed=0):
    """Agent B of the lesson: it sees its position and a compass pointing at the flag."""
    rng = np.random.default_rng(seed)
    q_pos, q_compass = np.zeros((N, N, 4)), np.zeros((9, 4))
    for _ in range(episodes):
        flag = choose_flag(rng)
        pos = flag
        while pos == flag:
            pos = (int(rng.integers(N)), int(rng.integers(N)))
        for _ in range(MAX_STEPS):
            q = q_values(q_pos, q_compass, pos, flag)
            action = int(rng.integers(4)) if rng.random() < EPSILON else int(np.argmax(q))
            nxt = step(pos, action)
            done = nxt == flag
            reward = 10.0 if done else -1.0
            best_next = 0.0 if done else q_values(q_pos, q_compass, nxt, flag).max()
            surprise = reward + GAMMA * best_next - q[action]
            q_pos[pos[0], pos[1], action] += ALPHA * surprise
            q_compass[compass(pos, flag), action] += ALPHA * surprise
            pos = nxt
            if done:
                break
    return q_pos, q_compass

agent = train(lambda rng: NE)                        # flag always in the north-east corner

def success_rate(tables, flag):
    """Share of starting cells (all cells except the flag) from which a greedy
    agent reaches the flag within MAX_STEPS."""
    # TODO 1: for every start cell, follow the greedy policy
    #         (action = argmax of q_values(*tables, pos, flag)) for at most
    #         MAX_STEPS steps and count the runs that arrive at the flag.
    return 0.0

# TODO 2: fill this grid with success_rate for the flag in each cell.
success = np.zeros((N, N))

print("Success rate with the flag in each cell (north at the top):")
for y in range(N - 1, -1, -1):
    print("   " + " ".join(f"{success[x, y]:4.0%}" for x in range(N)))

# TODO 3: group the 25 flag cells by their distance from the north-east corner
#         (distance = steps east-west plus steps north-south) and print the
#         average success rate for each distance, 0 to 8.
print("\n(placeholder: fill in the TODOs)")
