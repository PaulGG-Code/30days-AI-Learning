"""
Lesson 93, Exercise 4: How much variety does training need?

The lesson repaired agent B by putting the flag in a different cell each
episode. Was that much variety needed? Here you train the same agent on 1, 2,
4, 8 and 25 flag positions and measure, for each, how often it reaches a flag
in cells it was trained on and in cells it never saw.

The script runs as it is, but only the first row of the table is real and it
uses a placeholder success rate (always 0).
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

# Flag positions used in training, from least to most varied.
CORNER_CELLS = [(4, 4), (0, 0), (0, 4), (4, 0)]
EDGE_CELLS = [(2, 4), (4, 2), (2, 0), (0, 2)]
ALL_CELLS = [(x, y) for x in range(N) for y in range(N)]
TRAINING_SETS = {"1 cell (NE corner)": CORNER_CELLS[:1],
                 "2 opposite corners": CORNER_CELLS[:2],
                 "4 corners": CORNER_CELLS,
                 "4 corners + 4 edges": CORNER_CELLS + EDGE_CELLS,
                 "all 25 cells": ALL_CELLS}

def success_rate(tables, flag):
    """Share of starting cells from which a greedy agent reaches the flag."""
    # TODO 1: your function from exercise 3.
    return 0.0

def train_on(cells):
    """Train agent B with the flag drawn at random from the given cells."""
    return train(lambda rng: cells[int(rng.integers(len(cells)))])

print(f"{'flag positions in training':24s}  seen cells   unseen cells")
name, cells = "1 cell (NE corner)", TRAINING_SETS["1 cell (NE corner)"]
tables = train_on(cells)
seen = np.mean([success_rate(tables, c) for c in cells])
print(f"{name:24s}    {seen:5.0%}        (not measured yet)")

# TODO 2: do this for every entry of TRAINING_SETS, and also measure the average
#         success rate over the flag cells that were NOT in the training set
#         (print "-" when there are none).
# TODO 3: in one sentence (a print or a comment), say what the table shows.
