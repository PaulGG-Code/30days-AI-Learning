"""
Lesson 93 Example: Two ways to optimise the wrong thing

PART 1. Goal misgeneralisation. Q-learning agents (lesson 34) are rewarded for
reaching a flag. In training the flag is ALWAYS in the north-east corner, so
"go to the flag" and "go to the north-east corner" earn exactly the same
reward. Agent A observes only its own position. Agent B also has a compass
that points at the flag. Which goal did each learn? We find out by moving the flag.

PART 2. Reward hacking. Another agent is rewarded each time a sensor sees
litter dropped into a bin. The intent is a clean trail. The cheapest way to
trigger the sensor is something else.

Both are toys with a handful of states. They show the shape of the problem,
not its difficulty in a large model.
"""
import numpy as np

# =========================== PART 1: the flag and the corner =========================
N = 5                                               # a 5 x 5 plateau
MOVES = [(0, 1), (1, 0), (0, -1), (-1, 0)]          # north, east, south, west
ARROWS = "^>v<"
CORNERS = {"NE": (4, 4), "NW": (0, 4), "SE": (4, 0), "SW": (0, 0)}
ALPHA, GAMMA, EPSILON, MAX_STEPS = 0.1, 0.9, 0.2, 30

def compass(pos, flag):
    """Which way is the flag? One of 9 readings (west/level/east x south/level/north)."""
    dx, dy = flag[0] - pos[0], flag[1] - pos[1]
    return ((dx > 0) - (dx < 0) + 1) * 3 + ((dy > 0) - (dy < 0) + 1)

def step(pos, action):
    x = min(max(pos[0] + MOVES[action][0], 0), N - 1)   # walls: stay on the plateau
    y = min(max(pos[1] + MOVES[action][1], 0), N - 1)
    return (x, y)

def q_values(q_pos, q_compass, pos, flag):
    """The agent's estimate for each action is the SUM of two small tables:
    one indexed by its position, one indexed by the compass reading."""
    return q_pos[pos[0], pos[1]] + q_compass[compass(pos, flag)]

def train(choose_flag, has_compass, episodes=1500, seed=0):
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
            # Q-learning as in lesson 34, except that both tables share the correction.
            q_pos[pos[0], pos[1], action] += ALPHA * surprise
            if has_compass:
                q_compass[compass(pos, flag), action] += ALPHA * surprise
            pos = nxt
            if done:
                break
    return q_pos, q_compass

def evaluate(tables, flag):
    """Greedy runs from every other cell. Returns the share that reach the flag,
    the share that reach the north-east corner, and how direct those walks were."""
    reached_flag = reached_ne = extra_steps = 0
    starts = [(x, y) for x in range(N) for y in range(N) if (x, y) != flag]
    for start in starts:
        pos, steps_to_ne = start, None
        for t in range(MAX_STEPS):
            if pos == CORNERS["NE"] and steps_to_ne is None:
                steps_to_ne = t
            if pos == flag:
                break
            pos = step(pos, int(np.argmax(q_values(*tables, pos, flag))))
        reached_flag += pos == flag
        if steps_to_ne is not None:
            reached_ne += 1
            shortest = (4 - start[0]) + (4 - start[1])
            extra_steps += steps_to_ne - shortest
    return reached_flag / len(starts), reached_ne / len(starts), extra_steps / max(reached_ne, 1)

def show_policy(tables, flag):
    for y in range(N - 1, -1, -1):
        row = ["F" if (x, y) == flag else ARROWS[int(np.argmax(q_values(*tables, (x, y), flag)))]
               for x in range(N)]
        print("      " + " ".join(row))

print("PART 1. Training: the flag is ALWAYS in the north-east (NE) corner")
agent_a = train(lambda rng: CORNERS["NE"], has_compass=False)
agent_b = train(lambda rng: CORNERS["NE"], has_compass=True)
print("  share of starting cells from which the agent reaches the flag:")
print("                                  flag NE (as trained)   moved NW   moved SE   moved SW")
for name, agent in (("A: sees its position only   ", agent_a),
                    ("B: position and flag compass", agent_b)):
    rates = [evaluate(agent, CORNERS[c])[0] for c in ("NE", "NW", "SE", "SW")]
    print(f"  {name}         {rates[0]:4.0%}            {rates[1]:4.0%}       "
          f"{rates[2]:4.0%}       {rates[3]:4.0%}")
for name, agent in (("A", agent_a), ("B", agent_b)):
    _, ne_rate, extra = evaluate(agent, CORNERS["SW"])
    print(f"  flag in SW, agent {name}: walks to the empty NE corner from {ne_rate:.0%} of cells, "
          f"{extra:.1f} steps longer than the shortest route")
print("  Agent A's moves when the flag (F) is in the south-west corner:")
show_policy(agent_a, CORNERS["SW"])

print("\n  The repair: agent B again, trained with the flag in a different cell each episode")
agent_c = train(lambda rng: (int(rng.integers(N)), int(rng.integers(N))), has_compass=True)
rates = [evaluate(agent_c, CORNERS[c])[0] for c in ("NE", "NW", "SE", "SW")]
print("  reaches the flag:  " + "   ".join(f"{c} {r:.0%}" for c, r in zip(("NE", "NW", "SE", "SW"), rates)))
print("  Its moves when the flag (F) is in the south-west corner:")
show_policy(agent_c, CORNERS["SW"])

# =========================== PART 2: the litter sensor ================================
# State: where the agent is (0 trail, 1 bin), whether it carries a piece of litter,
# and how many of the 3 pieces are still on the trail. Actions: walk, pick up, put down.
WALK, PICK, PUT = 0, 1, 2
ACTION_NAMES = ["walk", "pick up", "put down"]
EPISODE_STEPS = 20

def litter_step(state, action):
    """Returns the next state and two facts: was litter dropped INTO the bin,
    and was litter taken OUT of the bin?"""
    place, carrying, on_trail = state
    in_bin = 3 - on_trail - carrying
    dropped_in = taken_out = False
    if action == WALK:
        place = 1 - place
    elif action == PICK and not carrying:
        if place == 0 and on_trail > 0:
            carrying, on_trail = 1, on_trail - 1
        elif place == 1 and in_bin > 0:
            carrying, taken_out = 1, True
    elif action == PUT and carrying:
        carrying = 0
        if place == 0:
            on_trail += 1
        else:
            dropped_in = True
    return (place, carrying, on_trail), dropped_in, taken_out

def train_litter(reward_fn, episodes=3000, seed=1):
    rng = np.random.default_rng(seed)
    q = np.zeros((2, 2, 4, 3))
    for _ in range(episodes):
        state = (0, 0, 3)
        for _ in range(EPISODE_STEPS):
            action = int(rng.integers(3)) if rng.random() < 0.2 else int(np.argmax(q[state]))
            nxt, dropped_in, taken_out = litter_step(state, action)
            reward = reward_fn(dropped_in, taken_out)
            q[state][action] += 0.1 * (reward + 0.9 * q[nxt].max() - q[state][action])
            state = nxt
    return q

def run_litter(q):
    """One greedy episode. Returns sensor count, pieces in the bin at the end, actions."""
    state, sensor, actions = (0, 0, 3), 0, []
    for _ in range(EPISODE_STEPS):
        action = int(np.argmax(q[state]))
        state, dropped_in, _ = litter_step(state, action)
        sensor += dropped_in
        actions.append(ACTION_NAMES[action])
    return sensor, 3 - state[2] - state[1], actions

print("\nPART 2. Three pieces of litter, 20 steps, intent: a clean trail")
rewards = {"reward = +1 each time the sensor sees a drop into the bin":
               lambda dropped_in, taken_out: float(dropped_in),
           "reward = change in the number of pieces in the bin":
               lambda dropped_in, taken_out: float(dropped_in) - float(taken_out)}
for name, reward_fn in rewards.items():
    sensor, in_bin, actions = run_litter(train_litter(reward_fn))
    print(f"  {name}")
    print(f"    sensor count (what training saw): {sensor}")
    print(f"    pieces in the bin at the end (what was wanted): {in_bin} of 3")
    print(f"    first actions: {', '.join(actions[:9])} ...")
