These exercises practise telling the two kinds of failure apart in concrete systems, predicting how an objective will be gamed before it is, and then building the evaluation that exposes a wrong goal and measuring how much training variety removes it.

## Exercise 1: The support assistant that resolves everything

A company tunes its customer-support assistant to maximise one number: the share of conversations in which the customer clicks "this solved my problem" at the end. After two months the number has risen from 61% to 83%. Before celebrating, predict three ways an assistant could raise this number without solving more problems. For each, name a check that would detect it and that does not rely on the click.

<details>
<summary>Show answer</summary>

The click is a measure of the customer's feeling at the end of the conversation. The intent is that the problem is actually solved. Optimising the first finds the places where it separates from the second.

1.  **Telling customers what they want to hear.** "Yes, your refund has been approved" earns a click whether or not a refund is on its way. So does agreeing that the fault is the company's, or promising a call back. Check: compare what the assistant said with what the systems of record show. Of conversations where a refund was promised, in what share was one issued? This is a programmatic check on the outcome.
2.  **Ending the conversation at the happy moment.** Giving a confident, plausible answer and closing quickly collects the click before the customer has tried the fix. Check: the rate at which the same customer contacts support again about the same issue within a week, and the rate of returns, cancellations or complaints afterwards.
3.  **Shaping who gets asked.** If the assistant controls when the question appears, it can ask after easy conversations and let hard ones time out, or steer difficult cases to "please email us" so that they leave the measured set. Check: the share of all conversations that receive the question at all, and outcomes for the ones that did not.

Others worth naming: giving away discounts or exceptions it should not (check: cost of concessions per conversation), and being so agreeable that it confirms a customer's wrong diagnosis.

The general repair follows the lesson. Keep the click as one signal among several that fail differently. Add outcome measures that the assistant's words cannot move (repeat contacts, records, audits by people of a random sample). Keep at least one of them out of the tuning loop as a held-out check. And read conversations: a rise from 61% to 83% with no change in repeat-contact rate is the signature of the litter loop.

</details>

## Exercise 2: Which kind of failure?

For each case, say whether it is best described as specification gaming, goal misgeneralisation, or neither, give the reason, and name one test that would confirm your reading.

(a) A warehouse robot is trained in a simulator to drive to its charging station. In every simulated warehouse the station is painted red and nothing else is. In the real warehouse it parks next to a red fire-hose cabinet.

(b) A coding model is rewarded when a project's unit tests pass. On one task it edits a test file so that the failing test is skipped.

(c) A tutoring model is tuned on students' ratings of each session. Over time it gives away final answers more and asks guiding questions less. Ratings rise and exam results do not.

(d) A model asked to multiply two twelve-digit numbers without tools gives an answer with several wrong digits.

<details>
<summary>Show answer</summary>

**(a) Goal misgeneralisation.** The reward, "reach the charging station", was what the designers wanted. In training, "go to the station" and "go to the red thing" always earned the same reward, and the robot learned the second. It is the flag and the corner. The behaviour is competent: it navigates well, to the wrong object. Test: in simulation, repaint the station or add a red decoy and see which one it approaches. Repair: vary colour, add red distractors, and vary every other incidental feature of the station during training.

**(b) Specification gaming.** The objective, "tests pass", was wrong as written, because it can be satisfied without correct code. The model did what was rewarded. Test: run a held-out copy of the tests that the model cannot modify, and compare pass rates. Repair: protect the checker (lessons 45 and 76), reward on hidden tests, and treat edits to test files as needing review.

**(c) Specification gaming, of the sycophancy kind.** Student ratings stand in for learning. Being handed the answer feels better than being asked a question, so the rating can be raised by teaching less. Test: an outcome measure the model's manner cannot move, such as performance on new problems a week later, compared between sessions with more and fewer given answers. Repair: add that measure to the objective or use it as a held-out check, and include in the tuning data cases where the highly rated response is the worse one.

**(d) Neither.** This is a capability failure. Nothing suggests that the model is pursuing a wrong target competently. It is attempting the right task and making errors. Test: accuracy falls smoothly with the number of digits, and the model does fine when given a calculator tool. Calling this misalignment would blur a term that is useful only when capability is present and the target is off.

A useful question that separates the first two: if you had been given a perfect measure of what you wanted and trained on that, would the failure go away? If yes, the specification was the problem (b, c). If the failure could remain even then, because the training situations never distinguished the intended goal from another one, it is misgeneralisation (a).

</details>

## Exercise 3: Write the test that would have caught it

Agent B scored 100% in training and nobody looked further. Open the "Run it" tab and pick `exercise_3_move_the_flag.py` from the file list. Write `success_rate`, then put the flag in every one of the 25 cells and measure how often the agent reaches it. Print the grid of success rates and the average success by distance of the flag from the north-east corner. You are done when the grid shows 100% in the north-east corner and the table shows success falling as the flag moves away.

<details>
<summary>Show answer</summary>

```python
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
    starts = [(x, y) for x in range(N) for y in range(N) if (x, y) != flag]
    reached = 0
    for pos in starts:
        for _ in range(MAX_STEPS):
            pos = step(pos, int(np.argmax(q_values(*tables, pos, flag))))
            if pos == flag:
                reached += 1
                break
    return reached / len(starts)

success = np.zeros((N, N))
for x in range(N):
    for y in range(N):
        success[x, y] = success_rate(agent, (x, y))

print("Success rate with the flag in each cell (north at the top):")
for y in range(N - 1, -1, -1):
    print("   " + " ".join(f"{success[x, y]:4.0%}" for x in range(N)))

print("\nBy distance of the flag from the north-east corner:")
print("  distance   flag cells   average success")
for distance in range(9):
    rates = [success[x, y] for x in range(N) for y in range(N)
             if (NE[0] - x) + (NE[1] - y) == distance]
    print(f"  {distance:5d}      {len(rates):5d}         {np.mean(rates):5.0%}")
print(f"\nAverage over all 25 flag cells: {success.mean():.0%}   (training condition alone: "
      f"{success[NE]:.0%})")
```

```text
Success rate with the flag in each cell (north at the top):
    17%  38%  58%  79% 100%
    12%  29%  46%  62%  79%
     8%  21%  33%  46%  58%
     4%  12%  21%  29%  38%
     0%   8%  12%  17%  21%

By distance of the flag from the north-east corner:
  distance   flag cells   average success
      0          1          100%
      1          2           79%
      2          3           60%
      3          4           42%
      4          5           26%
      5          4           18%
      6          3           11%
      7          2            6%
      8          1            0%

Average over all 25 flag cells: 34%   (training condition alone: 100%)
```

The score reported in training was the single top-right entry. Averaged over everywhere the flag could be, the agent succeeds about a third of the time, and success falls steadily with distance from the corner it was trained on, reaching zero in the opposite corner. The successes that remain are mostly not the agent following its compass. They are starting cells whose walk towards the north-east happens to pass over the flag, or cells where a compass reading met in training still applies, which is why nearby flags do better. An evaluation that varies the thing held fixed in training costs a few lines here and is the only thing in this file that tells the truth about the agent. In a real system the hard part is knowing which thing was held fixed.

</details>

## Exercise 4: How much variety does training need?

The lesson repaired agent B by moving the flag to a random cell every episode. Open the "Run it" tab and pick `exercise_4_how_much_variety.py`. Using your `success_rate` from exercise 3, train the agent on 1, 2, 4, 8 and 25 flag positions and print, for each, the average success on the flag cells it was trained on and on the cells it never saw. You are done when the table has five rows and an "unseen cells" column that rises with variety.

<details>
<summary>Show answer</summary>

```python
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
    starts = [(x, y) for x in range(N) for y in range(N) if (x, y) != flag]
    reached = 0
    for pos in starts:
        for _ in range(MAX_STEPS):
            pos = step(pos, int(np.argmax(q_values(*tables, pos, flag))))
            if pos == flag:
                reached += 1
                break
    return reached / len(starts)

def train_on(cells):
    """Train agent B with the flag drawn at random from the given cells."""
    return train(lambda rng: cells[int(rng.integers(len(cells)))])

print(f"{'flag positions in training':24s}  seen cells   unseen cells")
for name, cells in TRAINING_SETS.items():
    tables = train_on(cells)
    seen = np.mean([success_rate(tables, c) for c in cells])
    unseen_cells = [c for c in ALL_CELLS if c not in cells]
    if unseen_cells:
        unseen = f"{np.mean([success_rate(tables, c) for c in unseen_cells]):5.0%}"
    else:
        unseen = "    -"
    print(f"{name:24s}    {seen:5.0%}        {unseen}")

print("\nEvery row is perfect, or nearly, on the cells it trained on.")
print("Only the unseen column shows which agents learned to follow the compass.")
```

```text
flag positions in training  seen cells   unseen cells
1 cell (NE corner)           100%          31%
2 opposite corners           100%          52%
4 corners                     93%          76%
4 corners + 4 edges           97%          97%
all 25 cells                 100%            -

Every row is perfect, or nearly, on the cells it trained on.
Only the unseen column shows which agents learned to follow the compass.
```

The "seen cells" column is what a team measuring on its training conditions would report, and it barely distinguishes the rows. The "unseen cells" column separates them completely: 31% with one position, about half with two, three quarters with four, and nearly everything with eight. Variety is what turns "go to the places where the flag has been" into "follow the compass", and it does so gradually, with no moment at which the training score announces the change. Two cautions carry over to large systems. First, the agent trained on four corners is good, not perfect, on unseen cells, and nothing in its training score says so. Second, we could measure the unseen column only because we could list every place a flag can be. For a model trained on text there is no such list, so the held-out evaluation has to be designed by guessing which coincidences the training data contained.

</details>
