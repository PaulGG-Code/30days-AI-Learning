"""
Lesson 77: Teaching an agent to use tools by imitation, and where that breaks

The errand: read the weight on each of N supply notes, add them up with a
calculator tool, write the total to manifest.txt, then say "done".
Tools: read_note, add_to_total, write_file, clear_total. Ending the task is
the fifth possible action.

  Part 1  One expert demonstration, printed as the transcript a model would be
          trained on: tool calls as JSON, tool results as turns.
  Part 2  Behaviour cloning: a small classifier learns state -> expert's action
          from 50 clean demonstrations. Per step it looks excellent.
          Over a whole task it does not.
  Part 3  Why: its own slips take it to states no demonstration contains.
  Part 4  The fix: let the learner act, ask the expert what it would have
          done in the states the learner reached, add that, retrain.

Only numpy and the standard library. Deterministic.
"""
import json
import numpy as np

READ, ADD, WRITE, FINISH, CLEAR = range(5)
ACTIONS = ["read_note", "add_to_total", "write_file", "finish", "clear_total"]
SLIP = 0.04        # how often the learner's sampled action comes out as a random one


# --- The environment: many independent errands at once (one row each) ------------------
def new_errands(n_errands, n_notes, rng):
    zero = np.zeros(n_errands, dtype=int)
    return {"notes": rng.integers(1, 30, (n_errands, n_notes)).astype(int),
            "next": zero.copy(), "last_read": zero.copy(), "pending": zero.astype(bool),
            "total": zero.copy(), "file": zero - 1, "warned": zero.astype(bool),
            "over": zero.astype(bool), "success": zero.astype(bool), "calls": zero.copy()}


def observe(env):
    """What the agent can tell from the conversation so far, as four yes/no facts:
    a number is read but not yet added | every note is read and added |
    the file holds the current total | a tool has warned that the total is wrong."""
    n_notes = env["notes"].shape[1]
    return np.stack([env["pending"], (env["next"] == n_notes) & ~env["pending"],
                     env["file"] == env["total"], env["warned"]], axis=1).astype(float)


def act(env, action):
    """Apply one action per errand. Wrong moves are allowed and have consequences."""
    live = ~env["over"]
    n_notes = env["notes"].shape[1]
    read = live & (action == READ) & (env["next"] < n_notes)
    env["warned"] |= read & env["pending"]               # the previous number was never added
    note = env["notes"][np.arange(len(live)), np.minimum(env["next"], n_notes - 1)]
    env["last_read"] = np.where(read, note, env["last_read"])
    env["next"] += read
    env["pending"] |= read
    add = live & (action == ADD)
    env["warned"] |= add & ~env["pending"]               # the same number added twice
    env["total"] += np.where(add, env["last_read"], 0)
    env["pending"] &= ~add
    env["file"] = np.where(live & (action == WRITE), env["total"], env["file"])
    clear = live & (action == CLEAR)                     # start the sum again from note 1
    for key in ["next", "last_read", "total"]:
        env[key] = np.where(clear, 0, env[key])
    env["pending"] &= ~clear
    env["warned"] &= ~clear
    finish = live & (action == FINISH)
    env["success"] |= finish & (env["file"] == env["notes"].sum(axis=1))
    env["over"] |= finish
    env["calls"] += live


def expert(facts):
    """The demonstrator's rule, in priority order."""
    pending, all_added, file_current, warned = facts.T.astype(bool)
    return np.where(warned, CLEAR, np.where(pending, ADD, np.where(~all_added, READ,
                    np.where(~file_current, WRITE, FINISH))))


# --- The learner: softmax regression from the four facts to an action -------------------
def fit(facts, actions, steps=400, lr=2.0):
    X = np.hstack([facts, np.ones((len(facts), 1))])
    W, wanted = np.zeros((5, 5)), np.eye(5)[actions]
    for _ in range(steps):
        scores = X @ W
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        W -= lr * X.T @ (p - wanted) / len(X)
    return W


def learner(W):
    def policy(facts, rng):
        best = np.argmax(np.hstack([facts, np.ones((len(facts), 1))]) @ W, axis=1)
        slipped = rng.random(len(facts)) < SLIP
        return np.where(slipped, rng.integers(0, 5, len(facts)), best)
    return policy


def run(policy, n_errands, n_notes, seed):
    """Run errands to the end (or the call limit). Returns the final environment
    and every (facts, action) pair that occurred along the way."""
    rng = np.random.default_rng(seed)
    env = new_errands(n_errands, n_notes, rng)
    seen_facts, seen_actions = [], []
    for _ in range(4 * n_notes + 12):
        facts = observe(env)
        action = policy(facts, rng)
        seen_facts.append(facts[~env["over"]])
        seen_actions.append(action[~env["over"]])
        act(env, action)
    return env, np.vstack(seen_facts), np.concatenate(seen_actions)


HEADER = ("  policy                     step agrees   whole errand   wrong manifest   no manifest   tool calls\n"
          "                             with expert   succeeds       left behind      written       per errand")


def report(label, W, n_notes=6, seed=500):
    env, facts, actions = run(learner(W), 2000, n_notes, seed)
    wrong_file = (env["file"] >= 0) & (env["file"] != env["notes"].sum(axis=1))
    print(f"  {label:26s} {(actions == expert(facts)).mean():9.1%} {env['success'].mean():12.1%}"
          f" {wrong_file.mean():14.1%} {(env['file'] < 0).mean():14.1%} {env['calls'].mean():11.1f}")


# --- Part 1: a demonstration as training data ----------------------------------------------
print("PART 1. One expert demonstration (3 notes), as a training transcript")
env = new_errands(1, 3, np.random.default_rng(3))
print("  user:      Add up the 3 supply notes and write the total to manifest.txt.")
while not env["over"][0]:
    action = int(expert(observe(env))[0])
    act(env, np.array([action]))
    if action == FINISH:
        print(f"  assistant: Done. The total is {env['total'][0]} kg.")
        break
    args = [{"n": int(env["next"][0])}, {"value": int(env["last_read"][0])},
            {"name": "manifest.txt", "text": str(env["total"][0])}][action]
    result = [f"{env['last_read'][0]} kg", f"total is {env['total'][0]}", "saved"][action]
    print(f"  assistant: {json.dumps({'tool': ACTIONS[action], 'args': args})}")
    print(f"  tool:      {result}")

# --- Part 2: behaviour cloning -------------------------------------------------------------------
_, demo_facts, demo_actions = run(lambda facts, rng: expert(facts), 50, 6, seed=0)
cloned = fit(demo_facts, demo_actions)
_, test_facts, test_actions = run(lambda facts, rng: expert(facts), 200, 6, seed=1)
rng = np.random.default_rng(2)
print(f"\nPART 2. Behaviour cloning from 50 demonstrations ({len(demo_actions)} steps)")
print(f"  Learner's action = expert's action, on fresh expert demonstrations: "
      f"{(learner(cloned)(test_facts, rng) == test_actions).mean():.1%}")
print(HEADER)
report("cloned from demonstrations", cloned)

# --- Part 3: where the learner goes that the expert never went -------------------------------
print("\nPART 3. Situations and what each policy does (no slip)")
situations = [("clean: number read, not added", [1, 0, 0, 0]), ("clean: all added, file not written", [0, 1, 0, 0]),
              ("a tool warned: total is wrong", [0, 0, 0, 1]), ("file written too early", [0, 0, 1, 0])]
in_demos = {tuple(row) for row in demo_facts.astype(int).tolist()}
for name, facts in situations:
    f = np.array([facts], dtype=float)
    choice = ACTIONS[int(np.argmax(np.append(f[0], 1.0) @ cloned))]
    print(f"  {name:36s} in demonstrations: {'yes' if tuple(facts) in in_demos else 'NO ':3s}"
          f"  expert: {ACTIONS[int(expert(f)[0])]:13s} cloned learner: {choice}")

# --- Part 4: corrective demonstrations -----------------------------------------------------------
print("\nPART 4. Add the expert's answer for states the LEARNER reached, retrain, repeat")
print(HEADER)
data_facts, data_actions, W = demo_facts, demo_actions, cloned
report("round 0 (cloned)", W)
for round_number in [1, 2]:
    _, reached, _ = run(learner(W), 200, 6, seed=10 + round_number)   # the learner acts...
    data_facts = np.vstack([data_facts, reached])
    data_actions = np.concatenate([data_actions, expert(reached)])    # ...the expert labels
    W = fit(data_facts, data_actions)
    report(f"round {round_number} (+ corrections)", W)
print("\n  The same two policies on longer errands (whole errand succeeds):")
for n_notes in [3, 6, 12, 24]:
    rates = [run(learner(weights), 2000, n_notes, seed=700)[0]["success"].mean() for weights in (cloned, W)]
    print(f"    {n_notes:2d} notes: cloned {rates[0]:6.1%}   with corrections {rates[1]:6.1%}")
