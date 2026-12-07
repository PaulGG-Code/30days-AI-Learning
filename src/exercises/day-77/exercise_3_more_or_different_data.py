"""
Lesson 77, Exercise 3: More demonstrations, or different ones?

The cloned agent of the lesson succeeds on about 81% of errands. The obvious
remedy is more data. This file lets you test that remedy against a much
smaller amount of the RIGHT data.

The script runs as it is and reports the lesson's cloned policy (50 clean
demonstrations). The two experiments are left for you.
"""
import numpy as np

READ, ADD, WRITE, FINISH, CLEAR = range(5)
ACTIONS = ["read_note", "add_to_total", "write_file", "finish", "clear_total"]
SLIP = 0.04        # how often the learner's sampled action comes out as a random one


# --- The lesson's errand world, expert and learner, unchanged --------------------------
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


def clone(n_demos):
    """Behaviour cloning from `n_demos` clean expert demonstrations."""
    _, facts, actions = run(lambda facts, rng: expert(facts), n_demos, 6, seed=0)
    return fit(facts, actions), facts, actions


print("More demonstrations, or different ones? (errands with 6 notes)")
print(HEADER)
for n_demos in [50]:                 # TODO 1: try [50, 150, 450]
    W, demo_facts, demo_actions = clone(n_demos)
    report(f"{n_demos} clean demonstrations", W)

# TODO 2: corrective data. Start again from clone(50). Let that learner run 20
# errands:  _, reached, _ = run(learner(W), 20, 6, seed=11)
# Ask the expert what it would have done in every state reached: expert(reached).
# Add those pairs to the 50 demonstrations (np.vstack / np.concatenate), fit a
# new policy and report it as "50 clean + 20 corrected".

# TODO 3: count the steps where a tool had warned (column 3 of the facts is 1)
# in the 450 clean demonstrations and in the 20 learner errands, and print both.
