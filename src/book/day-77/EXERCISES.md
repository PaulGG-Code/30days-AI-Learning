These exercises practise diagnosing an agent that was trained only on flawless examples, choosing between agents on the right measures, and testing two repairs yourself: better data and a guard in the harness.

## Exercise 1: Twenty thousand perfect transcripts

A company fine-tunes a model on 20,000 transcripts of its best support staff using the order system: look up the order, check the delivery status, issue a refund or a replacement. Only transcripts that ended in a satisfied customer were kept, "so that the model learns good habits". On held-out transcripts the model predicts the staff member's next tool call 96% of the time. In a pilot, a customer mistypes an order number, the lookup tool returns `order not found`, and the model goes on to issue a refund against an order that does not exist. Explain why this happened although the model scored 96%, say what data you would add, and say how you would test the next version.

<details>
<summary>Show answer</summary>

This is the lesson's cloned learner. The model was trained by behaviour cloning on transcripts that follow the expert's path, and the filter "satisfied customers only" made that path cleaner still: lookups that succeeded, refunds that were justified. In that data a lookup is always followed by a status check and then, usually, by a refund or a replacement. The model learned that sequence. It has little or no evidence about what `order not found` means, in the same way that the lesson's learner had none about a tool warning, so in that state it continues the pattern it knows.

The 96% is measured on held-out transcripts of the same kind, which is the lesson's "97.4% on fresh expert demonstrations". It says how well the model imitates experts in situations experts got into. It says nothing about situations the model gets into, and a mistyped order number, a timeout, or the model's own wrong argument all lead there.

**Data to add.** Transcripts in which things go wrong and are handled well: a failed lookup followed by asking the customer to confirm the number; a tool error followed by a retry or an escalation; a refund request correctly refused. The most valuable are corrections of the model's own behaviour: run the current model in a sandbox copy of the order system, collect the states it reaches, including the bad ones, and have experienced staff write what should have been done there. That is the lesson's corrective loop. Throwing away the unsuccessful transcripts was the original error: some of them contained exactly the recoveries the model needed to see.

**Testing.** Whole tasks in a simulated order system, not next-call prediction. Include tasks with mistyped numbers, missing orders and failing tools. Measure the share of tasks completed correctly, the cost per task, and above all the harmful actions: refunds issued without a valid order should be counted separately and should be near zero. And because no training removes every slip, the refund tool itself should refuse an order number that does not exist (lesson 45).

</details>

## Exercise 2: Which agent would you ship?

Two agents are candidates for booking meeting rooms in a company calendar. Each was run on the same 400 held-out tasks.

*   Agent A: next-action accuracy 95%. Tasks completed correctly: 74%. Average 9 tool calls per task. In 7% of tasks it left a wrong booking in the calendar (wrong room or time) and reported success.
*   Agent B: next-action accuracy 91%. Tasks completed correctly: 71%. Average 13 tool calls per task. In 0.5% of tasks it left a wrong booking. In most of its failures it stopped and said it could not complete the booking.

Which would you ship, and what would you want to know before deciding? Why can the agent with the lower next-action accuracy be the better one?

<details>
<summary>Show answer</summary>

On success rate the two are close: 74% against 71% on 400 tasks is a difference of about 12 tasks, small enough that a fresh sample could reverse it (lesson 44: put an interval on it before treating it as real). On the other measures they are far apart.

**Harm.** Agent A leaves a wrong booking and reports success in 7% of tasks, 28 of the 400. Those are the costly failures: nobody knows anything went wrong until two groups arrive at one room. Agent B does that in 0.5% of tasks, 2 of the 400, and otherwise fails openly, which a person can pick up and fix. A failure that announces itself is much cheaper than one that looks like success.

**Cost.** B uses 13 calls where A uses 9. That is the price of checking and recovering, as in the lesson, where the corrected policy used more calls than the cloned one. For room bookings the extra calls are almost certainly worth it. For a task run millions of times a day the answer might differ.

So B is the one to ship, unless the extra cost is a real obstacle. Before deciding, it is worth knowing: how the results break down by task length and type (A may be failing on exactly the multi-step bookings that matter most); what B does when it gives up, and whether the hand-over to a person is usable; and whether a guard in the calendar tool could catch A's wrong bookings.

**Why lower step accuracy can be better.** Next-action accuracy compares each action with what a reference would have done at that point. It rewards following the reference's path and counts every departure equally. B's extra actions (re-reading the calendar to verify, undoing and redoing a booking) are departures from the reference and lower its score, yet they are what makes its outcomes safe. And one wrong step that is caught and repaired costs nothing in the end, while one that is not caught costs the task. Step accuracy cannot tell the two apart. Only whole-task measures can.

</details>

## Exercise 3: More demonstrations, or different ones?

The cloned agent completes about 81% of errands, and the first suggestion is always "collect more data". Open the "Run it" tab and pick `exercise_3_more_or_different_data.py` from the file list. It contains the lesson's errand world and reports the policy cloned from 50 clean demonstrations. Clone from 150 and 450 clean demonstrations as well. Then go back to 50, let that learner run just 20 errands, add the expert's answers for the states it reached, and retrain. Finally count how many steps in each data set contain a tool warning. You are done when one table compares the four policies and you can explain it from the two counts.

<details>
<summary>Show answer</summary>

```python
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
for n_demos in [50, 150, 450]:
    W, demo_facts, demo_actions = clone(n_demos)
    report(f"{n_demos} clean demonstrations", W)
warned_in_demos = int(demo_facts[:, 3].sum())          # the 450 demonstrations

# 50 clean demonstrations plus the expert's answers on 20 errands run by the learner
W, small_facts, small_actions = clone(50)
_, reached, _ = run(learner(W), 20, 6, seed=11)
corrected = fit(np.vstack([small_facts, reached]), np.concatenate([small_actions, expert(reached)]))
report("50 clean + 20 corrected", corrected)

print(f"\n  Steps with a tool warning: {warned_in_demos} of {len(demo_facts)} in 450 clean demonstrations,"
      f" {int(reached[:, 3].sum())} of {len(reached)} in the 20 learner errands")
```

```text
More demonstrations, or different ones? (errands with 6 notes)
  policy                     step agrees   whole errand   wrong manifest   no manifest   tool calls
                             with expert   succeeds       left behind      written       per errand
  50 clean demonstrations        91.8%        81.3%           8.6%          10.1%        14.2
  150 clean demonstrations       91.8%        81.3%           8.6%          10.1%        14.2
  450 clean demonstrations       91.8%        81.3%           8.6%          10.1%        14.2
  50 clean + 20 corrected        96.7%        88.5%           0.9%          10.3%        15.0

  Steps with a tool warning: 0 of 6300 in 450 clean demonstrations, 26 of 271 in the 20 learner errands
```

Nine times as many clean demonstrations change nothing, to the last digit. They cannot: the expert never slips, so every one of the 6,300 steps is one of the same few situations the first 700 already covered, and not one contains a warning. The learner was already perfect on those situations. Its failures all happen elsewhere.

Twenty errands run by the learner itself, about 270 steps, contain 26 steps in the warned state, each labelled by the expert with `clear_total`. That small amount of data teaches the recovery, and wrong manifests fall from 8.6% to 0.9%.

The lesson for practice: when an imitation-trained agent fails, ask where its failures happen before asking for more data. If they happen in states the demonstrations do not contain, more demonstrations of the same kind are wasted effort, and a little data from the learner's own states, with corrections, is worth far more.

</details>

## Exercise 4: A guard on "finish"

After the corrective data, about one errand in ten still fails because a slip made the agent finish too early. That action cannot be undone, so the remedy has to sit outside the model. Open the "Run it" tab and pick `exercise_4_guard_the_finish.py`. Complete `with_guard`, which wraps a policy: when the policy asks to finish, the harness allows it only if all notes are added, the file holds the current total and no warning is outstanding. Otherwise the request is refused, which uses up a tool call and changes nothing. You are done when the table shows success, wrong manifests and tool calls for the cloned and corrected policies, with and without the guard, on errands of 6 and 24 notes.

<details>
<summary>Show answer</summary>

```python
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


REFUSED = 5        # not a real action: the errand does not change, but a call is used up


def with_guard(policy):
    """The harness checks every request to finish. It lets the agent end the
    errand only when all notes are added, the file holds the current total and
    no warning is outstanding. Otherwise the request is refused."""
    def guarded(facts, rng):
        action = policy(facts, rng)
        pending, all_added, file_current, warned = facts.T.astype(bool)
        allowed = all_added & file_current & ~warned
        return np.where((action == FINISH) & ~allowed, REFUSED, action)
    return guarded


def outcome(label, policy, n_notes, seed=500):
    env, _, _ = run(policy, 2000, n_notes, seed)
    wrong_file = (env["file"] >= 0) & (env["file"] != env["notes"].sum(axis=1))
    print(f"  {label:34s} {env['success'].mean():9.1%} {wrong_file.mean():16.1%} {env['calls'].mean():12.1f}")


# The lesson's two policies: cloned, and cloned plus one round of corrections
_, demo_facts, demo_actions = run(lambda facts, rng: expert(facts), 50, 6, seed=0)
cloned = fit(demo_facts, demo_actions)
_, reached, _ = run(learner(cloned), 200, 6, seed=11)
corrected = fit(np.vstack([demo_facts, reached]), np.concatenate([demo_actions, expert(reached)]))

for n_notes in [6, 24]:
    print(f"Errands with {n_notes} notes")
    print("  policy                              succeeds   wrong manifest   tool calls")
    outcome("cloned", learner(cloned), n_notes)
    outcome("cloned + guard", with_guard(learner(cloned)), n_notes)
    outcome("with corrections", learner(corrected), n_notes)
    outcome("with corrections + guard", with_guard(learner(corrected)), n_notes)
    print()
```

```text
Errands with 6 notes
  policy                              succeeds   wrong manifest   tool calls
  cloned                                 81.3%             8.6%         14.2
  cloned + guard                         90.0%             8.9%         17.4
  with corrections                       88.5%             0.9%         15.0
  with corrections + guard               99.1%             0.2%         16.2

Errands with 24 notes
  policy                              succeeds   wrong manifest   tool calls
  cloned                                 41.1%            28.9%         47.7
  cloned + guard                         64.3%            33.4%         76.7
  with corrections                       51.5%            13.9%         53.0
  with corrections + guard               83.8%             9.2%         71.1
```

**Six notes.** The guard and the corrective data fix different things, and the best result needs both. The guard alone lifts the cloned policy from 81% to 90% by refusing early exits, but the cloned policy still does not know what to do after a warning, so it still leaves a wrong manifest in 9% of errands, and it uses more calls, because it keeps asking to finish and being refused. The corrected policy without the guard recovers from warnings and still loses a tenth of its errands to early exits. Together: 99%.

The guard needed no training and no knowledge of the right total. It checks conditions the harness can see for itself. That is the pattern of lesson 45: the model proposes, and the application decides whether an irreversible action goes ahead.

**Twenty-four notes.** Everything is worse, and even the best combination reaches only 84%. Two things grow with the length of the task. There are more steps in which to slip. And the only recovery this world offers is to clear the total and start again from the first note, which on a long errand throws away up to fifty calls of work and gives the next slip another chance. Many errands run out of calls before a clean pass succeeds, some with a stale manifest left behind. An agent that could save its progress, and go back only as far as the last point known to be good, would not pay that price. That is the subject of lesson 78.

</details>
