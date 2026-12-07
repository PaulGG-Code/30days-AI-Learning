"""
Lesson 78: A long task, a limited context window, and the arithmetic of reliability

A simulation, not a language model. An agent works through a task of 80 steps.
Every step adds a few hundred tokens of tool output to its context. Along the
way it learns 12 key facts (a path, a constraint, a decision), and each fact
is needed again at some later step. If a needed fact is gone, the task fails.

  Part 1  Four ways to manage the context, compared on success and on cost:
            keep everything   (needs a window as big as the whole task)
            truncate          (drop the oldest turns when the window is full)
            summarise         (compress the oldest turns; some facts get lost)
            external notes    (write each fact to a file; re-read it when needed)
  Part 2  Reliability: if each step succeeds with probability p, n steps
          succeed with probability p**n. What verification and retry change.

Only numpy and the standard library. Deterministic.
"""
import numpy as np

N_STEPS, N_FACTS = 80, 12
WINDOW = 6000          # tokens the context may hold (not counting the task statement)
TASK_TOKENS = 400      # the task statement: always kept, in every strategy
SUMMARY_RATIO = 0.2    # a summary is 20% as long as what it replaces...
SUMMARY_KEEPS = 0.95   # ...and each fact in it survives with this probability
NOTE_TOKENS = 20       # one fact written to the notes file
NOTE_WRITTEN = 0.99    # how often the agent does write down a fact it should


def make_task(rng):
    """Random step sizes, when each fact is learned, and when it is needed again."""
    sizes = rng.integers(150, 451, N_STEPS).astype(int)
    learned = np.sort(rng.choice(50, N_FACTS, replace=False)).astype(int)
    needed = learned + 5 + (rng.random(N_FACTS) * (N_STEPS - 5 - learned)).astype(int)
    return sizes, learned, needed


def run_task(strategy, task, rng):
    """Returns (facts missing when needed, tokens read over the whole task, peak context)."""
    sizes, learned, needed = task
    context = []                       # oldest first; each item is [tokens, set of facts in it]
    in_context, notes = 0, set()
    tokens_read, peak, missing = 0, 0, 0
    for step in range(N_STEPS):
        # 1. Does this step need a fact from earlier? Is it still in front of the model?
        for fact in np.flatnonzero(needed == step):
            if any(fact in facts for _, facts in context):
                continue
            if strategy == "external notes" and fact in notes:
                context.append([NOTE_TOKENS * len(notes), set(notes)])   # re-read the file
                in_context += NOTE_TOKENS * len(notes)
            else:
                missing += 1
        # 2. The model reads its whole context to decide this step, then the result is appended.
        tokens_read += TASK_TOKENS + in_context
        peak = max(peak, TASK_TOKENS + in_context)
        new_facts = set(np.flatnonzero(learned == step).tolist())
        context.append([int(sizes[step]), new_facts])
        in_context += int(sizes[step])
        if strategy == "external notes":
            notes |= {fact for fact in new_facts if rng.random() < NOTE_WRITTEN}
        # 3. Keep the context inside the window.
        if strategy == "summarise" and in_context > WINDOW:
            old_tokens, old_facts = 0, set()
            while old_tokens < WINDOW / 2:                       # take the oldest half...
                tokens, facts = context.pop(0)
                old_tokens += tokens
                old_facts |= facts
            kept = {fact for fact in old_facts if rng.random() < SUMMARY_KEEPS}
            context.insert(0, [int(old_tokens * SUMMARY_RATIO), kept])   # ...replace by a summary
            in_context += int(old_tokens * SUMMARY_RATIO) - old_tokens
            tokens_read += old_tokens                            # writing the summary costs a read
        elif strategy != "keep everything":
            while in_context > WINDOW:                           # drop the oldest turns
                in_context -= context.pop(0)[0]
    return missing, tokens_read, peak


print("PART 1. An 80-step task, 12 facts to remember, a window of 6,000 tokens")
print("  (300 simulated tasks per strategy)")
print("  strategy          task succeeds   facts missing   tokens read   largest context")
print("                                    (of 12)         per task")
for strategy in ["keep everything", "truncate", "summarise", "external notes"]:
    results = [run_task(strategy, make_task(np.random.default_rng(seed)), np.random.default_rng(1000 + seed))
               for seed in range(300)]
    missing, tokens, peak = np.array(results, dtype=float).T
    print(f"  {strategy:16s} {(missing == 0).mean():12.1%} {missing.mean():13.1f} {tokens.mean():15,.0f} {peak.max():16,.0f}")

sizes, learned, needed = make_task(np.random.default_rng(0))
gaps = np.sort(needed - learned)
print(f"\n  In task 0, the facts are needed {gaps.tolist()} steps after they are learned.")
print(f"  A 6,000-token window holds about {WINDOW // int(sizes.mean())} steps of history.")


# --- Part 2: the arithmetic of long tasks ------------------------------------------------
def chance_of_finishing(p, n, detect=0.0):
    """Each step is right with probability p. A check after each step catches a
    wrong step with probability `detect`, and a caught step is redone.
    An uncaught wrong step ruins the task."""
    per_step = p / (1 - (1 - p) * detect)       # right, or (wrong, caught, try again)
    return per_step ** n


def simulate(p, n, detect, rng, tasks=4000):
    """The same thing by simulation. Returns (success rate, average steps taken)."""
    alive = np.ones(tasks, dtype=bool)          # no uncaught mistake so far
    steps_taken = np.zeros(tasks)
    for _ in range(n):
        unsettled = np.ones(tasks, dtype=bool)  # this step is not yet done
        while unsettled.any():
            steps_taken += unsettled
            wrong = unsettled & (rng.random(tasks) >= p)
            caught = wrong & (rng.random(tasks) < detect)
            alive &= ~(wrong & ~caught)
            unsettled = caught                  # only a caught mistake is redone
    return alive.mean(), steps_taken.mean()


print("\nPART 2. Chance of finishing a task of n steps")
lengths = [10, 50, 100, 200, 500]
print("  steps in the task:                        " + "".join(f"{n:>8d}" for n in lengths))
rows = [("p = 0.98, no checking", 0.98, 0.0), ("p = 0.995, no checking", 0.995, 0.0),
        ("p = 0.98, check catches 90% of mistakes", 0.98, 0.9),
        ("p = 0.98, check catches 99% of mistakes", 0.98, 0.99)]
for label, p, detect in rows:
    print(f"  {label:41s} " + "".join(f"{chance_of_finishing(p, n, detect):8.1%}" for n in lengths))

rng = np.random.default_rng(42)
print("\n  Simulated check of the 200-step column (4,000 tasks each):")
for label, p, detect in rows:
    rate, steps = simulate(p, 200, detect, rng)
    print(f"  {label:41s} finished {rate:6.1%}   steps taken {steps:6.1f}")
