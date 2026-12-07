These exercises practise diagnosing what a long-running agent forgot and why, designing a long task so that it can survive its own mistakes, and working out how good and how frequent the checks need to be.

## Exercise 1: The rule that was forgotten at hour three

A coding agent is asked to modernise a large module. The request begins: "Do not change the public function names; other teams depend on them." For two hours the agent works well. In the third hour it renames four public functions "for consistency". Its context had been compacted twice by then: older turns were replaced by a summary beginning "Refactoring module X to modern style; tests passing so far." The team's first reaction is to switch to a model with a window four times as large. Explain what happened, why the larger window is not a real fix, and what you would change. Give at least three changes.

<details>
<summary>Show answer</summary>

**What happened.** The constraint lived in one place: the first message. When the context filled, the oldest turns were summarised, and the summary kept what looked like the essence of the work (what is being refactored, that tests pass) and dropped the constraint. From then on the agent was not ignoring the rule. As far as its context went, the rule had never been given. This is the lesson's summarising strategy: each round keeps most things, and a fact that must survive every round eventually does not. The agent also had no signal that anything was missing, and renaming for consistency is a reasonable thing to do in the absence of the rule.

**Why a larger window is not a fix.** It moves the first compaction from hour one to perhaps hour four, so this task might have survived, and the next, longer one will not. It also costs more at every step, because each step reads the whole context, and a rule stated once, a hundred thousand tokens back in the middle of a long context, is not reliably used even while it is technically present.

**Changes.**

1.  **Pin the task statement.** Constraints and the goal should be outside the part of the context that gets summarised and kept verbatim for the whole task, as every strategy in the lesson's simulation kept the task statement.
2.  **A progress file with the constraints at the top.** The agent writes the goal, the rules, what is done and what is next to a file, and re-reads it at the start of each stage and after each compaction. The rule then depends on having been written once, not on surviving every summary.
3.  **Tell the summariser what must be preserved.** Instructions for compaction should name constraints, decisions and open problems as things to carry forward word for word.
4.  **A check that does not depend on memory.** A test that lists the module's public names and compares them with the original list would have failed the moment the first function was renamed. That is the strongest fix, because it works even when the agent has forgotten the rule, and it turns a silent error into one caught at the next checkpoint.

The general point: anything that must hold for the whole task should live in a durable place and, where possible, be enforced by a check.

</details>

## Exercise 2: Three hundred files

An agent must migrate 300 configuration files to a new format. Experience says it converts a file correctly about 99 times in 100. The plan is: convert all 300 in one session, then report. Estimate the chance that all 300 are right. Then redesign the task so that the result can be trusted, saying what is saved, what is checked, how a failure is handled, and what the agent's context needs to contain at any moment.

<details>
<summary>Show answer</summary>

**The estimate.** `0.99**300` is about 0.05. There is roughly a 5% chance that every file is right, and on average three files will be wrong, with nothing to say which. Asking the agent to "be careful" changes `p` slightly and leaves the shape of the problem alone. Even at 999 in 1,000 the chance of a clean run is only about 74%.

**The redesign.**

*   **One file is one stage.** Each file is converted, checked and recorded before the next is started. The files are independent, so a mistake in one need not touch the others.
*   **A check outside the model, per file.** Parse the new file with the real parser for the new format. Better, load both old and new files and compare the settings they produce. A wrong conversion is then caught at once with high probability, and the lesson's table applies: with `p = 0.99` and a check that catches 99% of mistakes, the chance of 300 clean files is about 97%, where it was 5%.
*   **Retry, then escalate.** A file that fails its check is converted again from the original, which is kept untouched, so retrying is safe to repeat. A file that fails three times is put on a list for a person and the run continues.
*   **A progress file.** A list of all 300 with a status for each: pending, converted and verified, or needs review. The work can stop and resume at any point, and the final report is this list, not the agent's recollection.
*   **A small context.** The agent needs the conversion rules, the progress file and the one file in hand. It does not need the 180 files already done. Each file, or each batch of ten, can be given to a fresh context (a sub-agent) with the same short brief, so the context never fills, the cost per file stays constant, and a confusion picked up on one file does not carry over to the next.
*   **A final check of the whole.** Count: 300 inputs, 300 outputs or entries on the review list. Start the system that reads the files in a test environment.

The design does not make the agent any more accurate per file. It makes its errors visible, cheap to repair, and unable to accumulate.

</details>

## Exercise 3: How good does the check have to be?

The lesson's table showed that checking each step transforms a long task. Open the "Run it" tab and pick `exercise_3_how_good_a_check.py` from the file list. The simulation in it is complete, and the three formula functions are placeholders. Write `chance_of_finishing` and `expected_steps` so that the formula columns agree with the simulated ones, then write `detect_needed` and use it to find how good a check must be to finish 90% of tasks, for several step accuracies and task lengths. You are done when the formula and simulated columns agree to within about a percentage point and the second table is filled in.

<details>
<summary>Show answer</summary>

```python
import numpy as np


def simulate(p, n, detect, rng, tasks=4000):
    """Each step is right with probability p. A check after each step catches a
    wrong step with probability `detect`; a caught step is redone; an uncaught
    wrong step ruins the task. Returns (success rate, average steps taken)."""
    alive = np.ones(tasks, dtype=bool)
    steps_taken = np.zeros(tasks)
    for _ in range(n):
        unsettled = np.ones(tasks, dtype=bool)
        while unsettled.any():
            steps_taken += unsettled
            wrong = unsettled & (rng.random(tasks) >= p)
            caught = wrong & (rng.random(tasks) < detect)
            alive &= ~(wrong & ~caught)
            unsettled = caught
    return alive.mean(), steps_taken.mean()


def chance_of_finishing(p, n, detect):
    """A step ends well if it is right (p), or wrong and caught ((1 - p) * detect)
    and then ends well on the retry. So x = p + (1 - p) * detect * x, which gives
    x = p / (1 - (1 - p) * detect). All n steps must end well."""
    per_step = p / (1 - (1 - p) * detect)
    return per_step ** n


def expected_steps(p, n, detect):
    """Each step is attempted until it is not caught: 1 / (1 - (1 - p) * detect) tries."""
    return n / (1 - (1 - p) * detect)


def detect_needed(p, n, goal):
    """The smallest detection rate (to 3 decimals) that reaches the goal."""
    for detect in np.arange(0, 1.0005, 0.001):
        if chance_of_finishing(p, n, detect) >= goal:
            return detect
    return None


N = 200
rng = np.random.default_rng(1)
print(f"A task of {N} steps, each right with probability 0.98")
print("  check catches   formula   simulated   steps taken (formula, simulated)")
for detect in [0.0, 0.5, 0.9, 0.99, 1.0]:
    rate, steps = simulate(0.98, N, detect, rng)
    print(f"  {detect:11.0%}   {chance_of_finishing(0.98, N, detect):8.1%}   {rate:8.1%}"
          f"   {expected_steps(0.98, N, detect):10.1f} {steps:8.1f}")

print("\nDetection rate needed to finish 90% of tasks:")
for p in [0.95, 0.98, 0.995]:
    for n in [50, 200, 1000]:
        need = detect_needed(p, n, 0.90)
        print(f"  p = {p:5.3f}, {n:4d} steps: " + (f"{need:.1%}" if need is not None else "impossible"))
```

```text
A task of 200 steps, each right with probability 0.98
  check catches   formula   simulated   steps taken (formula, simulated)
           0%       1.8%       1.6%        200.0    200.0
          50%      13.1%      13.1%        202.0    202.0
          90%      66.5%      66.8%        203.7    203.7
          99%      96.0%      95.8%        204.0    204.0
         100%     100.0%     100.0%        204.1    204.0

Detection rate needed to finish 90% of tasks:
  p = 0.950,   50 steps: 96.0%
  p = 0.950,  200 steps: 99.0%
  p = 0.950, 1000 steps: 99.8%
  p = 0.980,   50 steps: 89.7%
  p = 0.980,  200 steps: 97.5%
  p = 0.980, 1000 steps: 99.5%
  p = 0.995,   50 steps: 58.1%
  p = 0.995,  200 steps: 89.6%
  p = 0.995, 1000 steps: 98.0%
```

The formula and the simulation agree, so the reasoning in the docstring holds: a step ends well if it is right, or if it is wrong, caught, and then ends well.

Three things stand out. First, a mediocre check is nearly worthless on a long task: catching half the mistakes lifts a 200-step task from 2% to 13%. The uncaught half is still far too many. Second, the cost of retrying is tiny: about 204 steps in place of 200, whatever the detection rate, because only 2% of steps ever need redoing. Reliability here is bought with the quality of the check, not with extra work. Third, the second table shows how demanding long tasks are. For 1,000 steps the check must catch 98% to 99.8% of mistakes, whichever agent is used. A better agent lowers the requirement (at 200 steps, from 99% for `p = 0.95` to about 90% for `p = 0.995`) and never removes it.

This is why the strongest checks are mechanical ones (tests, parsers, comparisons of counts) and why a second look by the same model, which might catch half of its own mistakes, is not enough for long work.

</details>

## Exercise 4: How often to save and check

Exercise 3 checked after every step, free of charge. A real check costs something. Open the "Run it" tab and pick `exercise_4_checkpoint_spacing.py`. In it a 200-step task has silent mistakes (each step is right 98% of the time), and a check that costs as much as four steps and catches everything. As written, `average_cost` checks only at the end and restarts the whole task on failure. Change it to check every `spacing` steps and go back only to the last checkpoint, write `formula` to predict the cost without simulating, and find the cheapest spacing. You are done when the simulated and formula columns agree and you can say why both very frequent and very rare checks are expensive.

<details>
<summary>Show answer</summary>

```python
import numpy as np

N_STEPS = 200        # length of the task
P_STEP = 0.98        # each step is right with this probability; a wrong step is silent
CHECK_COST = 4       # a check costs as much as 4 steps, and it catches every mistake
TASKS = 1000


def average_cost(spacing, rng):
    """Work in segments of `spacing` steps. After each segment run a check.
    If any step in the segment was wrong, go back to the last checkpoint (the
    start of the segment) and do the segment again. Returns the average total
    cost per task, in step-equivalents: steps done plus CHECK_COST per check."""
    cost = np.zeros(TASKS)
    for _ in range(N_STEPS // spacing):
        unsettled = np.arange(TASKS)                    # tasks that have not passed this segment
        while len(unsettled) > 0:
            cost[unsettled] += spacing + CHECK_COST
            all_right = (rng.random((len(unsettled), spacing)) < P_STEP).all(axis=1)
            unsettled = unsettled[~all_right]           # failed the check: redo the segment
    return cost.mean()


def formula(spacing):
    """A segment passes with probability P_STEP ** spacing, so it is attempted
    1 / P_STEP ** spacing times on average, each attempt costing spacing + CHECK_COST."""
    return (N_STEPS / spacing) * (spacing + CHECK_COST) / P_STEP ** spacing


rng = np.random.default_rng(7)
print(f"A {N_STEPS}-step task, steps right {P_STEP:.0%} of the time, a check costs {CHECK_COST} steps")
print("  check every   checks   average cost (simulated)   formula   times the bare 200 steps")
best = None
for spacing in [1, 2, 5, 10, 20, 40, 100, 200]:
    cost = average_cost(spacing, rng)
    if best is None or cost < best[1]:
        best = (spacing, cost)
    print(f"  {spacing:5d} steps  {N_STEPS // spacing:6d}   {cost:22,.0f}   {formula(spacing):9,.0f}   {cost / N_STEPS:12.1f}x")
print(f"\n  Cheapest: a check every {best[0]} steps, {best[1]:,.0f} step-equivalents.")
print(f"  A check only at the end costs {formula(200) / best[1]:.0f} times as much.")
```

```text
A 200-step task, steps right 98% of the time, a check costs 4 steps
  check every   checks   average cost (simulated)   formula   times the bare 200 steps
      1 steps     200                    1,020       1,020            5.1x
      2 steps     100                      624         625            3.1x
      5 steps      40                      398         398            2.0x
     10 steps      20                      342         343            1.7x
     20 steps      10                      361         359            1.8x
     40 steps       5                      501         494            2.5x
    100 steps       2                    1,604       1,568            8.0x
    200 steps       1                   11,619      11,599           58.1x

  Cheapest: a check every 10 steps, 342 step-equivalents.
  A check only at the end costs 34 times as much.
```

The cost has two parts that pull in opposite directions. Check after every step and almost nothing is ever redone, and 200 checks at four steps each make the task five times as expensive as the bare work. Check only at the end and there is a single check, and it fails 98 times in 100 (`0.98**200` is under 2%), each failure throwing away all 200 steps: 58 times the bare work. Between the two, a check every 10 steps costs 1.7 times the bare work. A segment of 10 steps passes 82% of the time, so little is redone, and only 20 checks are paid for.

The best spacing depends on the two numbers in the file. If checks get cheaper, check more often. If steps get more reliable, check less often. If either is unknown, err towards checking too often. The worst that frequent checking can do here is the first row, three times the optimum. Rare checking has no such ceiling: every 100 steps costs nearly five times the optimum, and a single check at the end costs 34 times.

The same trade-off appeared in lesson 68, where a long training run saved checkpoints so that a crash cost hours and not weeks. An agent's long task is the same kind of thing: work that will be interrupted by its own mistakes, made affordable by saving verified progress at the right intervals.

</details>
