
# Lesson 78: Memory and long tasks: working beyond one context window

## The map case and the logbook

On a traverse of several weeks, our explorer keeps the current map sheets in a clear case on the chest strap. The case holds four sheets. As the route moves on, old sheets go to the bottom of the pack, and what was pencilled in their margins (the spring that was dry, the bridge that was out) goes with them. Three weeks later the route loops back towards that bridge. What the explorer knows about it then depends on one habit: whether the note was copied into the logbook before the sheet was put away.

Lesson 77 ended with an agent that could not finish long errands. This lesson is about long work in general. It has two halves. The first is memory: the context window is the model's map case, and we compare ways of coping when the task is bigger than the case. The second is arithmetic: over many steps, small error rates multiply, and what saves a long task is checking and recovery more than brilliance.

## The context window is working memory with a hard limit

During a task a model's weights do not change. Everything it knows about this particular task (the request, what it has tried, what the tools returned, what it decided) is in its **context window**: the sequence of tokens it reads to produce the next one. The window has a maximum length, fixed by how the model was built and trained, and an agent fills it quickly, because every tool result is appended to it.

Three things happen as it fills.

**Cost grows.** To take each step the model reads its whole context. If every step adds a few hundred tokens, step 100 reads a hundred times as much as step 1, and the total read over the task grows with the square of the number of steps. Lesson 65 covered why long contexts are expensive inside the model, and lesson 79 will show how caching reduces the repeated work. It reduces it. It does not make a long context free.

**The limit arrives.** Beyond the maximum, something has to be removed before the model can continue.

**Quality can fall before the limit.** Published studies have found that models use information at the very start and the very end of a long context more reliably than information in the middle, and that accuracy on a task can drop as the context gets longer, well short of the maximum. A fact that is technically still in the window is not guaranteed to be used.

So a larger window postpones the problem and does not remove it. Tasks grow to fill whatever window exists.

## The task for this lesson

The worked example is a simulation. No language model is involved, and that should be kept in mind when reading its numbers. An agent works through a task of 80 steps. Each step appends between 150 and 450 tokens of tool output to the context. Along the way the agent learns 12 key facts, each at some step, and each fact is needed again at a later step. If a needed fact is no longer available, that counts as missing, and a task with any missing fact has failed. The window holds 6,000 tokens of history plus the task statement, which every strategy keeps.

```text
  In task 0, the facts are needed [7, 7, 8, 11, 13, 16, 20, 21, 25, 30, 47, 61] steps after they are learned.
  A 6,000-token window holds about 19 steps of history.
```

Half of the facts are needed after they would have scrolled out of the window.

## Strategies for a task bigger than the window

**Truncation.** When the window is full, drop the oldest turns. It is simple and cheap, and whatever was in the dropped turns is gone without a trace. The model does not know that it has forgotten something.

**Summarising, or compaction.** When the window is nearly full, replace the oldest part with a much shorter summary written by the model. The gist survives. The risk is in the detail: a summary keeps what seemed important when it was written, and a later summary of that summary has to choose again.

```python
        if strategy == "summarise" and in_context > WINDOW:
            old_tokens, old_facts = 0, set()
            while old_tokens < WINDOW / 2:                       # take the oldest half...
                tokens, facts = context.pop(0)
                old_tokens += tokens
                old_facts |= facts
            kept = {fact for fact in old_facts if rng.random() < SUMMARY_KEEPS}
            context.insert(0, [int(old_tokens * SUMMARY_RATIO), kept])   # ...replace by a summary
```

In the simulation a summary is 20% as long as what it replaces and keeps each fact with probability 95%.

**External notes.** The agent writes what matters to a file as it goes, outside the context, and reads the file back when it needs to. The file does not scroll away, and it survives a restart. The agent must remember to write, and must know to look.

```python
            if strategy == "external notes" and fact in notes:
                context.append([NOTE_TOKENS * len(notes), set(notes)])   # re-read the file
                in_context += NOTE_TOKENS * len(notes)
```

Here the agent writes down a fact it should with probability 99%, each note costs 20 tokens, and the window itself is managed by truncation.

**Retrieval.** Keep everything outside the context (old turns, files, earlier results) and search it when a question comes up, as lesson 43 did with documents. This suits material too large to note by hand, when it is not known in advance which parts will matter. It fails when the search does not find the right passage, and the agent has to realise that there is something to search for.

**Sub-agents with clean contexts.** Hand a self-contained part of the task to a separate agent that starts with an empty context and a short brief. It does its part, perhaps reading thousands of tokens along the way, and returns a short report. The main agent's context grows only by the report. The price is paid at the hand-over: what the brief leaves out, the sub-agent does not know, and what the report leaves out is lost.

The first three, and a reference agent with an unlimited window, are compared in the example:

```text
PART 1. An 80-step task, 12 facts to remember, a window of 6,000 tokens
  (300 simulated tasks per strategy)
  strategy          task succeeds   facts missing   tokens read   largest context
                                    (of 12)         per task
  keep everything        100.0%           0.0         982,026           26,274
  truncate                 0.0%           8.0         439,415            6,400
  summarise               23.3%           1.3         396,246            6,400
  external notes          89.3%           0.1         439,968            6,640
```

Keeping everything loses nothing, needs a window more than four times as large, and reads more than twice as many tokens. That gap widens with length: double the task, and the tokens read by this strategy roughly quadruple, while the others double.

Truncation fails every task. Eight of the twelve facts are gone when they are needed.

Summarising loses only 1.3 facts per task on average, and still fails three tasks in four, because a task needs all its facts. Notice how a 95% summary produces that result. An early fact does not pass through one summary. It passes through every later round of summarising, and each round is another 5% chance of losing it. Lossy steps repeated are the same arithmetic as the second half of this lesson.

External notes succeed 89% of the time at about the cost of truncation. The failures are facts the agent never wrote down: `0.99**12` is 89%. The file is reliable, and the habit of writing to it is the weak point.

The percentages come from the assumptions typed at the top of the file, and other assumptions would give other numbers. The pattern is what to keep: a fact held only in the context depends on never being dropped or mis-summarised, and a fact in a durable store depends only on having been written once.

## The arithmetic of long tasks

Lesson 75 met this arithmetic for chains of reasoning. It governs agents even more. If each step of a task succeeds with probability `p`, and the task needs all `n` steps, the chance of finishing is `p**n`.

Now add a check after each step that catches a wrong step with probability `detect`, and let the agent redo a step that was caught. A step then ends well if it is right, or if it is wrong, caught, and ends well on the next try:

```python
def chance_of_finishing(p, n, detect=0.0):
    """Each step is right with probability p. A check after each step catches a
    wrong step with probability `detect`, and a caught step is redone.
    An uncaught wrong step ruins the task."""
    per_step = p / (1 - (1 - p) * detect)       # right, or (wrong, caught, try again)
    return per_step ** n
```

```text
PART 2. Chance of finishing a task of n steps
  steps in the task:                              10      50     100     200     500
  p = 0.98, no checking                        81.7%   36.4%   13.3%    1.8%    0.0%
  p = 0.995, no checking                       95.1%   77.8%   60.6%   36.7%    8.2%
  p = 0.98, check catches 90% of mistakes      98.0%   90.3%   81.6%   66.5%   36.1%
  p = 0.98, check catches 99% of mistakes      99.8%   99.0%   98.0%   96.0%   90.3%
```

Read the first row across. An agent that is right 98% of the time per step finishes four short tasks in five, and almost no 200-step task. Nothing about the agent changed between the columns. Only the length did.

Now read down the 200-step column. Making the agent four times less error-prone (0.995 against 0.98) lifts it from 1.8% to 36.7%. Leaving the agent as it is and adding a check that catches nine mistakes in ten lifts it to 66.5%, and a check that catches 99 in 100 lifts it to 96%. On long tasks, a modest agent that verifies and retries beats a much better agent that does not. The simulation in the example confirms the column and shows the price in extra steps:

```text
  Simulated check of the 200-step column (4,000 tasks each):
  p = 0.98, no checking                     finished   1.5%   steps taken  200.0
  p = 0.995, no checking                    finished  36.8%   steps taken  200.0
  p = 0.98, check catches 90% of mistakes   finished  65.5%   steps taken  203.7
  p = 0.98, check catches 99% of mistakes   finished  96.2%   steps taken  204.0
```

Four extra steps in two hundred. The checks themselves also cost something, which this table leaves out and exercise 4 puts back.

Two cautions. The quality of the check matters as much as its existence: the difference between catching 90% and 99% is the difference between 66% and 96%. And, as in lesson 75, a check is only as good as it is independent. Running the tests, re-reading the file that was written, or comparing a count against the source catches mistakes that the agent re-reading its own reasoning will wave through.

## Designing tasks so that progress is saved and checked

The two halves of the lesson lead to the same design. A long task should be built so that it can be interrupted at any point and picked up again, by the same agent with a fresh context or by a different one.

*   **Checkpoints.** Break the work into stages with a definite end: a file saved, a test passing, an item ticked off a list. After a failure, go back to the last good checkpoint. Lesson 77's agent could only start again from the first note, which is why its long errands failed.
*   **Verification at each checkpoint.** Check the stage with something outside the model before building on it. An error caught at once costs one stage. An error found at the end costs everything after it.
*   **A progress file.** What the goal is, what has been done, what was decided and why, what comes next. It is written for a reader with no memory, because after the next compaction that is who will read it.
*   **Notes before compaction.** Facts that will matter later are written down when they are learned, not when they are about to be lost.
*   **Steps that are safe to repeat.** If redoing a step does no harm (writing a file again, not sending an email again), retrying is cheap, and recovery needs no judgement.

## Common mistakes, when not to bother, and how to know it is working

*   **Trusting a bigger window to solve it.** Cost still grows with the square of the length, and use of the middle of the context is unreliable.
*   **Summaries of summaries with no durable record.** Each round loses a little, and nothing shows what went.
*   **Notes that are written and never read.** The agent needs a reason to consult them: at the start of each stage, and whenever it is about to rely on something it cannot see.
*   **Checking with the same eyes.** A model reviewing its own step, in the same context, shares the misunderstanding that produced the error.
*   **No limits.** A long task needs a budget of steps, tokens and time, and a defined behaviour when it runs out.

When not to bother: a task that fits comfortably in the window, with room to spare, is best done in one context. Notes, summaries and sub-agents all add overhead and all lose something. They are for when the alternative is losing more.

You know it is working when success rate falls only slowly as tasks get longer, when the tokens used grow in proportion to the length of the task and not faster, and when the agent passes the interruption test: stop it halfway, start a fresh context with only its files, and see whether it carries on correctly.

## What changes at scale, and where this leads

Real windows are far larger than 6,000 tokens, and real tasks are longer in proportion, so the shape of the problem is the same. The simulation's probabilities stand in for things that vary in practice: how good a model's summaries are depends on what it is told to preserve, whether it takes notes depends on prompting, on the harness around it, and on training of the kind lessons 76 and 77 described, and a real check is a test suite or a second reading, not a number called `detect`. What does not change is `p**n`. It is why the engineering of long-running agents is mostly the engineering of checkpoints, verification and recovery.

One cost has run through this whole lesson: at every step the model reads its context again. Lesson 79 looks at how generation is made fast and affordable, by caching what has already been computed, by batching many requests together, and by speculative decoding.

---

*"What is in the map case is what the explorer knows today; what is in the logbook is what the explorer will still know when it matters."*

**End of Lesson 78**

---
