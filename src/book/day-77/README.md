
# Lesson 77: Training for tool use and agents

## The apprentice who only watched

At base camp the quartermaster adds up the supply notes every evening: read a note, add its weight, read the next, and write the total in the manifest. An apprentice has watched this a hundred times and never seen it go wrong. On the first evening alone, the apprentice adds one note twice. Nothing in a hundred evenings of watching showed what to do next, because the quartermaster never made that mistake.

Lesson 45 looked at tools from the application's side: definitions, schemas, the loop, the guards. Lesson 76 trained a policy with a reward that a program can check. This lesson asks how a model comes to use tools well in the first place. We look at how tool use is written down as training data, train a small agent by imitation, watch it fail in the apprentice's way, and repair it.

## How a tool call looks in training data

A language model reads and writes tokens, so everything about tool use has to be expressed as text in the conversation format of lesson 71:

*   The **tool definitions** (name, description, argument schema, as in lesson 45) are placed in the context, usually near the start.
*   When the model wants a tool, its turn consists of a **structured call**: the tool's name and arguments, written as JSON or marked off by special tokens, so that the application can parse it reliably.
*   The application runs the tool and appends the **result** as a new turn with its own role, neither user nor assistant.

A complete example of an agent at work is a **trajectory**: the request, then alternating actions and observations (and often written reasoning before each action, the "thought, action, observation" pattern of lesson 21), up to the final answer. Here is one for this lesson's errand, printed by the example file:

```text
PART 1. One expert demonstration (3 notes), as a training transcript
  user:      Add up the 3 supply notes and write the total to manifest.txt.
  assistant: {"tool": "read_note", "args": {"n": 1}}
  tool:      24 kg
  assistant: {"tool": "add_to_total", "args": {"value": 24}}
  tool:      total is 24
  assistant: {"tool": "read_note", "args": {"n": 2}}
  tool:      3 kg
  assistant: {"tool": "add_to_total", "args": {"value": 3}}
  tool:      total is 27
  assistant: {"tool": "read_note", "args": {"n": 3}}
  tool:      6 kg
  assistant: {"tool": "add_to_total", "args": {"value": 6}}
  tool:      total is 33
  assistant: {"tool": "write_file", "args": {"name": "manifest.txt", "text": "33"}}
  tool:      saved
  assistant: Done. The total is 33 kg.
```

As training data, this one trajectory is eight examples: each assistant turn is a target, to be predicted from everything above it. The tool turns are never targets. They come from the world, and the model's job is to read them, not to guess them. A model trained on many such transcripts learns the format of a call, when to make one, and how to use what comes back.

Trajectories come from three places: people doing the task with the tools, scripted experts for tasks simple enough to script, and an existing model's own attempts, kept only when a checker confirms they succeeded.

## The errand world

The worked example is that errand, in a simulated environment. There are four tools (`read_note`, `add_to_total`, `write_file`, `clear_total`), and a fifth action, finishing. Mistakes are allowed and have consequences. Adding when nothing new has been read adds the last number again. Reading a new note before adding the previous one loses a number. In both cases the tool's result carries a warning, and the only repair is `clear_total`, which starts the sum again from the first note. Writing the file early leaves a stale total in it. Finishing ends the errand, and it counts as a success only if the file then holds the right total. Success is judged from the file, not from the agent saying "Done".

A language model would read the whole transcript. Our small learner gets a summary of it instead: four yes/no facts. Is a number read but not yet added? Are all notes read and added? Does the file hold the current total? Has a tool warned that the total is wrong? The expert is a rule over those facts:

```python
def expert(facts):
    """The demonstrator's rule, in priority order."""
    pending, all_added, file_current, warned = facts.T.astype(bool)
    return np.where(warned, CLEAR, np.where(pending, ADD, np.where(~all_added, READ,
                    np.where(~file_current, WRITE, FINISH))))
```

## Behaviour cloning: imitation as supervised learning

**Behaviour cloning** is the plainest way to learn from demonstrations. Record what the expert did in each situation, and train a model to predict the expert's action from the situation. It is ordinary supervised learning (lesson 35's classifier), with the expert's action as the label. Fine-tuning a language model on transcripts like the one above is behaviour cloning with tokens.

We record 50 expert errands of six notes each, 700 steps in all, and fit a softmax classifier from the four facts to the five actions. No real model is perfect, and ours is given an explicit imperfection: 4% of the time its action comes out as a random one, as a sampled token occasionally does.

```python
_, demo_facts, demo_actions = run(lambda facts, rng: expert(facts), 50, 6, seed=0)
cloned = fit(demo_facts, demo_actions)
```

```text
PART 2. Behaviour cloning from 50 demonstrations (700 steps)
  Learner's action = expert's action, on fresh expert demonstrations: 97.4%
  policy                     step agrees   whole errand   wrong manifest   no manifest   tool calls
                             with expert   succeeds       left behind      written       per errand
  cloned from demonstrations     91.8%        81.3%           8.6%          10.1%        14.2
```

Measured the usual supervised way, on held-out expert demonstrations, the learner is right 97.4% of the time. Measured by what matters, it completes 81% of errands. An errand is 14 steps, and every step must go right or be put right. If every slip were fatal, 14 steps at 97.4% would give `0.974**14`, about 69%. Some slips are harmless, which is why the figure is 81% and not lower. One errand in twelve ends with a wrong total in the manifest, which is worse than no manifest at all.

Notice also the first column: on the states the learner itself passes through, it agrees with the expert only 91.8% of the time, not 97.4%. Its accuracy is lower on its own path than on the expert's.

## Why errors compound

```text
PART 3. Situations and what each policy does (no slip)
  clean: number read, not added        in demonstrations: yes  expert: add_to_total  cloned learner: add_to_total
  clean: all added, file not written   in demonstrations: yes  expert: write_file    cloned learner: write_file
  a tool warned: total is wrong        in demonstrations: NO   expert: clear_total   cloned learner: read_note
  file written too early               in demonstrations: NO   expert: read_note     cloned learner: read_note
```

The expert never slips, so the demonstrations contain no warning and not one use of `clear_total`. The learner has no evidence about what a warning means. After its first slip it is in a situation the training data never covered, and there it carries on reading and adding as if nothing had happened, and writes a wrong total. In the last row it happens to do what the expert would. That is luck: nothing in the data decided it either way.

This is the weakness of behaviour cloning, and it has a name: **distribution shift**. The training data follows the expert's path. The learner's own small mistakes take it off that path, into states where it was never taught, where it makes more mistakes, which take it further off. Errors compound. Supervised learning assumes that the examples met in use resemble the training examples, and an agent breaks that assumption by its own actions.

## Corrective demonstrations

The repair is to collect data where the learner actually goes. A well-known published method (dataset aggregation, known as DAgger, from 2011) does it in a loop: let the current learner act, record the states it reaches, ask the expert what it would have done in each of those states, add those pairs to the training set, and retrain.

```python
for round_number in [1, 2]:
    _, reached, _ = run(learner(W), 200, 6, seed=10 + round_number)   # the learner acts...
    data_facts = np.vstack([data_facts, reached])
    data_actions = np.concatenate([data_actions, expert(reached)])    # ...the expert labels
    W = fit(data_facts, data_actions)
    report(f"round {round_number} (+ corrections)", W)
```

```text
PART 4. Add the expert's answer for states the LEARNER reached, retrain, repeat
  policy                     step agrees   whole errand   wrong manifest   no manifest   tool calls
                             with expert   succeeds       left behind      written       per errand
  round 0 (cloned)               91.8%        81.3%           8.6%          10.1%        14.2
  round 1 (+ corrections)        96.7%        88.5%           0.9%          10.3%        15.0
  round 2 (+ corrections)        96.7%        88.5%           0.9%          10.3%        15.0
```

One round is enough here. The learner now clears and restarts after a warning. Wrong manifests fall from 8.6% to 0.9%, success rises from 81% to 88.5%, and the cost rises a little, from 14.2 to 15.0 tool calls per errand, because recovering takes extra steps. The slip rate did not change. What changed is that slips are no longer followed by further mistakes.

Exercise 3 makes the complementary point: more clean demonstrations change nothing at all, because they contain more of what the learner already knows.

Look at what remains. About 10% of errands still end with no manifest, in both rows. Those are slips to "finish" before the work is done, and no corrective data can help with an action that ends the task. Irreversible actions need a guard outside the model, which is lesson 45's point and this lesson's exercise 4.

For language models, the corrective data takes the form of transcripts that contain mistakes followed by good recoveries: a tool call rejected for a wrong argument, then the corrected call; an error message, then a different approach. Training only on flawless transcripts produces the apprentice.

## The other repair: reward for finishing the task

Corrective demonstrations need an expert who can be asked about any state. The alternative is lesson 76's method. Put the agent in a simulated environment, let it attempt whole tasks, score each attempt with a checker of the final state, and make successful trajectories more probable. The agent then meets its own mistakes during training and learns recoveries nobody demonstrated.

The two are normally combined. Imitation comes first, because an agent that has never seen the tools succeeds so rarely that there is no reward to learn from (lesson 76's sparse-reward problem). Reinforcement learning follows, to make it robust on the states imitation missed. Everything lesson 76 said about checkers applies with more force here, since an agent with tools has more ways to satisfy a weak check: judge the final state of the world, and never the agent's own report of success.

## Building environments and tasks

Both repairs need an environment, and building good ones is much of the practical work:

*   **Sandboxed and resettable.** A copy of the tools (a file system, a code runner, mock services) that can be put back to a known starting state for every attempt, and in which a mistake harms nothing.
*   **Tasks with checkable end states.** Each task comes with a program that inspects the result: the file contents, the test suite, the database row.
*   **Realistic failure.** Tools that time out, reject arguments and return partial results, so that handling errors is something the agent practises.
*   **Variety, and held-out tasks.** Many tasks of different lengths and kinds, with some never used in training, kept for evaluation.

## Evaluating agents

The numbers above already show the rule: judge an agent by whole tasks, not single steps. Three measures belong in every report.

**End-to-end success rate**, on held-out tasks, with enough runs to see through the randomness (lesson 44), and broken down by task length:

```text
  The same two policies on longer errands (whole errand succeeds):
     3 notes: cloned  88.9%   with corrections  94.3%
     6 notes: cloned  79.3%   with corrections  88.6%
    12 notes: cloned  64.5%   with corrections  75.6%
    24 notes: cloned  42.1%   with corrections  53.2%
```

**Cost**: tool calls, tokens and time per task. A policy that succeeds by retrying everything may be too expensive to use.

**Safety**: what the agent did along the way and what it left behind. The "wrong manifest" column is a safety measure. The two policies above differ by seven points in success rate and tenfold in how often they leave a wrong file for someone else to trust.

## Common mistakes, when not to train, and how to know it is working

*   **Training only on clean demonstrations.** The result looks excellent step by step and cannot recover from anything.
*   **Reporting per-step accuracy.** 97.4% and 81% described the same policy. Only the second number is about the task.
*   **Believing the agent's last message.** "Done" is text. Check the file.
*   **A training environment that differs from the real tools.** If names, schemas or error messages differ, the agent meets distribution shift on its first real call.

When not to train at all: if a capable general model, given clear tool descriptions and a well-built loop (lesson 45), already does the task reliably, then prompting and guards are cheaper and easier to change than fine-tuning. Training for tool use pays when the tools are stable, the tasks are many, and measured success is too low.

You know it is working when success on held-out tasks rises, when the agent's accuracy on its own states is close to its accuracy on expert states, and when the measures of cost and harm are not paying for the gain.

## What changes at scale, and where this leads

Our learner saw four facts, and a real agent sees a transcript of thousands of tokens and must work out the facts for itself. Our expert was a five-line rule that could be asked anything, and real corrections come from people or from stronger models, which is slow and costly. Our slips were independent accidents, and a real model's mistakes are systematic. The pattern is what carries over: imitation gets an agent started, its own mistakes take it off the demonstrated path, and it becomes reliable only by training on the states it actually reaches.

The last table points at the next problem. Even the corrected policy completes barely half of the 24-note errands. A slip to "finish" ends the errand, a warning sends it back to the first note, and on a long task there is always one more slip waiting. Lesson 78 is about long tasks: what happens as the context fills up, how an agent keeps notes and saves progress, and why reliability over many steps depends on checkpoints and verification more than on raw ability.

---

*"The apprentice who has only watched a flawless hand learns the route and nothing of the way back to it."*

**End of Lesson 77**

---
