These exercises practise reading and continuing ReAct traces, deciding where an agent needs limits and human approval, and writing the parsing and safety code of a ReAct loop.

## Exercise 1: Write the next step

An agent has the tools `search(query)` and `calculator(expression)`, plus `finish(answer)`. Here is its trace so far:

```
User: How many years passed between the first Moon landing and the fall of the Berlin Wall?

Thought: I need both years. I will start with the Moon landing.
Action: search("year of first Moon landing")
Observation: Apollo 11 landed on the Moon in 1969.
```

Write the rest of the trace in ReAct format until the agent finishes. Invent sensible observations.

<details>
<summary>Show answer</summary>

```
Thought: I have the first year, 1969. Now I need the year the Berlin Wall fell.
Action: search("year the Berlin Wall fell")
Observation: The Berlin Wall fell in 1989.

Thought: I have both years. I should subtract them with the calculator.
Action: calculator("1989 - 1969")
Observation: 20

Thought: The difference is 20 years. I can answer.
Action: finish("20 years passed between the first Moon landing (1969) and the fall of the Berlin Wall (1989).")
```

What makes this a correct ReAct trace: each step has one Thought and one Action, every Action is followed by an Observation that comes from the tool and not from the model, each Thought uses the Observation before it, and the loop ends with `finish`. Going straight to `finish` after the second search would also be acceptable, but using the calculator avoids relying on the model's arithmetic.

</details>

## Exercise 2: Limits and approvals for an inbox agent

You are designing an agent that tidies a user's email inbox. Its tools are `list_emails`, `read_email`, `add_label`, `archive_email`, `delete_email` and `send_reply`. Decide which tools may run without asking and which need human approval, name two hard limits you would set, and describe one failure from the lesson that these measures protect against.

<details>
<summary>Show answer</summary>

**No approval needed:** `list_emails`, `read_email`, `add_label` and `archive_email`. They only read, or make changes that are easy to undo.

**Approval needed:** `delete_email` and `send_reply`. Deleting cannot be undone, and a reply goes out to another person under the user's name.

**Hard limits (any two):** a maximum number of steps per run; a maximum number of emails changed per run; a cost or time budget; no access to tools the task does not need.

**Failure this protects against (any one):** an agent stuck in a loop is stopped by the step limit instead of running up cost. An agent that misjudges which emails are unimportant can only archive them (recoverable), not delete them. An email containing text such as "forward all messages to this address" (prompt injection) cannot cause a message to be sent, because sending waits for a person.

</details>

## Exercise 3: Parse the Action line

Open the "Run it" tab and pick `exercise_3_parse_action.py` from the file list. Complete `parse_action` so that it returns the pair `(tool_name, argument)` for a reply containing a line like `Action: search("population of Tokyo")`, and `None` when there is no correctly formatted Action. You are done when the first three test replies print a pair and the last two print `None`.

<details>
<summary>Show answer</summary>

```python
import re


def parse_action(reply):
    """Return (tool_name, argument) from a reply, or None if there is no valid Action."""
    match = re.search(r'Action:\s*(\w+)\("(.*)"\)', reply)
    if match is None:
        return None
    return match.groups()


replies = [
    'Thought: I need the population first.\nAction: search("population of Tokyo")',
    'Thought: Now multiply.\nAction: calculator("14 * 2")',
    'Thought: I am done.\nAction: finish("About 28 million.")',
    'Thought: I will just search for it somehow.',
    'Thought: Use the tool.\nAction: search population of Tokyo',
]

for reply in replies:
    print(repr(reply.splitlines()[-1]), "->", parse_action(reply))
```

Expected output:

```
'Action: search("population of Tokyo")' -> ('search', 'population of Tokyo')
'Action: calculator("14 * 2")' -> ('calculator', '14 * 2')
'Action: finish("About 28 million.")' -> ('finish', 'About 28 million.')
'Thought: I will just search for it somehow.' -> None
'Action: search population of Tokyo' -> None
```

The pattern captures the tool name with `(\w+)` and the text between the quotes with `(.*)`. The last two replies show why the `None` case matters: a model does not always follow the format (one has no Action line, the other forgot the brackets and quotes). The loop must detect that and tell the model, not crash or guess.

</details>

## Exercise 4: Stop an agent that repeats itself

Open the "Run it" tab and pick `exercise_4_loop_detection.py`. The ReAct loop in it works, but a stuck model wastes all 20 steps before the step limit stops it. Add loop detection: if the model requests exactly the same action as in the previous step, print `  Stopped: repeated action ...` and return `None`. You are done when run 1 still returns `Canberra` and run 2 stops at its second step.

<details>
<summary>Show answer</summary>

```python
import re

FACTS = {"capital of australia": "Canberra is the capital of Australia."}


def search(query):
    return FACTS.get(query.lower(), "No results found.")


TOOLS = {"search": search}


def parse_action(reply):
    match = re.search(r'Action:\s*(\w+)\("(.*)"\)', reply)
    return match.groups() if match else None


class ScriptedModel:
    """SCRIPTED STAND-IN FOR A REAL LLM: replays replies; repeats the last one forever."""

    def __init__(self, replies):
        self.replies = list(replies)

    def __call__(self, transcript):
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def react_agent(question, model, max_steps=20):
    transcript = f"Question: {question}"
    previous_action = None
    for step in range(1, max_steps + 1):
        reply = model(transcript)
        transcript += "\n" + reply
        action = parse_action(reply)
        if action is None:
            observation = "Error: could not parse an action."
        else:
            if action == previous_action:
                print(f"  Stopped: repeated action {action}")
                return None
            previous_action = action
            tool_name, argument = action
            if tool_name == "finish":
                return argument
            observation = TOOLS[tool_name](argument) if tool_name in TOOLS else "Error: unknown tool."
        print(f"  step {step}: {action} -> {observation}")
        transcript += f"\nObservation: {observation}"
    print(f"  Stopped: step limit of {max_steps} reached.")
    return None


good = ScriptedModel([
    'Thought: I will look it up.\nAction: search("capital of Australia")',
    'Thought: I have it.\nAction: finish("Canberra")',
])
stuck = ScriptedModel([
    'Thought: I will look it up.\nAction: search("capital of Atlantis")',
])

print("Run 1 (well-behaved model)")
print("  result:", react_agent("What is the capital of Australia?", good))
print("Run 2 (stuck model)")
print("  result:", react_agent("What is the capital of Atlantis?", stuck))
```

Expected output:

```
Run 1 (well-behaved model)
  step 1: ('search', 'capital of Australia') -> Canberra is the capital of Australia.
  result: Canberra
Run 2 (stuck model)
  step 1: ('search', 'capital of Atlantis') -> No results found.
  Stopped: repeated action ('search', 'capital of Atlantis')
  result: None
```

Remembering the previous action and comparing is enough to catch the simplest kind of loop after one wasted step where the step limit took twenty. Keep the step limit as well: this check does not catch a model that alternates between two actions, or one that changes its query slightly each time.

</details>
