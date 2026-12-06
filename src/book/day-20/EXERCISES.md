These exercises practise recognising the parts of an agent and writing the code that sits around the model: executing tool calls and running the agent loop.

## Exercise 1: Name the parts

A travel assistant is asked: "Book me the cheapest direct flight from Lisbon to Rome next Friday." It searches a flight API, notes the three cheapest results, checks the user's saved passport details, books the flight through a booking API and reports the confirmation number. For this assistant, say what plays the role of each of the four components from the lesson: the reasoning engine, memory (short-term and long-term), tools, and the planning and execution loop.

<details>
<summary>Show answer</summary>

- **Reasoning engine:** the LLM. It interprets the request, decides that it must search before booking, and picks the cheapest direct flight from the results.
- **Short-term memory:** the context for this task: the request, the search results and the three options it noted. **Long-term memory:** the saved passport details, which were stored before this conversation and retrieved when needed.
- **Tools:** the flight search API and the booking API. They are what lets the assistant act rather than only describe what to do.
- **Loop:** observe the request, think (search first), act (call the search API), observe the results, think (choose one), act (book), observe the confirmation, then finish. No single LLM call could do this, because each step depends on the result of the one before.

</details>

## Exercise 2: Who runs the tool?

During a conversation a model outputs this and nothing else:

```
{"tool": "delete_file", "arguments": {"path": "report_final.docx"}}
```

Explain (a) whether the file has been deleted at this moment, (b) what has to happen next for it to be deleted, and (c) why this arrangement is useful for safety.

<details>
<summary>Show answer</summary>

(a) No. The model has only produced text that asks for the tool. A model cannot touch files; generating text is all it does.

(b) The application around the model must read the request, find a function named `delete_file`, and call it with that path. The result (success or an error) is then sent back to the model as an observation.

(c) Because ordinary code sits between the request and the action, the developer has a checkpoint. The code can refuse tools that are not on its list, validate the arguments (is this path inside the allowed folder?), or pause and ask a human to confirm before anything irreversible happens. The model proposes; the program decides.

</details>

## Exercise 3: Execute a tool call

Open the "Run it" tab and pick `exercise_3_execute_tool_call.py` from the file list. Write a `word_count(text)` tool and add it to `TOOLS`, then complete `execute_tool_call` so it runs the requested tool with its arguments and returns an error string for a tool that does not exist. The three tool calls at the bottom are stand-ins for what a model would output. You are done when the first prints `68.0`, the second `5`, and the third an error message rather than a crash.

<details>
<summary>Show answer</summary>

```python
def convert_temperature(celsius):
    """Convert a temperature from Celsius to Fahrenheit."""
    return celsius * 9 / 5 + 32


def word_count(text):
    """Count the words in a piece of text."""
    return len(text.split())


TOOLS = {
    "convert_temperature": convert_temperature,
    "word_count": word_count,
}


def execute_tool_call(call):
    """Run one tool call of the form {"tool": name, "arguments": {...}}."""
    name = call["tool"]
    if name not in TOOLS:
        return f"Error: unknown tool '{name}'"
    return TOOLS[name](**call["arguments"])


# Stand-ins for the output of a real LLM:
model_requests = [
    {"tool": "convert_temperature", "arguments": {"celsius": 20}},
    {"tool": "word_count", "arguments": {"text": "agents use tools to act"}},
    {"tool": "send_email", "arguments": {"to": "everyone"}},
]

for call in model_requests:
    print(call["tool"], "->", execute_tool_call(call))
```

Expected output:

```
convert_temperature -> 68.0
word_count -> 5
send_email -> Error: unknown tool 'send_email'
```

`TOOLS` maps each tool name to a Python function, and `**call["arguments"]` unpacks the argument dictionary into keyword arguments. The unknown-tool check matters: models do sometimes ask for tools that do not exist, and returning the error as text lets the model read it and try something else, where a crash would end the run.

</details>

## Exercise 4: Write the agent loop

Open the "Run it" tab and pick `exercise_4_agent_loop.py`. It contains the finished tools from Exercise 3 and `fake_llm`, a scripted stand-in for a model. Complete `run_agent` so it repeatedly asks `fake_llm` for a decision, executes tool calls and stores each result in `memory`, stops when the decision contains an answer, and gives up after `max_steps`. You are done when the first goal ends with an answer at step 3 and the second goal stops at the step limit.

<details>
<summary>Show answer</summary>

```python
def convert_temperature(celsius):
    return celsius * 9 / 5 + 32


def word_count(text):
    return len(text.split())


TOOLS = {"convert_temperature": convert_temperature, "word_count": word_count}


def execute_tool_call(call):
    name = call["tool"]
    if name not in TOOLS:
        return f"Error: unknown tool '{name}'"
    return TOOLS[name](**call["arguments"])


def fake_llm(goal, memory):
    """SCRIPTED STAND-IN FOR A REAL LLM."""
    if goal == "loop forever":
        return {"tool": "word_count", "arguments": {"text": "still thinking"}}
    if len(memory) == 0:
        return {"tool": "convert_temperature", "arguments": {"celsius": 25}}
    if len(memory) == 1:
        sentence = f"It is {memory[0]} degrees Fahrenheit today"
        return {"tool": "word_count", "arguments": {"text": sentence}}
    return {"answer": f"25 C is {memory[0]} F, and my sentence about it has {memory[1]} words."}


def run_agent(goal, max_steps=5):
    memory = []
    for step in range(1, max_steps + 1):
        decision = fake_llm(goal, memory)            # think
        if "answer" in decision:
            print(f"  Step {step}: answer -> {decision['answer']}")
            return decision["answer"]
        result = execute_tool_call(decision)         # act
        print(f"  Step {step}: {decision['tool']}({decision['arguments']}) -> {result}")
        memory.append(result)                        # observe
    print("  Stopped: step limit reached.")
    return None


print("Goal: describe 25 C")
run_agent("describe 25 C")
print("\nGoal: loop forever")
run_agent("loop forever", max_steps=3)
```

Expected output:

```
Goal: describe 25 C
  Step 1: convert_temperature({'celsius': 25}) -> 77.0
  Step 2: word_count({'text': 'It is 77.0 degrees Fahrenheit today'}) -> 6
  Step 3: answer -> 25 C is 77.0 F, and my sentence about it has 6 words.

Goal: loop forever
  Step 1: word_count({'text': 'still thinking'}) -> 2
  Step 2: word_count({'text': 'still thinking'}) -> 2
  Step 3: word_count({'text': 'still thinking'}) -> 2
  Stopped: step limit reached.
```

Each pass through the loop is one think, act, observe cycle. The second tool call depends on the result of the first (the sentence contains `77.0`), which is only possible because results are stored in `memory` and shown to the model on the next step. The second run shows why the step limit exists: a model that never produces an answer would otherwise run forever.

</details>
