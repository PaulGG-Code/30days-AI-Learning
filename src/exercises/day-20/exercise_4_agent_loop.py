"""
Day 20, Exercise 4: Write the agent loop

This builds on Exercise 3. The tools and `execute_tool_call` are done.
`fake_llm` is a SCRIPTED STAND-IN for a real LLM: it looks at the memory and
returns either a tool call or a final answer, like a real model would.

Your job: finish `run_agent` so that it repeats
    think (call fake_llm) -> act (execute the tool call) -> observe (store the result)
until the model returns an answer, or `max_steps` is reached.
"""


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
    """SCRIPTED STAND-IN FOR A REAL LLM.

    `memory` is a list of observations (tool results) so far.
    Returns {"tool": ..., "arguments": ...} or {"answer": ...}.
    """
    if goal == "loop forever":                       # a model that never finishes
        return {"tool": "word_count", "arguments": {"text": "still thinking"}}
    if len(memory) == 0:
        return {"tool": "convert_temperature", "arguments": {"celsius": 25}}
    if len(memory) == 1:
        sentence = f"It is {memory[0]} degrees Fahrenheit today"
        return {"tool": "word_count", "arguments": {"text": sentence}}
    return {"answer": f"25 C is {memory[0]} F, and my sentence about it has {memory[1]} words."}


def run_agent(goal, max_steps=5):
    memory = []
    # TODO: loop at most max_steps times. In each step:
    #   1. decision = fake_llm(goal, memory)
    #   2. if decision contains "answer": print it and return it
    #   3. otherwise run execute_tool_call(decision), print the step,
    #      and append the result to memory
    # TODO: if the loop ends without an answer, print "Stopped: step limit reached."
    #       and return None
    print("TODO: the agent loop is not written yet.")
    return None


print("Goal: describe 25 C")
run_agent("describe 25 C")
print("\nGoal: loop forever")
run_agent("loop forever", max_steps=3)
