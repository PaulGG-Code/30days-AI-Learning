"""
Day 20 Example: An agent loop with two tools (runs in the browser)

An agent is a loop:  observe -> think -> act -> observe -> ...
The "think" step is normally a call to a real LLM. No LLM can run here,
so this script uses a SCRIPTED STAND-IN: `fake_llm` below is a handful of
if-rules that returns the same kind of output a real model returns when it
uses tool calling:

    {"tool": "calculator", "arguments": {...}}   -> "please run this tool for me"
    {"answer": "..."}                            -> "I am done, here is the answer"

Everything else (the tools, the loop, the memory, the step limit) is exactly
what a real agent has. Swap `fake_llm` for a real model and it still works.
"""

import re

# --- Tools: ordinary Python functions the agent is allowed to call ----------
POPULATION = {"paris": 2_100_000, "tokyo": 14_000_000, "cairo": 10_000_000}


def lookup(city):
    """Look up the approximate population of a city."""
    value = POPULATION.get(city.lower())
    return str(value) if value is not None else f"No data for '{city}'"


def calculator(a, op, b):
    """Do one arithmetic operation on two numbers."""
    results = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else float("nan")}
    return str(results[op])


TOOLS = {"lookup": lookup, "calculator": calculator}


# --- The stand-in for the LLM ----------------------------------------------
def fake_llm(goal, memory):
    """SCRIPTED STAND-IN FOR A REAL LLM. Decides the next step from simple rules.

    A real model would read the goal, the tool descriptions and the memory,
    and produce one of these same two shapes of output.
    """
    text = goal.lower()
    city = next((c for c in POPULATION if c in text), None)
    looked_up = [m for m in memory if m["tool"] == "lookup"]
    calculated = [m for m in memory if m["tool"] == "calculator"]
    multiplier = re.search(r"(\d+) times", text)

    # Rule 1: the goal mentions a city we have not looked up yet -> look it up.
    if city and not looked_up:
        return {"tool": "lookup", "arguments": {"city": city}}

    # Rule 2: the goal asks for "N times" the number and we have it -> calculate.
    if multiplier and looked_up and not calculated:
        population = int(looked_up[0]["observation"])
        return {"tool": "calculator",
                "arguments": {"a": population, "op": "*", "b": int(multiplier.group(1))}}

    # Rule 3: nothing left to do -> write the final answer from memory.
    if calculated:
        return {"answer": f"{city.title()} has about {int(looked_up[0]['observation']):,} "
                          f"people; {multiplier.group(1)} times that is "
                          f"{int(calculated[0]['observation']):,}."}
    if looked_up:
        return {"answer": f"{city.title()} has about {int(looked_up[0]['observation']):,} people."}
    return {"answer": "I don't have a tool that can help with that."}


# --- The agent loop ---------------------------------------------------------
def run_agent(goal, max_steps=5):
    print(f"Goal: {goal}")
    memory = []  # short-term memory: every tool call and what came back

    for step in range(1, max_steps + 1):       # the step limit stops runaway loops
        decision = fake_llm(goal, memory)       # THINK (a real LLM call goes here)

        if "answer" in decision:                # the "model" says it is finished
            print(f"  Step {step}: final answer -> {decision['answer']}\n")
            return decision["answer"]

        tool_name, args = decision["tool"], decision["arguments"]
        observation = TOOLS[tool_name](**args)  # ACT: our code runs the tool
        print(f"  Step {step}: call {tool_name}({args}) -> observation: {observation}")
        memory.append({"tool": tool_name, "arguments": args,
                       "observation": observation})  # OBSERVE: remember the result

    print("  Stopped: step limit reached without an answer.\n")
    return None


run_agent("What is the population of Tokyo?")
run_agent("What is 3 times the population of Paris?")
run_agent("Write me a poem about the sea.")
