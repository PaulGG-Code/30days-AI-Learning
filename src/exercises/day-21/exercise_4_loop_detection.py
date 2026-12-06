"""
Day 21, Exercise 4: Stop an agent that repeats itself

This builds on Exercise 3 (parse_action is filled in for you here).
The ReAct loop below works, but its only protection against a stuck model is
the step limit. With max_steps=20, a stuck model wastes 20 model calls.

Your job: add LOOP DETECTION to `react_agent`. If the model asks for exactly
the same action (same tool and same argument) as in the previous step, stop
immediately, print "  Stopped: repeated action <action>" and return None.

`ScriptedModel` is a SCRIPTED STAND-IN for a real LLM: it replays replies we
wrote in advance.
"""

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
    # TODO 1: create a variable that remembers the previous action (start with None).
    for step in range(1, max_steps + 1):
        reply = model(transcript)
        transcript += "\n" + reply
        action = parse_action(reply)
        if action is None:
            observation = "Error: could not parse an action."
        else:
            # TODO 2: if `action` equals the previous action, print
            #         f"  Stopped: repeated action {action}" and return None.
            # TODO 3: otherwise remember `action` as the previous action.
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
