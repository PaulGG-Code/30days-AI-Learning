"""
Day 21 Example: The ReAct loop, made visible with a scripted model

ReAct = Thought -> Action -> Observation, repeated until the model says finish.

A real ReAct agent sends the growing transcript to an LLM at every step and
the LLM writes the next "Thought: ... / Action: ..." lines. No LLM can run in
the browser, so here the model is a SCRIPTED STAND-IN: `ScriptedModel` simply
replays lines we wrote in advance. The loop around it is the real thing:
it parses the model's text, runs the tool, feeds the observation back,
and enforces a step limit.
"""

import re

# --- Tools ------------------------------------------------------------------
FACTS = {
    "population of tokyo": "About 14 million people live in Tokyo.",
    "population of osaka": "About 2.7 million people live in Osaka.",
}


def search(query):
    """A pretend search engine: looks the query up in a small dictionary."""
    return FACTS.get(query.lower(), "No results found.")


def calculator(expression):
    """Evaluate simple arithmetic such as '14 - 2.7'. Only digits and + - * / . ( )."""
    if not re.fullmatch(r"[\d\s+\-*/.()]+", expression):
        return "Error: invalid expression."
    return str(round(eval(expression), 2))


TOOLS = {"search": search, "calculator": calculator}


# --- The stand-in for the LLM ----------------------------------------------
class ScriptedModel:
    """SCRIPTED STAND-IN FOR A REAL LLM: returns pre-written replies in order.

    A real model would read `transcript` and decide what to write next.
    This one ignores it, which is exactly why it is only a demo.
    """

    def __init__(self, replies):
        self.replies = list(replies)

    def __call__(self, transcript):
        # When the script runs out, keep repeating the last reply (a "stuck" model).
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


# --- The ReAct loop ---------------------------------------------------------
def react_agent(question, model, max_steps=6):
    transcript = f"Question: {question}"   # everything so far; this is the agent's memory
    print(transcript)

    for step in range(1, max_steps + 1):
        reply = model(transcript)          # 1. the model writes a Thought and an Action
        print(f"\n[step {step}]\n{reply}")
        transcript += "\n" + reply

        # 2. our code parses the Action line: Action: tool_name("argument")
        match = re.search(r'Action:\s*(\w+)\("(.*)"\)', reply)
        if not match:
            observation = "Error: could not parse an action. Use Action: tool(\"input\")."
        else:
            tool_name, argument = match.groups()
            if tool_name == "finish":      # 3. the special action that ends the loop
                print(f"\nFinal answer: {argument}")
                return argument
            if tool_name not in TOOLS:
                observation = f"Error: unknown tool '{tool_name}'."
            else:
                observation = TOOLS[tool_name](argument)   # 4. run the tool

        # 5. the observation goes back into the transcript for the next step
        print(f"Observation: {observation}")
        transcript += f"\nObservation: {observation}"

    print(f"\nStopped after {max_steps} steps without a final answer.")
    return None


# --- Run 1: a well-behaved script, including one mistake it recovers from ---
print("=" * 30, "RUN 1", "=" * 30)
good_script = [
    'Thought: I need both populations. I will start with Tokyo.\n'
    'Action: search("population of Tokyo")',
    'Thought: Now Osaka.\n'
    'Action: lookup("population of Osaka")',          # wrong tool name on purpose
    'Thought: There is no lookup tool. I should use search.\n'
    'Action: search("population of Osaka")',
    'Thought: I have 14 and 2.7 (millions). Subtract to get the difference.\n'
    'Action: calculator("14 - 2.7")',
    'Thought: The difference is 11.3 million. I can answer.\n'
    'Action: finish("Tokyo has about 11.3 million more people than Osaka.")',
]
react_agent("How many more people live in Tokyo than in Osaka?", ScriptedModel(good_script))

# --- Run 2: a stuck model. Only the step limit saves us --------------------
print("\n" + "=" * 30, "RUN 2", "=" * 30)
stuck_script = ['Thought: I should search for it.\nAction: search("population of Atlantis")']
react_agent("How many people live in Atlantis?", ScriptedModel(stuck_script), max_steps=3)
