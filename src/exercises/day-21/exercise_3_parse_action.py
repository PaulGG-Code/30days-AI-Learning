"""
Day 21, Exercise 3: Parse the Action line of a ReAct step

In ReAct the model writes plain text such as

    Thought: I need the population first.
    Action: search("population of Tokyo")

and the agent code must turn the Action line into (tool name, argument).
If the model writes something that does not follow the format, the parser
must notice instead of crashing.

Your job: finish `parse_action`. Right now it always returns None.
The replies below are hand-written stand-ins for the output of a real LLM.
"""

import re


def parse_action(reply):
    """Return (tool_name, argument) from a reply, or None if there is no valid Action."""
    # TODO: find a line of the form   Action: tool_name("argument")
    # and return the tuple (tool_name, argument).
    # Hint: re.search(r'Action:\s*(\w+)\("(.*)"\)', reply) returns a match object
    # (or None). match.groups() gives the two captured pieces.
    return None


replies = [
    'Thought: I need the population first.\nAction: search("population of Tokyo")',
    'Thought: Now multiply.\nAction: calculator("14 * 2")',
    'Thought: I am done.\nAction: finish("About 28 million.")',
    'Thought: I will just search for it somehow.',
    'Thought: Use the tool.\nAction: search population of Tokyo',
]

for reply in replies:
    print(repr(reply.splitlines()[-1]), "->", parse_action(reply))
