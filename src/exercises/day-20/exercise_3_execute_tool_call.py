"""
Day 20, Exercise 3: Execute a tool call

With tool calling, the model does not run anything. It outputs a request like
    {"tool": "convert_temperature", "arguments": {"celsius": 20}}
and YOUR code runs the matching function and returns the result.

Your job:
  1. Write the tool `word_count(text)` and register it in TOOLS.
  2. Finish `execute_tool_call` so it runs the requested tool with the given
     arguments, and returns an error string (instead of crashing) when the
     tool does not exist.

The tool calls at the bottom are hand-written stand-ins for what a real LLM
would output. No model is used in this file.
"""


def convert_temperature(celsius):
    """Convert a temperature from Celsius to Fahrenheit."""
    return celsius * 9 / 5 + 32


# TODO 1: define word_count(text) that returns the number of words in text.


TOOLS = {
    "convert_temperature": convert_temperature,
    # TODO 1 (continued): register word_count here.
}


def execute_tool_call(call):
    """Run one tool call of the form {"tool": name, "arguments": {...}}."""
    # TODO 2: if call["tool"] is not in TOOLS, return f"Error: unknown tool '{name}'".
    # TODO 2: otherwise call the function with the arguments and return the result.
    # Hint: TOOLS[name](**arguments) passes a dict as keyword arguments.
    return "TODO: not implemented"


# Stand-ins for the output of a real LLM:
model_requests = [
    {"tool": "convert_temperature", "arguments": {"celsius": 20}},
    {"tool": "word_count", "arguments": {"text": "agents use tools to act"}},
    {"tool": "send_email", "arguments": {"to": "everyone"}},
]

for call in model_requests:
    print(call["tool"], "->", execute_tool_call(call))
