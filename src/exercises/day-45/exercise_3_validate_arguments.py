"""
Lesson 45, Exercise 3: Validate a tool request against its schema

A model's tool request is untrusted text until the application has checked it.
Write the check. The schema here is a little richer than the lesson's: an
argument can have a list of allowed values ("choices") or a maximum length.

The script runs as it is, but `validate` accepts everything, so only the three
valid requests are judged correctly.
"""

SCHEMAS = {
    "lookup": {"topic": {"type": str}},
    "calculator": {"a": {"type": (int, float)},
                   "op": {"type": str, "choices": ["+", "-", "*", "/"]},
                   "b": {"type": (int, float)}},
    "send_email": {"to": {"type": str}, "body": {"type": str, "max_length": 60}},
}


def validate(name, args):
    """Return None if the request is valid, otherwise a short error message."""
    # TODO 1: reject a tool name that is not in SCHEMAS.
    # TODO 2: reject the request if an argument in the schema is missing from args.
    # TODO 3: reject any argument in args that the schema does not list.
    # TODO 4: for every argument, look up its rule (schema[arg]) and reject if
    #           - the value is not an instance of rule["type"]
    #           - the rule has "choices" and the value is not one of them
    #           - the rule has "max_length" and the value is longer than that
    # Each rejection returns a message that says what is wrong, for example
    # "missing argument 'b'". The model will read it and can try again.
    return None   # placeholder: accepts everything


# (tool name, arguments, should it be accepted?)
REQUESTS = [
    ("lookup", {"topic": "permit"}, True),
    ("calculator", {"a": 6, "op": "*", "b": 40}, True),
    ("send_email", {"to": "leader@kestrel.example", "body": "Back by six."}, True),
    ("delete_files", {"path": "/"}, False),
    ("calculator", {"a": 6, "op": "*"}, False),
    ("lookup", {"topic": "permit", "language": "fr"}, False),
    ("calculator", {"a": "six", "op": "*", "b": 40}, False),
    ("calculator", {"a": 6, "op": "**", "b": 40}, False),
    ("send_email", {"to": "leader@kestrel.example", "body": "wind " * 30}, False),
]

correct = 0
for name, args, should_accept in REQUESTS:
    error = validate(name, args)
    accepted = error is None
    correct += accepted == should_accept
    verdict = "accepted" if accepted else f"rejected: {error}"
    mark = "ok   " if accepted == should_accept else "WRONG"
    print(f"{mark} {name:<12} {str(args)[:38]:<38} {verdict}")
print(f"\n{correct} of {len(REQUESTS)} requests judged correctly")
