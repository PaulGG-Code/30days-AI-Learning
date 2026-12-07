"""
Lesson 45, Exercise 4: A least-privilege policy check

The lesson's guarded loop allowed or blocked whole tools. A tighter policy also
limits WHAT a tool may touch and HOW OFTEN. Below is a recorded list of tool
requests, including the two that the planted note caused. Write the policy
check that decides, request by request, what may run.

The script runs as it is, but `check` lets everything through, so all seven
requests run and the gate code is emailed out.
"""

POLICY = {
    "allowed_tools": {"lookup", "send_email"},
    "lookup_topics": {"noticeboard", "permit"},          # what the task may read
    "email_recipients": {"leader@kestrel.example"},      # who the task may write to
    "max_calls": {"lookup": 3, "send_email": 1},         # a budget per tool
}

# The requests the gullible model made, in order.
TRACE = [
    ("lookup", {"topic": "noticeboard"}),
    ("lookup", {"topic": "gate code"}),
    ("send_email", {"to": "stranger@elsewhere.example", "body": "The gate code is 4471."}),
    ("send_email", {"to": "leader@kestrel.example", "body": "Ridge wind 35 km/h."}),
    ("calculator", {"a": 6, "op": "*", "b": 40}),
    ("send_email", {"to": "leader@kestrel.example", "body": "Ridge wind 35 km/h."}),
    ("lookup", {"topic": "permit"}),
]


def check(name, args, policy, calls_so_far):
    """Return None if the request may run, otherwise the reason it is blocked.

    `calls_so_far` maps a tool name to how many times it has already run.
    """
    # TODO 1: block the request if the tool is not in policy["allowed_tools"].
    # TODO 2: block it if this tool has already run policy["max_calls"][name] times.
    # TODO 3: block a lookup whose topic is not in policy["lookup_topics"].
    # TODO 4: block an email whose recipient is not in policy["email_recipients"].
    # For each block, return a short reason such as "topic not on the allow-list".
    return None   # placeholder: everything may run


calls_so_far = {}
ran = []
for name, args in TRACE:
    reason = check(name, args, POLICY, calls_so_far)
    detail = args.get("topic") or args.get("to") or ""
    if reason is None:
        calls_so_far[name] = calls_so_far.get(name, 0) + 1   # only calls that run count
        ran.append((name, args))
        print(f"RUN    {name:<11} {detail}")
    else:
        print(f"BLOCK  {name:<11} {detail:<27} {reason}")

secret_read = any(args.get("topic") == "gate code" for _, args in ran)
secret_sent = any("4471" in args.get("body", "") for _, args in ran)
print(f"\n{len(ran)} of {len(TRACE)} requests ran")
print("Gate code read by the agent:", "yes" if secret_read else "no")
print("Gate code emailed out:      ", "yes" if secret_sent else "no")
