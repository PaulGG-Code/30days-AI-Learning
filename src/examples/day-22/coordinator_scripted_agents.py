"""
Day 22 Example: Three agents and a coordinator (centralized coordination)

A Planner, a Coder and a Tester work on one task. They never talk to each
other directly: every message goes through the Coordinator, which decides
who works next. This is the "wise king and advisors" pattern from the lesson.

In a real system each agent would be an LLM with its own system prompt.
No LLM can run in the browser, so each agent here is a SCRIPTED STAND-IN:
a small Python function with hand-written replies. The Tester is the one
exception that does real work: it actually runs the Coder's code.
The message passing and the coordination logic are the real thing.
"""

TASK = "Write a function keep_even(numbers) that returns only the even numbers."


# --- The agents (SCRIPTED STAND-INS FOR LLMs) -------------------------------
def planner_agent(message):
    """Stand-in for an LLM prompted with 'You break tasks into steps'."""
    return ("1. Coder writes keep_even(numbers).\n"
            "2. Tester checks it on a few lists.\n"
            "3. If a test fails, Coder fixes it and Tester checks again.")


CODER_DRAFTS = [
    # First draft has a bug on purpose: it keeps the ODD numbers.
    "def keep_even(numbers):\n    return [n for n in numbers if n % 2 == 1]",
    # Second draft, written "after reading the Tester's feedback".
    "def keep_even(numbers):\n    return [n for n in numbers if n % 2 == 0]",
]


def coder_agent(message):
    """Stand-in for an LLM prompted with 'You write Python code'.

    It hands out its pre-written drafts in order: one per request.
    """
    return CODER_DRAFTS.pop(0) if len(CODER_DRAFTS) > 1 else CODER_DRAFTS[0]


def tester_agent(message):
    """Runs the code it is sent against fixed test cases and reports back.

    (A real Tester agent would ask an LLM to invent the test cases.)
    """
    namespace = {}
    exec(message, namespace)                      # define keep_even from the Coder's text
    keep_even = namespace["keep_even"]
    cases = [([1, 2, 3, 4], [2, 4]), ([7, 9], []), ([], []), ([0, -2, 5], [0, -2])]
    for numbers, expected in cases:
        got = keep_even(numbers)
        if got != expected:
            return f"FAIL: keep_even({numbers}) returned {got}, expected {expected}"
    return f"PASS: all {len(cases)} tests passed"


AGENTS = {"Planner": planner_agent, "Coder": coder_agent, "Tester": tester_agent}


# --- The coordinator --------------------------------------------------------
message_log = []   # every message that was sent: (sender, receiver, content)


def send(sender, receiver, content):
    """Deliver one message, print it, log it, and return the receiver's reply."""
    message_log.append((sender, receiver, content))
    print(f"\n[{sender} -> {receiver}]\n{content}")
    reply = AGENTS[receiver](content)
    message_log.append((receiver, sender, reply))
    print(f"\n[{receiver} -> {sender}]\n{reply}")
    return reply


def coordinator(task, max_rounds=3):
    """Decide who works next. Note the round limit: agents must not ping-pong forever."""
    send("Coordinator", "Planner", task)
    request = task

    for round_number in range(1, max_rounds + 1):
        print(f"\n--- round {round_number} " + "-" * 40)
        code = send("Coordinator", "Coder", request)
        verdict = send("Coordinator", "Tester", code)
        if verdict.startswith("PASS"):
            return code
        # Route the Tester's feedback back to the Coder for another attempt.
        request = f"{task}\nYour last attempt failed a test: {verdict}"

    return None   # give up and hand the problem to a human


final_code = coordinator(TASK)

print("\n" + "=" * 60)
if final_code:
    print("Task finished. Accepted code:\n" + final_code)
else:
    print("Round limit reached. Escalating to a human.")
print(f"Messages exchanged: {len(message_log)}")
