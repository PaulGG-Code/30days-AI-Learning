"""
Day 22, Exercise 4: Add a revision loop with a round limit

This builds on Exercise 3. In that pipeline the Reviewer rejected the summary
and nothing happened next. Now the coordinator should send the work back.

The Writer has learned one new trick: if its message starts with "KEEP n:",
it writes the summary from only the first n facts.

Your job: finish `coordinator` so that, while the Reviewer rejects the summary,
it asks the Writer for a shorter one (one fact fewer each round), for at most
`max_rounds` revision rounds. If the limit is reached without approval, the
verdict becomes "ESCALATED TO HUMAN".

All agents are SCRIPTED STAND-INS for LLMs.
"""

FACTS = {
    "bees": ["Bees pollinate about a third of the food crops we eat",
             "A honey bee colony can hold tens of thousands of bees",
             "Bees tell each other where flowers are by dancing"],
}


# --- The agents: SCRIPTED STAND-INS for LLMs with different system prompts ---
def researcher_agent(message):
    """Returns facts about the topic named in the message."""
    topic = message.lower().split()[-1]
    return "; ".join(FACTS.get(topic, ["No facts found"]))


def writer_agent(message):
    """Turns facts separated by ';' into a summary.

    If the message starts with "KEEP n:", it uses only the first n facts.
    """
    keep = None
    if message.startswith("KEEP "):
        header, message = message.split(":", 1)
        keep = int(header.split()[1])
    facts = [fact.strip() for fact in message.split(";")][:keep]
    return "Summary: " + ". ".join(facts) + "."


def reviewer_agent(message):
    """Approves summaries of at most 25 words."""
    n_words = len(message.split())
    return "APPROVED" if n_words <= 25 else f"REJECTED: {n_words} words, the limit is 25"


AGENTS = {"Researcher": researcher_agent, "Writer": writer_agent, "Reviewer": reviewer_agent}
message_log = []


def send(receiver, content):
    """Send one message from the coordinator to an agent and return the reply."""
    reply = AGENTS[receiver](content)
    message_log.append(("Coordinator", receiver, content))
    message_log.append((receiver, "Coordinator", reply))
    print(f"[Coordinator -> {receiver}] {content}")
    print(f"[{receiver} -> Coordinator] {reply}\n")
    return reply


def coordinator(task, max_rounds=3):
    facts = send("Researcher", task)
    n_facts = len(facts.split(";"))
    summary = send("Writer", facts)
    verdict = send("Reviewer", summary)
    # TODO: while the verdict is not "APPROVED" and fewer than max_rounds
    #       revision rounds have been used:
    #         - reduce n_facts by 1
    #         - ask the Writer again with the message f"KEEP {n_facts}: {facts}"
    #         - send the new summary to the Reviewer
    # TODO: if the summary is still rejected after max_rounds revisions,
    #       return (summary, "ESCALATED TO HUMAN") instead of the verdict.
    return summary, verdict


summary, verdict = coordinator("Research this topic: bees")
print("Final summary:", summary)
print("Verdict:", verdict)
print("Messages exchanged:", len(message_log))
