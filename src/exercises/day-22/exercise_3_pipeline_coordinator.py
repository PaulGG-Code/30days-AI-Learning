"""
Day 22, Exercise 3: A coordinator that runs a pipeline of agents

Three agents each do one job: the Researcher collects facts, the Writer turns
them into a summary, the Reviewer approves or rejects the summary.
They do not talk to each other. A coordinator passes messages between them
(centralized coordination).

Each agent is a SCRIPTED STAND-IN for an LLM: a plain Python function.

Your job: finish `coordinator` so that it
  1. sends the task to the Researcher,
  2. sends the Researcher's reply to the Writer,
  3. sends the Writer's reply to the Reviewer,
  4. returns (summary, verdict).
Use the `send` helper for every message so that each one is printed and logged.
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
    """Turns a list of facts separated by ';' into one summary sentence."""
    facts = [fact.strip() for fact in message.split(";")]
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


def coordinator(task):
    # TODO: call send() three times, passing each reply on to the next agent,
    #       then return (summary, verdict).
    return "TODO: no summary yet", "TODO: no verdict yet"


summary, verdict = coordinator("Research this topic: bees")
print("Final summary:", summary)
print("Verdict:", verdict)
print("Messages exchanged:", len(message_log))
