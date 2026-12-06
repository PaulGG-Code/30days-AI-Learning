These exercises practise choosing a multi-agent architecture, weighing its cost, and writing a coordinator that routes messages between agents.

## Exercise 1: Pick the architecture

For each system, say whether centralized, decentralized or hybrid coordination fits best, and why: (a) a customer-support product where one front-line agent hands questions to a billing agent or a technical agent; (b) a hundred delivery drones that must avoid each other and keep working when some lose radio contact; (c) a research assistant where a manager splits a report into chapters, and within each chapter a writer agent and a critic agent pass drafts back and forth until both are satisfied.

<details>
<summary>Show answer</summary>

(a) **Centralized.** One agent receives every question and decides who handles it. That gives a clear chain of command and makes it easy to trace what happened to any request. The weakness, a single point of failure, is acceptable at this size.

(b) **Decentralized.** If every drone depended on one controller, losing the link to it would stop the whole fleet, and one controller tracking a hundred drones would become a bottleneck. Drones that coordinate directly with their neighbours keep working when some drop out.

(c) **Hybrid.** The manager assigning chapters is centralized coordination. The writer and critic exchanging drafts directly, with no manager in between, is decentralized collaboration inside each sub-team.

</details>

## Exercise 2: Count the cost

A single agent solves a task with 6 LLM calls. A team proposes replacing it with a Planner, a Coder and a Tester under a coordinator. In their design, each round has the coordinator make 1 call to decide who works next, then the Coder makes 3 calls and the Tester makes 2. The Planner makes 2 calls once at the start. Tasks need 3 rounds on average. How many LLM calls does the multi-agent design make per task, how does that compare with the single agent, and what would have to be true for the change to be worth it?

<details>
<summary>Show answer</summary>

Per round: 1 + 3 + 2 = 6 calls. Three rounds: 18 calls. Plus the Planner's 2: **20 calls**, a little over three times the single agent's 6. Expect roughly three times the cost and, since these agents work one after another, three times the waiting.

It is worth it only if the team does something the single agent cannot: for example, a clearly higher success rate because the Tester catches errors the single agent ships, or a task too large for one agent's context. "It is a more sophisticated design" is not a reason. The lesson's advice applies: start with one agent and good tools, and add agents when there is a measured benefit.

</details>

## Exercise 3: Route messages through a coordinator

Open the "Run it" tab and pick `exercise_3_pipeline_coordinator.py` from the file list. Three scripted agents are provided: a Researcher, a Writer and a Reviewer. Complete `coordinator` so it sends the task to the Researcher, the Researcher's reply to the Writer and the Writer's reply to the Reviewer, using the `send` helper each time, and returns the summary and the verdict. You are done when six messages are printed and logged. The Reviewer will reject the summary; that is expected and is fixed in Exercise 4.

<details>
<summary>Show answer</summary>

```python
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
    facts = send("Researcher", task)
    summary = send("Writer", facts)
    verdict = send("Reviewer", summary)
    return summary, verdict


summary, verdict = coordinator("Research this topic: bees")
print("Final summary:", summary)
print("Verdict:", verdict)
print("Messages exchanged:", len(message_log))
```

Expected output:

```
[Coordinator -> Researcher] Research this topic: bees
[Researcher -> Coordinator] Bees pollinate about a third of the food crops we eat; A honey bee colony can hold tens of thousands of bees; Bees tell each other where flowers are by dancing

[Coordinator -> Writer] Bees pollinate about a third of the food crops we eat; A honey bee colony can hold tens of thousands of bees; Bees tell each other where flowers are by dancing
[Writer -> Coordinator] Summary: Bees pollinate about a third of the food crops we eat. A honey bee colony can hold tens of thousands of bees. Bees tell each other where flowers are by dancing.

[Coordinator -> Reviewer] Summary: Bees pollinate about a third of the food crops we eat. A honey bee colony can hold tens of thousands of bees. Bees tell each other where flowers are by dancing.
[Reviewer -> Coordinator] REJECTED: 32 words, the limit is 25

Final summary: Summary: Bees pollinate about a third of the food crops we eat. A honey bee colony can hold tens of thousands of bees. Bees tell each other where flowers are by dancing.
Verdict: REJECTED: 32 words, the limit is 25
Messages exchanged: 6
```

The coordinator is three lines: each agent's reply becomes the next agent's input. The agents never call each other, so the coordinator alone decides the order, and `message_log` holds a complete record of who said what. That record is what you would read to find out which agent caused a bad result.

</details>

## Exercise 4: Add a revision loop with a round limit

Open the "Run it" tab and pick `exercise_4_revision_loop.py`. It continues Exercise 3: the Writer now accepts a message starting with `KEEP n:` and then uses only the first n facts. Complete `coordinator` so that while the Reviewer rejects the summary, it asks the Writer for one fact fewer and sends the result back to the Reviewer, for at most `max_rounds` revision rounds. If the limit is reached without approval, return the verdict `ESCALATED TO HUMAN`. You are done when the run ends with `Verdict: APPROVED` after one revision round and 10 messages.

<details>
<summary>Show answer</summary>

```python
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

    rounds = 0
    while verdict != "APPROVED" and rounds < max_rounds:
        rounds += 1
        n_facts -= 1
        print(f"--- revision round {rounds}: asking for {n_facts} facts ---")
        summary = send("Writer", f"KEEP {n_facts}: {facts}")
        verdict = send("Reviewer", summary)

    if verdict != "APPROVED":
        return summary, "ESCALATED TO HUMAN"
    return summary, verdict


summary, verdict = coordinator("Research this topic: bees")
print("Final summary:", summary)
print("Verdict:", verdict)
print("Messages exchanged:", len(message_log))
```

Expected output:

```
[Coordinator -> Researcher] Research this topic: bees
[Researcher -> Coordinator] Bees pollinate about a third of the food crops we eat; A honey bee colony can hold tens of thousands of bees; Bees tell each other where flowers are by dancing

[Coordinator -> Writer] Bees pollinate about a third of the food crops we eat; A honey bee colony can hold tens of thousands of bees; Bees tell each other where flowers are by dancing
[Writer -> Coordinator] Summary: Bees pollinate about a third of the food crops we eat. A honey bee colony can hold tens of thousands of bees. Bees tell each other where flowers are by dancing.

[Coordinator -> Reviewer] Summary: Bees pollinate about a third of the food crops we eat. A honey bee colony can hold tens of thousands of bees. Bees tell each other where flowers are by dancing.
[Reviewer -> Coordinator] REJECTED: 32 words, the limit is 25

--- revision round 1: asking for 2 facts ---
[Coordinator -> Writer] KEEP 2: Bees pollinate about a third of the food crops we eat; A honey bee colony can hold tens of thousands of bees; Bees tell each other where flowers are by dancing
[Writer -> Coordinator] Summary: Bees pollinate about a third of the food crops we eat. A honey bee colony can hold tens of thousands of bees.

[Coordinator -> Reviewer] Summary: Bees pollinate about a third of the food crops we eat. A honey bee colony can hold tens of thousands of bees.
[Reviewer -> Coordinator] APPROVED

Final summary: Summary: Bees pollinate about a third of the food crops we eat. A honey bee colony can hold tens of thousands of bees.
Verdict: APPROVED
Messages exchanged: 10
```

The coordinator turns the Reviewer's verdict into a new request for the Writer, which is how feedback travels in a centralized system. The `rounds < max_rounds` condition is the important part: without it, a Writer that can never satisfy the Reviewer would keep the two agents exchanging messages forever. To see the limit work, change the Reviewer's limit from 25 to 5 words and run again: the verdict becomes `ESCALATED TO HUMAN`.

</details>
