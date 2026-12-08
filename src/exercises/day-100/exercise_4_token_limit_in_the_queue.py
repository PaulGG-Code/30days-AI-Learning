"""
Lesson 100, Exercise 4: Add a token limit to the serving queue and measure who it helps

This is the lesson's serving loop with the model taken out. A request is two numbers:
how many tokens its prompt has, and how many tokens the model would write before its
stop token. Two requests are runaways: the model never writes a stop token for them.
Everything is counted in model calls and tokens, so no clock is needed.

As given, the only things that end a reply are the stop token and a full context.
Your job: add a token limit, and measure what it does for the other requests.
"""
import numpy as np

rng = np.random.default_rng(0)
CONTEXT = 200                                   # the longest sequence the model accepts
# (prompt tokens, reply tokens before the stop token); None means the stop token never comes
requests = [(int(rng.integers(7, 14)), int(rng.integers(5, 8))) for _ in range(16)]
requests[1], requests[2] = (9, None), (12, None)


def serve(requests, n_slots=2, max_tokens=None):
    """Each model call feeds one token per active request. Returns {id: (reply tokens, finished at call, why)}."""
    queue, slot, results, calls = list(enumerate(requests)), [None] * n_slots, {}, 0
    while queue or any(slot):
        for s in range(n_slots):                # a free slot takes the next waiting request
            if slot[s] is None and queue:
                rid, (prompt, natural) = queue.pop(0)
                slot[s] = [rid, prompt, natural, 0, 0]      # id, prompt length, natural reply length, fed, written
        calls += 1
        for s in range(n_slots):
            if slot[s] is None:
                continue
            state = slot[s]
            state[3] += 1                       # this call reads one token of this request
            if state[3] < state[1]:
                continue                        # still reading the prompt
            state[4] += 1                       # the call that reads the newest token writes the next one
            if state[2] is not None and state[4] == state[2]:
                why = "stop token"
            elif state[1] + state[4] >= CONTEXT:
                why = "context full"
            # TODO 1: a third way to end: the reply has reached max_tokens (when max_tokens is not None).
            #         Call it "token limit".
            else:
                continue
            results[state[0]], slot[s] = (state[4], calls, why), None
    return results, calls


def report(max_tokens):
    results, calls = serve(requests, max_tokens=max_tokens)
    normal = [i for i, (_, natural) in enumerate(requests) if natural is not None]
    written = sum(r[0] for r in results.values())
    wait = np.mean([results[i][1] for i in normal])
    cut = sum(results[i][2] != "stop token" for i in normal)
    print(f"{str(max_tokens):>10}  {calls:>11}  {written:>14}  {wait:>24.0f}  {cut:>20}")


print("max_tokens  model calls  tokens written  mean wait of the other 14  honest replies cut short")
report(None)

# TODO 2: before you run it, predict: the two runaways are 2 requests of 16. By how much will a limit of 8
#         change the mean wait of the OTHER 14 requests, and the total tokens written?
# TODO 3: call report() for limits 16, 8 and 4. Which limit would you ship, and what does 4 teach you?
print("TODO: the rows for limits of 16, 8 and 4 tokens")
