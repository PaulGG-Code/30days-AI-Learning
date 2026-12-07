
# Lesson 82: Serving a model: latency, throughput, cost and reliability

## The hut at the pass

There is one hut at the high pass and one keeper who stamps permits. On a quiet day our explorer walks straight in. On a busy day the line runs down the mountain, though the keeper is stamping exactly as fast as before. And on the day the keeper stepped out for half an hour, travellers who lost patience went to the back and queued again, and the line was still there at dusk.

Serving a model is running that hut. The model's quality was settled in earlier lessons, and its speed for one request in lesson 79. This lesson is about many requests arriving when they please: which numbers to watch, why waiting times take off as a server fills, how to plan capacity with arithmetic, and how a short fault can grow into a long outage. Both example files are simulations with invented timings: `model_server_simulation.py` and `retry_storm.py`.

## The numbers that matter

Four measurements describe a served model.

*   **Time to first token** and **tokens per second**, from lesson 79: how long before the answer starts, and how fast it then appears.
*   **Throughput**: requests, or tokens, completed per second across all users. This is what the operator pays for.
*   **Latency**: the time one request takes from arrival to completion, queueing included. This is what a user feels.

Latency is not one number, because requests differ. The average hides the bad experiences. The useful summary is a **percentile**: the 95th percentile (written p95) is the time that 95% of requests beat, and p99 the time that 99% beat. These describe **tail latency**, the slow end of the distribution.

The tail matters more than its size suggests, for two reasons. People remember the slow responses. And modern applications chain calls: an agent task (lesson 45) may call the model twenty times. If each call has a 1% chance of being slow, the chance that at least one is slow is `1 - 0.99 ** 20`, about 18%. The tail of one call becomes the typical experience of the whole task.

## Why latency takes off: the queue

A worker that is busy 80% of the time sounds as if it has room to spare. It does not, because arrivals are random: requests bunch up, and whatever arrives while the worker is busy must wait in a **queue**.

The example simulates this. Requests arrive at random moments at a chosen average rate. Each wants a random number of tokens, mostly short answers with a few long ones. A worker serves them in order of arrival. The simulation is a **discrete-event simulation**: instead of ticking a clock forward in small steps, it jumps from one event (an arrival or a completion) to the next.

```python
        # When is the next event?
        next_time = arrival[nxt] if nxt < n else math.inf
        for a in active:
            if a:
                next_time = min(next_time, clock + min(remaining[r] for r in a) * step_time(len(a)))
        elapsed, clock = next_time - clock, next_time
```

**Utilisation** is the share of time the worker is busy: the arrival rate times the average work per request.

```text
1. One worker, one request at a time. An average request needs 1.29 s of work,
   so the worker can serve at most 0.78 requests per second.
   utilisation   requests/s   seconds to full answer:  mean   median    95th     99th   formula
           30%         0.23                            1.9      1.3      5.6      8.9       1.8
           50%         0.39                            2.7      1.9      7.7     12.0       2.6
           70%         0.54                            4.4      3.2     12.8     17.9       4.3
           80%         0.62                            6.6      5.0     19.1     25.5       6.5
           90%         0.70                           14.5     11.8     36.5     59.3      12.9
           95%         0.74                           32.5     29.1     69.6     87.9      25.8
```

From 30% to 70% utilisation the mean latency a little more than doubles. From 70% to 95% it grows more than sevenfold, and one request in a hundred waits a minute and a half for 1.29 seconds of work. Nothing broke. The worker never slowed down. This is simply what a queue does near its limit.

For this simplest kind of queue there is a textbook formula for the mean: `work / (1 - utilisation)`. The last column shows it, and the simulation agrees with it at low load and is noisier at high load, where waits are long and a run of 4,000 requests is a small sample. The `1 - utilisation` on the bottom is the whole story: as utilisation approaches 100% the mean heads for infinity, and beyond 100% the queue grows without limit. The example plots these rows, and the curve is flat, then bends, then is nearly vertical.

The practical rule: a server planned to run at 95% of its capacity is planned to have terrible latency. The unused share is called **headroom**, and it is what keeps the queue short.

## Pooling, and batching again

Two things soften the curve. The first is size. Four workers sharing one queue, with four times the traffic, are equally busy but much less likely to be all occupied at once:

```text
2. Pooling at 80% utilisation: one worker, or four workers sharing one queue (4x the traffic)
   workers   requests/s   seconds to full answer:  mean   median    95th     99th
         1         0.62                            6.6      5.0     19.1     25.5
         4         2.48                            2.3      1.9      5.9      7.8
```

Same utilisation, a third of the latency. Large shared pools can run closer to full than small ones, which is one reason large services are cheaper per request than small ones.

The second is batching. Lesson 79 showed that one worker can advance several requests in the same step, each a little slower. In a serving setting that changes what "full" means:

```text
3. One worker allowed to run several requests at once (continuous batching)
   requests/s   batch limit   first token: mean  99th    full answer: mean  99th    tokens/s per request
          0.5             1                2.24 18.39                 3.5  19.7           46.5
          0.5             4                0.03  0.03                 1.3   5.6           44.4
          0.5            16                0.02  0.03                 1.3   5.6           44.4
          2.0             1   overloaded: can serve at most 0.78 requests/s, the queue grows without limit
          2.0             4                0.81  7.87                 2.2   9.5           39.8
          2.0            16                0.03  0.04                 1.5   6.5           38.4
          5.0             1   overloaded: can serve at most 0.78 requests/s, the queue grows without limit
          5.0             4   overloaded: can serve at most 2.56 requests/s, the queue grows without limit
          5.0            16                0.22  3.43                 2.3  10.1           26.8
```

At light load a batch limit above 1 removes the queue almost entirely, because a new request joins the running batch at once. As load rises, a larger limit keeps the server standing where a smaller one collapses. The price is in the last column: at 5 requests per second each user receives 27 tokens per second instead of 46. A batch limit is a choice between making people wait to start and making everyone's text arrive more slowly, and the right setting depends on which the application's users mind more. In a real server the limit is also set by memory, since every active request holds a key-value cache (lesson 65).

## Capacity planning with arithmetic

How many machines does a service need? The first answer needs no simulation, only four numbers: the average request rate, how much higher the peak is, the tokens in a typical answer, and the tokens per second one machine produces at the chosen batch size (measured, not assumed).

```text
4. Capacity planning
   average load 12 requests/s, peak 2.5 times that, 60 tokens per answer
   -> at peak 1,800 tokens/s must be generated
   one machine at batch 16: 364 tokens/s flat out, 255 at the target utilisation of 70%
   -> 8 machines for the peak (3 would cover the average load)
```

Three points. Plan for the peak, not the average: traffic follows the working day, and average load is what you have at the moments nobody is complaining. Divide by a target utilisation well below 100%, because of the curve above. And notice the gap between 8 and 3: capacity sized for the peak is mostly idle the rest of the day. That gap is the main cost problem of serving. The usual responses are adding and removing machines as load changes, which helps only as fast as a machine can load a large model, and moving work that is not urgent to the quiet hours.

This arithmetic leaves out prompt tokens, which also cost time (lesson 79), and the spread of answer lengths. Treat it as the first estimate, then test with a simulation or, better, a load test against the real system.

## Streaming

**Streaming** sends each token to the user as it is generated instead of waiting for the whole answer. It does not make generation faster. It changes what the user waits for: the time to first token instead of the full latency. For a person reading, that is most of what matters.

It has costs. The connection stays open for the whole answer. Text that has been shown cannot be taken back, so checks that need the complete output, such as validating a structured record (lesson 81), must happen before display or the application must cope with partial output. And a failure halfway leaves the user with half an answer, which the application has to handle deliberately.

## Rate limits and fairness

One user sending a thousand requests should not make everyone else wait. A **rate limit** caps how much each user may ask for. The standard mechanism is the **token bucket** (these tokens are permits, not pieces of text): each user has a bucket that holds up to some number of permits and refills at a steady rate. A request spends permits; if the bucket is empty, the request is refused or delayed. This allows short bursts, up to the bucket's size, while holding the long-run rate to the refill rate. Exercise 3 builds one.

For language models the limit should count tokens of text as well as requests, since one request for a very long answer costs as much as many short ones. Limits protect capacity; **fairness** is about order. With a single first-come queue, a burst from one user sits in front of everyone. Giving each user their own queue and serving the queues in turn keeps a heavy user from starving the light ones.

## Timeouts and retries: how an outage feeds itself

Things fail: a machine restarts, a network link drops. Clients protect themselves with a **timeout** (give up after so many seconds) and a **retry** (ask again). Both are reasonable, and together they can destroy a service.

The second example has a server at a comfortable 50% utilisation. At 100 seconds it freezes for 25 seconds and then resumes. Clients give up after 10 seconds. Six combinations of client and server behaviour, averaged over 20 runs:

```text
2. Averages over 20 runs
   policy                                         users served   attempts per user   server-seconds wasted   last 100 s: answered in time
   A. never retry,   server accepts everything            94%                1.00                      17                           100%
   B. retry at once, server accepts everything            17%                3.49                     982                             0%
   C. backoff,       server accepts everything            17%                3.49                     985                             0%
   D. never retry,   server sheds load                    95%                1.00                       0                            99%
   E. retry at once, server sheds load                    95%                1.15                       0                            96%
   F. backoff,       server sheds load                    98%                1.13                       0                            98%
```

Row A is the baseline: with no retries, the users caught by the freeze are lost and the server recovers by itself. Row B adds the obvious improvement, up to three immediate retries, and the service never recovers. Eight minutes after a 25-second freeze, not one request is being answered in time. This is a **retry storm**. The freeze left a backlog. Requests behind it timed out, and each timeout produced a new request while the old one stayed in the queue. The server worked through that queue faithfully, producing answers for clients who had already left: nearly a thousand seconds of wasted work. Load from retries now exceeds capacity, so every new request times out too, and the overload sustains itself after its cause has gone.

Row C is the standard advice for clients, **exponential backoff with jitter**: wait before retrying, double the waiting range with each attempt, and pick a random point in the range so that clients do not all return at the same instant.

```python
            delay = 0.0 if retry == "at once" else rng.uniform(0, BACKOFF * 2 ** attempt)
```

In this simulation it changes nothing. That result is worth stating plainly, because backoff is often presented as the cure. Backoff spreads retries out in time. It does not reduce their number, and here the server is still spending all its time on stale work.

What ends the storm is on the server side, in rows D to F: **load shedding**. A server that can see its queue is already too long refuses new work at once, with a quick "busy" answer, and so never does work that cannot finish in time.

```python
        if shed and wait > SHED_WAIT:
            ok, failed_at = False, t          # refused at once: "busy, try again later"
```

With shedding, the service recovers in every case. And now the client's behaviour matters in the expected way: immediate retries gain nothing over no retries (95% in both rows), because a request refused a moment ago is refused again, while backoff raises the share of users served to 98%.

The lessons generalise. Retries multiply load exactly when a system can least bear it, so cap them: a small maximum per request, and a limit on the share of all traffic that may be retries. Use backoff with jitter always, and do not expect it to be enough. On the server, do not start work whose client has gone, and refuse early when you cannot finish in time. Retry only what is safe to repeat: a request that made a tool act (lesson 45) may act twice.

## Fallbacks, degradation and what to watch

A refusal need not be the end. A **fallback** is a second-best answer from somewhere else: a smaller, faster model (lesson 80), a cached answer to a common question, a shorter maximum answer length during a peak, or an honest "busy, try in a minute". Deliberately trading quality for availability under stress is called **graceful degradation**. It only works if it was designed and tested beforehand, and if the fallback does not depend on the system that just failed.

Fallbacks change what users receive, so watch quality as well as speed. Lesson 27's monitoring for drift and lesson 44's evals apply to the running service: sample real responses, score them, and compare by model version and by route, so that a service which is fast because it is quietly answering everything with its smallest model does not pass for healthy. Alongside quality, track the numbers from this lesson by percentile: time to first token, latency, queue length, refusals, retries and timeouts.

All of this requires logs, and prompts are full of personal and confidential material. Decide what is logged before launch: keep what is needed to operate and evaluate the service, restrict who can read it, set a time after which it is deleted, remove obvious identifiers where possible, and tell users what is kept. Logs used later for evaluation or training carry the same obligations.

## Common mistakes, and how to know it is working

*   **Reporting averages.** A mean of two seconds can hide a p99 of thirty.
*   **Planning for average load, or for 100% utilisation.** Both guarantee queues at the busiest hour.
*   **Retries without limits, and timeouts that do not cancel the work.**
*   **Testing with evenly spaced requests.** Real arrivals bunch, and the bunching causes the queues.
*   **Measuring only speed.** A degraded service can be fast.

You know a service is healthy when p95 and p99 latency are stable at peak, utilisation at peak leaves headroom, refusals and retries are rare and bounded, a deliberately induced failure in a test is followed by recovery without intervention, and sampled quality is unchanged.

When not to build this: for a prototype or a handful of users, a single machine with a queue, or someone else's hosted service, is enough. Our simulations also differ from a real system in ways that matter. Real servers pay for prompt tokens, vary in step time, run many machines behind a router, and fail in more ways than freezing. Use the simulation for intuition and load tests for decisions.

## Where this leads

Our explorer can now keep the hut open on the busiest day: watch the tail, leave headroom, turn people away quickly when the line is hopeless, and never let impatience double the queue. That completes the stage on inference and serving. So far every model in this course has read text. Lesson 83 begins the next stage with how language models see: vision transformers and image tokens.

---

*"A queue is patient arithmetic: leave it room, and it stays short."*

**End of Lesson 82**

---
