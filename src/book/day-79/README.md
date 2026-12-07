
# Lesson 79: Fast generation: caching, batching and speculative decoding

## The ferry and the scout

Our explorer reaches a wide river with one ferry. The ferryman could carry each traveller across alone, or wait a moment and fill the boat. Further on, the guide sends a quick young scout ahead to mark a likely path, then walks it once and corrects the scout only where the scout was wrong. Both habits get a party across country faster without changing where it ends up.

Up to now the course has asked what a model should say. This stage asks what happens after training, when a finished model must answer many people quickly and cheaply. The work of running a trained model is called **inference**. This lesson covers three ideas that make generation fast: reusing work (caching), sharing each step between requests (batching), and letting a small model guess ahead for a large one (speculative decoding). The third comes with a guarantee that deserves a careful look: the output is distributed exactly as if the small model had never been involved.

There are two example files. `batching_throughput_and_latency.py` serves a queue of requests with different batch sizes. `speculative_decoding.py` implements speculative decoding on toy models and tests the guarantee.

## Where the time goes

A language model produces one token per forward pass (lesson 41). Lesson 65 built the key-value cache, which splits a request into two phases:

*   **Reading the prompt.** All prompt tokens go through the model in one pass, which fills the cache. The positions are processed in parallel, so a long prompt takes more work but not one step per token.
*   **Writing the answer.** Each new token is one step. Only the newest token passes through the model, and it attends to the cached keys and values of everything before it.

A person waiting experiences this as two numbers. **Time to first token** is the delay before anything appears: any waiting in a queue, plus reading the prompt, plus one step. **Tokens per second** is the speed of the writing phase. The time for a whole answer is roughly

`total time = time to first token + tokens in the answer / tokens per second`

The two numbers have different causes and different cures. A long prompt hurts the first; a long answer multiplies the second. An application that shows text as it arrives cares most about the first token; a program that needs the complete answer before it can act cares about the total. Always ask which one a claim of "faster" refers to.

## One pass, many requests

A model's arithmetic is matrix multiplication, and lesson 67 showed that this work is parallel. So nothing stops a single step from advancing several conversations at once: stack the sequences into one array with an extra first dimension, exactly as training stacks examples into a batch. That is **batching**.

A batch must be a rectangle, and prompts differ in length. The standard fix is **padding**: fill the short rows with a placeholder token, and keep a **mask** that records which positions are real.

```text
1. Three prompts of lengths 6, 2 and 4 as one batch
   token ids:              mask (1 = real token, 0 = padding):
   [5 9 2 7 7 3]           [1 1 1 1 1 1]
   [4 1 0 0 0 0]           [1 1 0 0 0 0]
   [8 8 6 2 0 0]           [1 1 1 1 0 0]
   6 of 18 positions are padding: computed, then ignored.
   The mask keeps padding out of attention, so each row's result is unchanged.
```

Why batch? Because a step for eight sequences takes much less than eight times a step for one. An accelerator has thousands of arithmetic units, and one short sequence does not keep them busy. There are also costs that a step pays once however many sequences it carries: above all, every weight of the model has to be fetched from memory, and it can then be used for every row of the batch. The example models this with one line:

```python
FIXED, PER_SEQ = 20.0, 1.5                                    # invented milliseconds per step

def step_time(n_sequences):
    return FIXED + PER_SEQ * n_sequences
```

These numbers are invented. The shape is the point: a fixed part shared by everyone in the batch, plus a part that grows with each sequence. The real curve must be measured on real hardware, and it bends upward once the accelerator is fully busy or, the wall from lesson 67, once the caches of all the sequences no longer fit in memory.

Under this model a step for one sequence takes 21.5 ms and a step for sixteen takes 44 ms. The machine as a whole produces sixteen tokens in 44 ms instead of one in 21.5: about eight times the **throughput** (work completed per second, across all users). But each of the sixteen users now receives a token every 44 ms instead of every 21.5: their own tokens per second have halved. Batching trades each user's speed for the machine's total output. Whether that is a good trade depends on whether anyone is waiting, which is the next point.

## Static and continuous batching

The example puts 240 requests in a queue, each wanting a different number of tokens, and serves them two ways. **Static batching** takes a group, runs it until the longest request in the group has finished, then takes the next group. A request that finished early keeps its slot, generating padding. **Continuous batching** revisits the batch after every step: finished requests leave, and waiting ones take the free slots.

```python
    while waiting or active:
        while waiting and len(active) < batch_size:           # fill the free slots
            active.append(waiting.pop(0))
        clock += step_time(len(active))                       # one step: a token for each active request
```

```text
2. 240 requests arrive together and generate 16088 tokens in all (shortest 8, longest 300)
   one step for B sequences takes 20 + 1.5 * B ms
                                 tokens/s,      tokens/s seen    average wait     average time
   method       batch   wasted   all requests   by one request   to first token   to finish
   static           1       0%             47             46.5          172.7 s        174.1 s
   continuous       1       0%             47             46.5          172.7 s        174.1 s
   static           2      33%             58             43.5          138.5 s        140.0 s
   continuous       2       0%             87             43.5           91.7 s         93.2 s
   static           4      48%             80             38.5           99.7 s        101.4 s
   continuous       4       0%            153             38.5           51.1 s         52.8 s
   static           8      60%            101             31.2           78.4 s         80.6 s
   continuous       8       0%            241             31.2           30.5 s         32.6 s
   static          16      68%            118             22.7           65.5 s         68.4 s
   continuous      16       0%            336             22.7           19.8 s         22.6 s
   static          32      72%            128             14.7           54.7 s         59.0 s
   continuous      32       0%            419             14.7           13.4 s         17.7 s
```

Read three things from the table. First, throughput climbs with batch size while each request's own speed falls, from 46.5 tokens per second to 14.7. Second, when there is a queue, the bigger batch is better for the users too: the average request finishes in 18 seconds instead of 174, because the wait dominated and the larger batch clears it faster. With no queue the same batch size would only have slowed each user down. Third, static batching wastes most of its capacity here. Answer lengths vary widely, so in a group of 32 most slots sit finished while one long answer runs on: 72% of the slot-steps produce nothing. Continuous batching wastes none and delivers three times the throughput at the same batch size.

The simulation leaves out the cost of reading each new request's prompt, which in a real server competes with the writing steps of the requests already running. Published serving systems that use continuous batching have to schedule that competition; a long prompt joining the batch can make everyone else's next token late.

## Reusing a prefix across requests

Lesson 65 noted that a key-value cache can be reused for any text that begins identically. In a served application this is common, not rare: every request starts with the same long instructions, the same tool descriptions, or the same document, followed by a short question of its own. Because of the causal mask, the keys and values of that shared opening do not depend on what comes after it. They can be computed once, stored, and attached to every request that starts the same way.

```text
3. 100 requests, each = 1200 shared instruction tokens + 60 tokens of its own
   prompt tokens pushed through the model without reuse: 126,000
   with the shared prefix's keys and values reused:      7,200  (17.5 times fewer)
```

This shortens the time to first token and leaves the writing speed unchanged. The condition is strict: the shared part must be identical token for token, from the very first token. A timestamp or a user's name at the top of the prompt makes every request unique and defeats the reuse. Put what never changes first and what varies last. The stored cache also occupies memory, so a server keeps it only for a limited time.

## Speculative decoding: guess ahead, then check

Batching raises throughput but cannot make one request faster than one step per token. **Speculative decoding** attacks that limit. It rests on two observations.

Many tokens are easy. After "the explorer crossed the old", a model one hundredth of the size will also say "bridge". And a transformer outputs a prediction at every position in a single pass (lesson 40), so a large model can check several proposed tokens in the time of roughly one step, provided the hardware has spare parallel capacity.

So pair the large **target** model with a small, fast **draft** model. The draft writes `gamma` tokens ahead (gamma is just the name for the lookahead length). The target runs once over those tokens and so obtains its own distribution at each of those positions. Then each drafted token is accepted or rejected, in order. At the first rejection the target supplies a corrected token and the rest of the draft is thrown away.

If the rule were "accept when it looks reasonable", the text would drift towards the draft model's habits. The published rule is cleverer. Write `p` for the target's probabilities at a position and `q` for the draft's, and suppose the draft sampled token `x`:

```python
    if rng.random() < min(1.0, p[x] / q[x]):             # keep it with probability min(1, p/q)
        return x, True
    if shortcut:                                         # WRONG: resample from p itself
        return sample(p, rng), False
    residual = np.maximum(p - q, 0.0)                    # where the target wants MORE than the draft gave
    return sample(residual / residual.sum(), rng), False
```

If the target likes `x` at least as much as the draft did, keep it. If the draft was overconfident, keep it only with probability `p[x] / q[x]`. On a rejection, draw a replacement from the **residual**: the amounts by which the target's probability exceeds the draft's, rescaled to add up to 1.

Why this gives exactly `p`: token `x` can be emitted in two ways. It is drafted and kept with probability `q[x] * min(1, p[x] / q[x])`, which is `min(p[x], q[x])`. Or something is rejected and the residual produces `x`; the total chance of a rejection is 1 minus the sum of all the `min(p, q)`, which equals the sum of the residual before rescaling, so this path contributes exactly `max(p[x] - q[x], 0)`. Add the two and you get `p[x]`, whatever `q` was.

The example uses n-gram tables counted from a few sentences: the target is a trigram model (it sees the previous two tokens) and the draft a bigram model (it sees one). After "crossed the" they disagree strongly:

```text
1. The next token after 'crossed the' (15 words in the vocabulary)
   word        target p   draft q (bigram)
   river          0.628     0.165
   old            0.326     0.236
   explorer       0.016     0.213
   apprentice     0.015     0.189
   path           0.005     0.071
   overlap = sum of min(p, q) over all words = 0.447
   correct rule (resample from the residual)  accepted 0.450, largest gap from target p: 0.0054
   shortcut (resample from p itself)          accepted 0.439, largest gap from target p: 0.1133
```

Over 20,000 draws the correct rule matches the target to within sampling noise, and the share accepted equals the overlap between the two distributions, as the argument above predicts. The tempting shortcut, resampling from `p` on a rejection, is off by 11 percentage points: it gives too little weight to the tokens the draft underrated, such as "river" here, and too much to the rest.

## Checking whole continuations

One token is not the whole test. A round drafts several tokens, and after a rejection the later drafts are discarded:

```python
    for i in range(gamma):
        token, ok = accept_or_resample(drafted[i], p[i], q[i], rng)
        out.append(token)
        if not ok:                                       # first rejection: the corrected token
            return out, i                                # is kept, later drafts are thrown away
    out.append(sample(p[gamma], rng))                    # all accepted: one more token for free
    return out, gamma
```

The last line is easy to miss. The target's pass also produced its distribution for the position after the final drafted token, so if every draft is accepted, one more token is sampled from it. Every target pass therefore yields at least one token and at most `gamma + 1`.

Because the target here is a table, the exact probability of every two-token continuation can be written down and compared with what each method produces:

```text
2. The first two tokens after 'crossed the', 20000 runs each
   continuation          exact    plain sampling   speculative   draft alone
   river .               0.447          0.443         0.447         0.109
   river and             0.179          0.178         0.183         0.047
   old bridge            0.130          0.130         0.129         0.092
   old path              0.098          0.100         0.098         0.065
   old map               0.065          0.065         0.062         0.045
   distance from exact:                 0.007         0.009         0.571
```

The distance is half the sum of absolute differences over all 225 possible continuations: 0 means identical, 1 means no overlap. Plain sampling from the target is 0.007 away, which is pure sampling noise. Speculative decoding is 0.009 away: the same. The draft model alone is 0.571 away. The draft did much of the writing and left no trace in the statistics.

## What it saves, and when it costs

The saving depends entirely on how often the draft is right:

```text
3. Generating 2000 tokens (draft step costs 0.1 of a target pass)
   draft model      gamma   accepted   tokens per target pass   time vs plain sampling
   uniform guess        2     20.2%                     1.25         0.96x
   uniform guess        4     19.6%                     1.24         1.13x  (slower!)
   uniform guess        8     21.3%                     1.27         1.42x  (slower!)
   unigram              2     22.7%                     1.28         0.94x
   unigram              4     24.6%                     1.33         1.06x  (slower!)
   unigram              8     25.9%                     1.35         1.33x  (slower!)
   bigram               2     84.2%                     2.54         0.47x
   bigram               4     78.8%                     3.29         0.42x
   bigram               8     79.0%                     4.20         0.43x
   copy of target       2    100.0%                     3.00         0.40x
   copy of target       4    100.0%                     5.00         0.28x
   copy of target       8    100.0%                     9.00         0.20x
```

The bigram draft has about four in five of its checked tokens accepted, gets three or four tokens out of each target pass, and cuts the time to well under half. Drafts that ignore the context have about one in five accepted and make generation slower with any long lookahead: their own steps are wasted and so is most of each target pass. A longer lookahead helps a good draft only up to a point. Going from 4 to 8 with the bigram gains nothing, because a run of eight correct guesses is rare and the extra draft steps still cost time.

Two cautions belong with this table. Its cost model assumes that a target pass over several positions takes as long as a pass over one. That holds only while the hardware has parallel capacity to spare. Speculative decoding does more arithmetic in total, not less: it buys a shorter wait with extra work, including work that is thrown away. On a server already filled by large batches there may be little spare capacity to spend. And the draft model occupies memory of its own.

The draft need not be a separate network. Published variants draft with a part of the target itself (for example, only some of its layers), or by copying spans from the prompt, which works well when the output largely repeats the input, as when editing a document.

## Common mistakes, and how to know it works

*   **Comparing the wrong distributions.** `p` and `q` must be the distributions actually sampled from, after temperature and any top-k or top-p filtering (lesson 41). With greedy decoding the rule reduces to "accept if the draft's token is the target's top choice".
*   **Resampling from `p` after a rejection**, or keeping drafted tokens after the first rejection. Both change the output distribution, and the text still looks fine, so nobody notices without a test.
*   **Quoting throughput as if it were speed.** A server with ten times the throughput may give each user slower text. Report time to first token, tokens per second per request, and total throughput separately.
*   **A prefix that is almost shared.** One varying token near the start and nothing after it can be reused.

Each technique has a sharp test. A cache or a reused prefix must leave the logits unchanged to rounding error (lesson 65). A batched run must give each row the same output as running it alone. Speculative decoding must match the target's distribution, measured as above; with greedy decoding the output should be the same text token for token, apart from rare ties decided by rounding. If any of these checks fails, the optimisation has a bug.

When not to bother: batching does nothing for a single user on a private machine. Speculative decoding is not worth it without a draft that agrees with the target most of the time, or when the answers are short enough that the time to first token dominates. And none of these makes the model itself cheaper.

## How this differs at scale, and where it leads

Our simulations used invented step times and lookup tables for models. A real serving system measures these curves on its own hardware, keeps the caches of many conversations in an accelerator's memory, schedules prompt reading against writing, and has to decide which requests share a batch. The ideas are the ones above; the engineering is in the details that this lesson deliberately left out.

Everything here made a fixed model run faster. The other route is a model with less to compute in the first place. Lesson 80 takes it: distillation, which trains a small model to imitate a large one, and quantisation in practice, which lesson 42 began.

---

*"Send the scout ahead, but let the guide have the last word on every step."*

**End of Lesson 79**

---
