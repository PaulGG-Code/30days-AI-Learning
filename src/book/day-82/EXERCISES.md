These exercises practise reading a service the way its operator must: by its tail, by its peak, and by what it does when something goes wrong.

## Exercise 1: "The average is fine"

A team's dashboard shows an average latency of 1.8 seconds for calls to their model, against a target of 2 seconds, and they consider the service healthy. Users of the new research-assistant feature, which makes 15 model calls for each task, complain that it "often hangs". You pull the raw numbers for the busiest hour: median 0.9 seconds, 95th percentile 6 seconds, 99th percentile 25 seconds. Explain how the dashboard and the users can both be right, estimate how often a research task meets a very slow call, and say what you would change on the dashboard and what you would look at next.

<details>
<summary>Show answer</summary>

The average and the complaints describe different things. Most calls are fast (the median is 0.9 seconds), and a few are very slow. Averaged together they come to 1.8 seconds, a number that describes almost no actual call. A user does not experience the average. They experience their own calls, and with 15 calls per task they draw from the distribution 15 times.

If one call in a hundred takes 25 seconds or more, the chance that a task of 15 calls contains at least one of them is `1 - 0.99 ** 15`, about 14%. So roughly one task in seven stalls for half a minute. With the 95th percentile the same sum gives `1 - 0.95 ** 15`, about 54%: more than half of all tasks contain a call slower than 6 seconds. "It often hangs" is an accurate report. (This assumes slow calls are independent. In practice they cluster in the busy minutes, which makes the bad tasks even worse and the good ones better.)

The dashboard is also averaging over the whole day. The numbers that matter are from the busiest hour, when utilisation is highest and the queue is longest.

Changes: show p50, p95 and p99, not the mean; show them per hour, so the peak is visible; set the target on a percentile ("p95 under 4 seconds at peak"); and add a task-level measurement for the research assistant, because the unit the user cares about is the task.

Next, find out why the tail is long. Check utilisation and queue length in the busiest hour: a tail that appears only at peak is the queueing curve, and the cure is headroom, a higher batch limit or shedding. Check whether the slow calls are the long answers (then limit or stream them) or ordinary answers that waited (then it is the queue). And check for retries: a 25-second call may be a timeout plus a second attempt.

</details>

## Exercise 2: Sizing for the peak, and for the promotion

A service handles an average of 30 requests per second, and its daily peak is 3 times the average. A typical answer is 150 tokens. One machine, at the batch size the team has chosen, generates 2,000 tokens per second flat out. The team plans for 60% utilisation at peak. (a) How many machines are needed at peak, and how many would the average load need? (b) Marketing announces a promotion expected to double the peak for one hour, and there is no time to add machines. What happens if nothing is done, and what are the options?

<details>
<summary>Show answer</summary>

**(a)** Peak traffic is `30 * 3 = 90` requests per second, or `90 * 150 = 13,500` tokens per second. A machine planned at 60% utilisation is asked for `2,000 * 0.6 = 1,200` tokens per second. `13,500 / 1,200 = 11.25`, so 12 machines. The average load is `30 * 150 = 4,500` tokens per second, which needs `4,500 / 1,200 = 3.75`, so 4 machines. Two thirds of the fleet exists only for the peak.

**(b)** Doubling the peak asks for 27,000 tokens per second. Twelve machines flat out produce 24,000. Utilisation would be 112%: more work arrives every second than can be done, so the queue does not merely get long, it grows for the whole hour. By the end of it roughly `3,000 * 3,600` tokens of work, about 72,000 requests, would be waiting, and latency would be measured in many minutes. Clients would time out and retry, adding load, and the lesson's simulation shows where that goes: an outage that can outlast the promotion.

Options, which combine:

1.  **Shed load early.** Refuse requests at once when the queue is too long, with a clear "busy" message, so the requests that are accepted finish in time. Serving 85% of users well is better than serving none.
2.  **Degrade deliberately.** The load is in tokens, so shorter answers are capacity: cutting the maximum answer length, or the typical answer from 150 to 100 tokens, brings 27,000 down to 18,000 tokens per second, which fits at 75% utilisation. A smaller, faster model for the simplest requests does the same.
3.  **Raise the batch limit** if memory allows: more total tokens per second from each machine, slower text for each user.
4.  **Rate-limit per user** so that a few heavy users cannot take the capacity everyone needs, and make sure client retries are capped and use backoff.
5.  **Move what can wait.** Batch jobs and anything not interactive should not run in that hour.

Whatever is chosen should be tested beforehand with a load test at the expected rate. The one hour of the promotion is a bad time to find out how the service behaves at 112%.

</details>

## Exercise 3: A token-bucket rate limiter

Open the "Run it" tab and pick `exercise_3_token_bucket.py` from the file list. Three users send requests for a minute: one steadily, one in a single burst of 20, and one flooding at ten per second. `allow(user, now)` is a placeholder that lets everything through. Complete the three TODOs so that each user has a bucket holding at most 5 permits and refilling at 2 per second. You are done when the steady user loses nothing, the burst gets exactly 5 through, and the flood is held to about 2 per second.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 82, Exercise 3: A token-bucket rate limiter

Every user has a bucket of permits. It holds at most CAPACITY permits and
refills at REFILL permits per second. A request is allowed if the bucket holds
at least one permit, and it spends one. Short bursts pass; a flood is held to
the refill rate.

Three users send requests for 60 seconds:
  ana    one request per second, steadily
  ben    nothing, then a burst of 20 requests at t = 30, then nothing
  flood  ten requests per second, all the time
"""
import numpy as np

CAPACITY, REFILL = 5.0, 2.0

# --- The traffic: (time, user), in time order ----------------------------------------------------
requests = [(float(t), "ana") for t in range(60)]
requests += [(30.0 + 0.01 * i, "ben") for i in range(20)]
requests += [(0.1 * i, "flood") for i in range(600)]
requests.sort()

# --- The limiter -----------------------------------------------------------------------------------
buckets = {}                 # user -> [permits in the bucket, time the bucket was last updated]

def allow(user, now):
    """Return True if this request may go ahead, and spend one permit if so."""
    if user not in buckets:
        buckets[user] = [CAPACITY, now]                       # a new user starts with a full bucket
    bucket = buckets[user]
    # Refill for the time that has passed, but never beyond CAPACITY.
    bucket[0] = min(CAPACITY, bucket[0] + (now - bucket[1]) * REFILL)
    bucket[1] = now
    if bucket[0] >= 1.0:
        bucket[0] -= 1.0                                      # spend one permit
        return True
    return False

allowed = {"ana": [], "ben": [], "flood": []}
sent = {"ana": 0, "ben": 0, "flood": 0}
for now, user in requests:
    sent[user] += 1
    if allow(user, now):
        allowed[user].append(now)

print(f"bucket: holds {CAPACITY:.0f} permits, refills {REFILL:.0f} per second")
print("user     sent   allowed   refused   allowed per second over the minute")
for user in ("ana", "ben", "flood"):
    n = len(allowed[user])
    print(f"{user:<6}  {sent[user]:5d}   {n:7d}   {sent[user] - n:7d}   {n / 60:8.2f}")
first_second = sum(1 for t in allowed["flood"] if t < 1.0)
print(f"\nflood's first second: {first_second} allowed (the full bucket, plus what refilled)")
print(f"ben's burst of 20 at t = 30: {len(allowed['ben'])} allowed")
total = np.histogram([t for times in allowed.values() for t in times], bins=60, range=(0, 60))[0]
print(f"busiest second for the server: {total.max()} requests; without the limiter it would have been "
      f"{np.histogram([t for t, _ in requests], bins=60, range=(0, 60))[0].max()}")
```

```text
bucket: holds 5 permits, refills 2 per second
user     sent   allowed   refused   allowed per second over the minute
ana        60        60         0       1.00
ben        20         5        15       0.08
flood     600       124       476       2.07

flood's first second: 6 allowed (the full bucket, plus what refilled)
ben's burst of 20 at t = 30: 5 allowed
busiest second for the server: 8 requests; without the limiter it would have been 31
```

The steady user never notices the limiter: one request per second is below the refill rate, so the bucket stays full. The burst gets its first five through, the size of the bucket, and the other fifteen are refused within a fifth of a second. The flood gets a full bucket at the start and after that exactly what the refill allows: 2 per second, 124 in the minute. For the server, the busiest second drops from 31 requests to 8.

Two design choices are visible. The bucket's size sets how large a burst is tolerated, and the refill rate sets the long-run share; they are separate dials. And the limiter does no work between requests: it stores a number and a time per user and computes the refill when the next request arrives. For a language model you would spend permits in proportion to the tokens requested, not one per request, so that one enormous request cannot pass as cheaply as a small one.

</details>

## Exercise 4: How many workers does the peak need?

Open the "Run it" tab and pick `exercise_4_how_many_workers.py` from the file list. At peak, 6 requests arrive per second and each needs 1.29 seconds of work on average; the target is that 95% finish within 6 seconds. The file does the capacity arithmetic (8 workers at 100% utilisation, 12 at a 70% target) and contains a complete queue simulation, but the table is filled with zeros. Complete the two TODOs: simulate each number of workers at the forecast peak and at a peak 20% higher, and find the smallest number that meets the target in each case. You are done when you can say how the simulation's answer compares with the two arithmetic answers, and why they differ.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 82, Exercise 4: How many workers does the peak need?

The lesson's capacity planning was arithmetic. Here you check it against a
simulation. At peak, 6 requests arrive per second; each needs 1.29 seconds of
work on average (some far more). The target: 95% of requests finished within
6 seconds. How many workers, each handling one request at a time and sharing
one queue, does that take? And what if the forecast of the peak is 20% too low?
"""
import heapq
import math
import numpy as np

PEAK_RATE, MEAN_WORK, TARGET_P95 = 6.0, 1.29, 6.0

def simulate(n_workers, rate=PEAK_RATE, n=6000, seed=0):
    """First come, first served, n_workers workers. Returns every request's latency in seconds."""
    rng = np.random.default_rng(seed)
    arrival = np.cumsum(rng.exponential(1 / rate, n))
    work = rng.exponential(MEAN_WORK, n)
    free_at = [0.0] * n_workers              # when each worker next becomes free (kept as a heap)
    latency = np.zeros(n)
    for i in range(n):
        start = max(arrival[i], heapq.heappop(free_at))      # the worker that frees up first
        heapq.heappush(free_at, start + work[i])
        latency[i] = start + work[i] - arrival[i]
    return latency

# --- Arithmetic first ----------------------------------------------------------------------------
offered = PEAK_RATE * MEAN_WORK                               # worker-seconds of work arriving per second
at_100 = math.ceil(offered)                                   # just enough to keep up, on average
at_70 = math.ceil(offered / 0.7)                              # planned to be 70% busy at peak
print(f"work arriving at peak: {offered:.2f} worker-seconds per second")
print(f"arithmetic: {at_100} workers at 100% utilisation, {at_70} workers at a 70% target")

# --- Then simulate: at the forecast peak, and at a peak 20% higher than forecast --------------------
print(f"\n                        forecast peak ({PEAK_RATE:.1f}/s)        peak 20% above forecast ({PEAK_RATE * 1.2:.1f}/s)")
print("workers   utilisation   mean    95th   target met?    mean    95th   target met?")
smallest, smallest_safe = None, None
for n_workers in range(at_100, at_70 + 2):
    latency = simulate(n_workers)
    higher = simulate(n_workers, rate=PEAK_RATE * 1.2)
    p95, p95_higher = np.percentile(latency, 95), np.percentile(higher, 95)
    if p95 <= TARGET_P95 and smallest is None:
        smallest = n_workers
    if p95 <= TARGET_P95 and p95_higher <= TARGET_P95 and smallest_safe is None:
        smallest_safe = n_workers
    print(f"{n_workers:7d}   {offered / n_workers:11.0%}   {latency.mean():4.1f}   {p95:5.1f}   "
          f"{'yes' if p95 <= TARGET_P95 else 'no':<11}   {higher.mean():5.1f}   {p95_higher:5.1f}   "
          f"{'yes' if p95_higher <= TARGET_P95 else 'no'}")
print(f"\nsmallest number of workers that meets the {TARGET_P95:.0f} s target at the forecast peak: {smallest}")
print(f"smallest number that still meets it if the peak is 20% higher: {smallest_safe}")
```

```text
work arriving at peak: 7.74 worker-seconds per second
arithmetic: 8 workers at 100% utilisation, 12 workers at a 70% target

                        forecast peak (6.0/s)        peak 20% above forecast (7.2/s)
workers   utilisation   mean    95th   target met?    mean    95th   target met?
      8           97%    2.9     7.0   no             54.4   112.0   no
      9           86%    1.7     4.6   yes             8.1    17.8   no
     10           77%    1.5     4.1   yes             2.1     5.3   yes
     11           70%    1.4     3.9   yes             1.6     4.3   yes
     12           64%    1.3     3.9   yes             1.4     4.0   yes
     13           60%    1.3     3.9   yes             1.3     3.9   yes

smallest number of workers that meets the 6 s target at the forecast peak: 9
smallest number that still meets it if the peak is 20% higher: 10
```

Eight workers, the "just enough" answer, are not enough: at 97% utilisation the 95th percentile is 7 seconds, and this run of 6,000 requests is kind to it. Nine workers meet the target at the forecast peak, with the pool 86% busy. That is busier than the 70% rule suggests is safe, and it works because nine workers share one queue: the lesson's pooling effect.

The right-hand columns show what the rule is for. If the peak comes in 20% above forecast, nine workers give a 95th percentile of 18 seconds and eight are simply overloaded. Ten workers still meet the target. The arithmetic at a 70% target said twelve.

So the three answers are 8, 9 to 10, and 12. The simulation refines the arithmetic, and the gap between 10 and 12 is not waste to be trimmed without thought. This simulation knows the traffic exactly, never loses a machine, and has no prompts to read. Forecasts are wrong, machines fail (ten workers minus one is the nine that cannot take a surge), and a smaller pool would need proportionally more spare capacity than this one. Headroom pays for what the model of the system leaves out.

</details>
