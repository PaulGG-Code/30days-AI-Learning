"""
Lesson 82 Example: A retry storm, and what stops it

A server handles one request at a time and is comfortably loaded (50% busy).
At t = 100 s it freezes for 25 seconds (a restart, say), then carries on.
Clients give up on a request after 10 seconds. What happens next depends on
what the clients and the server do about failures:

  clients:  never retry | retry at once | retry after a random, growing delay
            (exponential backoff with jitter), at most 3 retries each
  server:   accepts everything, and works through its queue in order, even
            for clients that have already given up  |  sheds load: refuses a
            new request at once when its queue is already 5 seconds long

Everything is simulated; times are in seconds of simulated time.
"""
import heapq
import numpy as np

RATE, WORK, TIMEOUT = 0.5, 1.0, 10.0          # arrivals per second, mean seconds of work, client patience
STALL_START, STALL_LENGTH = 100.0, 25.0
HORIZON = 600.0                               # new users stop arriving after this
MAX_RETRIES, BACKOFF, SHED_WAIT = 3, 4.0, 5.0

def run(retry, shed, seed):
    """retry: 'never', 'at once' or 'backoff'. shed: does the server refuse work it cannot do in time?
    Returns (time, succeeded) for every attempt, the share of users served, wasted work, number of users."""
    rng = np.random.default_rng(seed)
    events, t, n_users = [], 0.0, 0           # events: (time, attempt number, user), earliest first
    while t < HORIZON:
        t += rng.exponential(1 / RATE)
        events.append((t, 0, n_users))
        n_users += 1
    heapq.heapify(events)
    free = 0.0                                # when the server will have finished all it has accepted
    stalled, served, attempts, wasted = False, set(), [], 0.0
    while events:
        t, attempt, user = heapq.heappop(events)
        if not stalled and t >= STALL_START:  # the freeze: everything pending is 25 s later
            free, stalled = max(free, STALL_START) + STALL_LENGTH, True
        wait = max(free - t, 0.0)             # how long this request would sit in the queue
        if shed and wait > SHED_WAIT:
            ok, failed_at = False, t          # refused at once: "busy, try again later"
        else:
            work = rng.exponential(WORK)
            free = t + wait + work            # the server does the work whether or not anyone still wants it
            ok, failed_at = wait + work <= TIMEOUT, t + TIMEOUT
            if not ok:
                wasted += work                # an answer nobody was waiting for
        attempts.append((t, ok))
        if ok:
            served.add(user)
        elif retry != "never" and attempt < MAX_RETRIES:
            # Backoff with jitter: a random delay, from a range that doubles with every attempt.
            delay = 0.0 if retry == "at once" else rng.uniform(0, BACKOFF * 2 ** attempt)
            heapq.heappush(events, (failed_at + delay, attempt + 1, user))
    return attempts, len(served) / n_users, wasted, n_users

POLICIES = [
    ("A. never retry,   server accepts everything", "never", False),
    ("B. retry at once, server accepts everything", "at once", False),
    ("C. backoff,       server accepts everything", "backoff", False),
    ("D. never retry,   server sheds load", "never", True),
    ("E. retry at once, server sheds load", "at once", True),
    ("F. backoff,       server sheds load", "backoff", True),
]

# --- 1. One run, minute by minute -------------------------------------------------------------------
print("1. One run (seed 0). For each minute: attempts arriving / share of them answered in time")
print("   The server is frozen from t = 100 to t = 125.")
edges = list(range(0, 480, 60))
print("   policy" + " " * 41 + "".join(f"{f'{a}-{a + 60}':>11}" for a in edges))
for name, retry, shed in POLICIES:
    attempts, _, _, _ = run(retry, shed, seed=0)
    times = np.array([t for t, _ in attempts])
    succeeded = np.array([ok for _, ok in attempts])
    cells = []
    for a in edges:
        inside = (times >= a) & (times < a + 60)
        cells.append(f"{inside.sum():4d} /{succeeded[inside].mean():5.0%}")
    print(f"   {name:<45} " + "".join(f"{c:>11}" for c in cells))

# --- 2. The same six policies over 20 different runs -------------------------------------------------
print("\n2. Averages over 20 runs")
print("   policy                                         users served   attempts per user   "
      "server-seconds wasted   last 100 s: answered in time")
for name, retry, shed in POLICIES:
    served, per_user, wasted, late = [], [], [], []
    for seed in range(20):
        attempts, share, waste, n_users = run(retry, shed, seed)
        served.append(share)
        per_user.append(len(attempts) / n_users)
        wasted.append(waste)
        end = [ok for t, ok in attempts if HORIZON - 100 <= t < HORIZON]
        late.append(np.mean(end))
    print(f"   {name:<45} {np.mean(served):12.0%}   {np.mean(per_user):17.2f}   {np.mean(wasted):21.0f}   "
          f"{np.mean(late):28.0%}")
print("   B and C: the freeze lasted 25 seconds; the outage it started never ends.")
