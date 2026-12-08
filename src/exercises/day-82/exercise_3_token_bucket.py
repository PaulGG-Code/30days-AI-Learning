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

The script runs as it is, but allow() is a placeholder that lets everything
through. Complete the three TODOs.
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
    # TODO 1: if this user has no bucket yet, create one: [CAPACITY, now] (a full bucket).
    # TODO 2: refill the bucket for the time since it was last updated:
    #           permits = min(CAPACITY, permits + (now - last update) * REFILL)
    #         and record `now` as the time of the last update.
    # TODO 3: if the bucket holds at least 1 permit, spend one and return True.
    #         Otherwise return False.
    return True                                               # placeholder: no limit at all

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
