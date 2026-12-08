"""
Lesson 79 Example: Batching requests through one model

A model can advance several conversations in the same forward pass. This file
shows what that buys and what it costs, with a simple cost model and no real
network (so the numbers are counts and invented milliseconds, not measurements).

  1. Padding: prompts of different lengths packed into one rectangular array.
  2. A burst of 240 requests served with batch sizes 1 to 32, two ways:
       static batching:     fill a batch, run it until its LONGEST request ends
       continuous batching: when a request ends, the next one takes its place
  3. Reusing a cached prefix: the work saved when requests share a long opening.

The cost model: one generation step for B sequences takes FIXED + PER_SEQ * B
milliseconds. FIXED is what all sequences share in a step; PER_SEQ is the extra
for each one. The real curve has to be measured on real hardware.
"""
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Padding: a batch must be a rectangle -----------------------------------------------
prompts = [[5, 9, 2, 7, 7, 3], [4, 1], [8, 8, 6, 2]]         # three prompts as token ids
PAD = 0
longest = max(len(p) for p in prompts)
batch = np.full((len(prompts), longest), PAD)
mask = np.zeros((len(prompts), longest), dtype=bool)          # True = a real token
for row, p in enumerate(prompts):
    batch[row, :len(p)] = p
    mask[row, :len(p)] = True
print("1. Three prompts of lengths 6, 2 and 4 as one batch")
print("   token ids:              mask (1 = real token, 0 = padding):")
for row in range(len(prompts)):
    print(f"   {batch[row]}           {mask[row].astype(int)}")
print(f"   {mask.size - mask.sum()} of {mask.size} positions are padding: computed, then ignored.")
print("   The mask keeps padding out of attention, so each row's result is unchanged.")

# --- 2. A burst of requests, served with different batch sizes ----------------------------
FIXED, PER_SEQ = 20.0, 1.5                                    # invented milliseconds per step

def step_time(n_sequences):
    return FIXED + PER_SEQ * n_sequences

rng = np.random.default_rng(0)
N_REQUESTS = 240
lengths = np.clip(rng.geometric(1 / 60, N_REQUESTS), 8, 300)  # tokens each request will generate
total_tokens = int(lengths.sum())

def static_batching(batch_size):
    """Groups of `batch_size` in arrival order. A group runs until its longest request is done;
    a request that finished early keeps its slot (as padding) until then."""
    clock, first, done, wasted = 0.0, np.zeros(N_REQUESTS), np.zeros(N_REQUESTS), 0
    for start in range(0, N_REQUESTS, batch_size):
        group = np.arange(start, min(start + batch_size, N_REQUESTS))
        per_step = step_time(len(group))
        first[group] = clock + per_step                       # every member's first token
        done[group] = clock + lengths[group] * per_step       # its last token
        steps = lengths[group].max()
        wasted += int((steps - lengths[group]).sum())         # slot-steps spent on finished requests
        clock += steps * per_step
    return clock, first, done, wasted

def continuous_batching(batch_size):
    """Up to `batch_size` slots. After every step, finished requests leave and waiting ones join."""
    clock, first, done = 0.0, np.zeros(N_REQUESTS), np.zeros(N_REQUESTS)
    remaining = lengths.copy()
    waiting, active = list(range(N_REQUESTS)), []
    while waiting or active:
        while waiting and len(active) < batch_size:           # fill the free slots
            active.append(waiting.pop(0))
        clock += step_time(len(active))                       # one step: a token for each active request
        for r in active:
            if remaining[r] == lengths[r]:
                first[r] = clock
            remaining[r] -= 1
            if remaining[r] == 0:
                done[r] = clock
        active = [r for r in active if remaining[r] > 0]
    return clock, first, done, 0

print(f"\n2. {N_REQUESTS} requests arrive together and generate {total_tokens} tokens in all "
      f"(shortest {lengths.min()}, longest {lengths.max()})")
print(f"   one step for B sequences takes {FIXED:.0f} + {PER_SEQ} * B ms")
print("                                 tokens/s,      tokens/s seen    average wait     average time")
print("   method       batch   wasted   all requests   by one request   to first token   to finish")
sizes = [1, 2, 4, 8, 16, 32]
curves = {"static": [], "continuous": []}
for batch_size in sizes:
    for name, method in [("static", static_batching), ("continuous", continuous_batching)]:
        total_ms, first, done, wasted = method(batch_size)
        throughput = total_tokens / (total_ms / 1000)
        waste_share = wasted / (wasted + total_tokens)
        curves[name].append((throughput, done.mean() / 1000))
        print(f"   {name:<11}  {batch_size:5d}   {waste_share:6.0%}   {throughput:12.0f}   "
              f"{1000 / step_time(batch_size):14.1f}   {first.mean() / 1000:12.1f} s   {done.mean() / 1000:10.1f} s")
print("   'wasted' = share of slot-steps spent on requests that had already finished.")
print("   Bigger batches: far more tokens per second in total, fewer per request.")

# --- 3. Reusing a cached prefix ---------------------------------------------------------------
# Every request starts with the same long instructions, then its own short question.
SHARED, OWN, N = 1200, 60, 100
without = N * (SHARED + OWN)                                  # every request reads everything
with_reuse = SHARED + N * OWN                                 # the shared part is read once, its
                                                              # keys and values kept (lesson 65)
print(f"\n3. {N} requests, each = {SHARED} shared instruction tokens + {OWN} tokens of its own")
print(f"   prompt tokens pushed through the model without reuse: {without:,}")
print(f"   with the shared prefix's keys and values reused:      {with_reuse:,}  "
      f"({without / with_reuse:.1f} times fewer)")
print("   Only an identical opening can be reused: change its first token and nothing after it matches.")

# --- Figure: the trade-off ---------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for name, style in [("static", "o--"), ("continuous", "s-")]:
    axes[0].plot(sizes, [t for t, _ in curves[name]], style, label=name)
    axes[1].plot(sizes, [d for _, d in curves[name]], style, label=name)
axes[0].plot(sizes, [1000 / step_time(b) for b in sizes], "k:", label="one request's own speed")
axes[0].set(xlabel="batch size", ylabel="tokens per second", title="Throughput rises with batch size",
            xscale="log", yscale="log")
axes[1].set(xlabel="batch size", ylabel="average seconds to finish", title="Time to finish, burst of 240",
            xscale="log")
for ax in axes:
    ax.set_xticks(sizes)
    ax.set_xticklabels(sizes)
    ax.legend()
plt.tight_layout()
plt.show()
