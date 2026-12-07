These exercises practise the arithmetic of running a model: how much memory a conversation holds, what a shared opening saves, and how to write a cache that gives exactly the same answer as the slow way.

## Exercise 1: How many conversations fit on one machine?

A team serves a model with 24 blocks, `d_model = 2048` and 16 attention heads of size 128, storing cached numbers at 2 bytes each. After the weights are loaded, the machine has 48 GB of memory left for key-value caches. A typical conversation is 8,000 tokens long. (a) How many conversations can be held in memory at once? (b) The team is offered a version of the model with grouped-query attention, 4 key/value heads instead of 16. How does the answer change? (c) Users start pasting long documents, and the typical conversation grows to 32,000 tokens. What happens to both answers, and what does this tell you about which resource limits a long-context service?

<details>
<summary>Show answer</summary>

Use the lesson's formula. Each token stores one key and one value in every block, each of `n_kv_heads * head_size` numbers.

**(a)** With ordinary attention, `n_kv_heads * head_size = 16 * 128 = 2048`. Per token: `2 * 24 * 2048 = 98,304` numbers, or 196,608 bytes, about 0.2 MB. For 8,000 tokens: about 1.57 GB per conversation. `48 / 1.57` gives **30 conversations**.

**(b)** With 4 key/value heads, each token stores a quarter as much: about 0.39 GB per conversation, so **about 122 conversations** on the same machine. Nothing else about the hardware changed.

**(c)** At 32,000 tokens every cache is four times larger: 6.3 GB each with ordinary attention, so **7 conversations**; 1.57 GB each with grouped heads, so **30**. Quadrupling the length undid exactly the gain from grouped-query attention.

What it tells you: at these lengths the machine runs out of memory for caches long before anything else. The weights are loaded once and shared, but every conversation needs its own cache, growing with every token read or written. This is why long contexts are expensive to serve even when the arithmetic per token is affordable, and why designs that shrink the cache matter so much in practice. It is also why services limit the context length, and why a service may drop the cache of an idle conversation and rebuild it when the user returns. (A real service's numbers depend on details we have ignored, such as how the memory is managed and how requests are batched, but the proportions hold.)

</details>

## Exercise 2: The shared opening

An application answers questions about one long manual. Every request is the same 6,000-token manual followed by a different question of about 200 tokens, and there are 500 questions a day. (a) Roughly how much prompt-reading work could be saved by keeping the key-value cache of the manual and reusing it? Count token vectors pushed through a block, and count query-key pairs (use `T * T / 2` for a full causal pass over `T` tokens). (b) A developer adds a line with the current date and time at the very top of every prompt. What happens to the saving? (c) Where should the parts of a prompt that change go?

<details>
<summary>Show answer</summary>

**(a)** Without reuse, each request reads 6,200 tokens: `500 * 6,200 = 3,100,000` token vectors through each block, and `500 * 6,200 * 6,200 / 2`, about 9.6 billion, query-key pairs per block and head.

With reuse, the manual is read once (6,000 token vectors, 18 million pairs). Each question then pushes only its own 200 tokens through the blocks. Each of those tokens is compared with the 6,000 cached keys and with about 100 tokens of the question itself on average: `200 * 6,100`, about 1.2 million pairs per question. In total: `6,000 + 500 * 200 = 106,000` token vectors, about **29 times fewer**, and `18 million + 500 * 1.2 million`, about 630 million pairs, about **15 times fewer**.

Note where the remaining work is. The 200 question tokens still have to look at all 6,000 cached keys. The cache removes the cost of recomputing the manual; it does not remove the cost of attending to it.

**(b)** The saving disappears. A cache entry for position `t` is valid only if every token from 0 to `t` is the same as when it was computed, because each position's vectors depend on everything before it. A timestamp at the top changes token 0, so nothing after it can be reused, and every request reads all 6,200 tokens again. The outputs will be correct. Only the bill changes, which is why this mistake is easy to miss.

**(c)** Fixed text first, changing text last: instructions and the manual at the start, then the date, the user's details and the question. The longer the unchanging opening, the more can be reused. The same rule applies inside one conversation: appending to the end keeps the whole cache, while editing an early message throws away everything from the edit onwards.

</details>

## Exercise 3: Write a key-value cache

Open the "Run it" tab and pick `exercise_3_kv_cache.py` from the file list. It has one causal attention head with rotary positions. `attention_full` computes the output for a whole sequence, and the naive loop calls it on every prefix of a 40-token sequence, keeping only the last row each time. Write `attention_step`, which handles one new token using a cache of earlier keys and values. You are done when the largest difference between the naive and cached outputs is below `1e-12`, and the script reports how many times fewer query-key pairs the cached loop compared. Before you run it, work out that ratio by hand for 40 tokens.

<details>
<summary>Show answer</summary>

```python
import numpy as np

rng = np.random.default_rng(0)
D = 16                                            # size of every vector (one head)
W_query, W_key, W_value = (rng.normal(0, 1 / np.sqrt(D), (D, D)) for _ in range(3))


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def rotate(x, positions):
    """RoPE (lesson 64): rotate pair i of every row by angle = position * speed of pair i."""
    size = x.shape[-1]
    angles = np.outer(positions, 10000.0 ** (-np.arange(0, size, 2) / size))
    cos, sin = np.cos(angles), np.sin(angles)
    out = np.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * cos - x[..., 1::2] * sin
    out[..., 1::2] = x[..., 0::2] * sin + x[..., 1::2] * cos
    return out


def attention_full(x):
    """Causal single-head attention over the whole sequence x of shape (T, D)."""
    T = len(x)
    positions = np.arange(T)
    Q, K, V = rotate(x @ W_query, positions), rotate(x @ W_key, positions), x @ W_value
    scores = Q @ K.T / np.sqrt(D)
    scores = np.where(np.triu(np.ones((T, T)), k=1).astype(bool), -1e9, scores)
    return softmax(scores) @ V


def attention_step(x_new, cache):
    """Attention output for ONE new token (x_new has shape (D,)), using and extending the cache."""
    position = len(cache["K"])                                 # tokens seen so far = true position
    q = rotate((x_new @ W_query)[None, :], [position])[0]
    k = rotate((x_new @ W_key)[None, :], [position])
    v = (x_new @ W_value)[None, :]
    cache = {"K": np.concatenate([cache["K"], k]), "V": np.concatenate([cache["V"], v])}
    weights = softmax(cache["K"] @ q / np.sqrt(D))             # one row of scores: no mask needed
    return weights @ cache["V"], cache


T = 40
x = rng.normal(0, 1, (T, D))                      # stands in for 40 token vectors

# The naive way: recompute everything for every prefix, keep the last row.
naive = np.array([attention_full(x[:t + 1])[-1] for t in range(T)])
naive_pairs = sum((t + 1) ** 2 for t in range(T))

# The cached way: one token at a time.
cache = {"K": np.zeros((0, D)), "V": np.zeros((0, D))}
cached, cached_pairs = [], 0
for t in range(T):
    out, cache = attention_step(x[t], cache)
    cached.append(out)
    cached_pairs += len(cache["K"])
cached = np.array(cached)

print(f"largest difference between naive and cached outputs: {np.abs(naive - cached).max():.1e}")
saving = f"{naive_pairs / cached_pairs:.1f} times fewer" if cached_pairs else "nothing cached yet"
print(f"query-key pairs compared: naive {naive_pairs:,}, cached {cached_pairs:,} ({saving})")
print(f"cache holds keys {cache['K'].shape} and values {cache['V'].shape}:"
      f" {cache['K'].size + cache['V'].size:,} numbers")
```

Output:

```text
largest difference between naive and cached outputs: 0.0e+00
query-key pairs compared: naive 22,140, cached 820 (27.0 times fewer)
cache holds keys (40, 16) and values (40, 16): 1,280 numbers
```

The outputs agree to rounding error, which is the only acceptable result for a cache. The naive loop compares `1 + 4 + 9 + ... + 1600 = 22,140` pairs (a full table for every prefix), the cached loop `1 + 2 + ... + 40 = 820` (one row for every token): 27 times fewer at 40 tokens, and the ratio keeps growing with length.

Three details in the solution are worth a second look. The position is `len(cache["K"])`, the number of tokens seen before this one; using 0 would rotate every token as if it stood at the start, and the outputs would be wrong with no error raised. The key is rotated *before* it is stored, so it never needs rotating again. And no mask is needed: the cache holds positions up to and including the new one, so there is no future to hide.

</details>

## Exercise 4: A cache for a sliding window

Open the "Run it" tab and pick `exercise_4_sliding_window_cache.py`. This extends exercise 3. The attention head now uses a sliding window of 8: each position sees itself and the 7 positions before it, so the cache never needs more than 8 entries. Write `attention_step` for this bounded cache. There is a trap: once old entries are dropped, the length of the cache no longer tells you the new token's position, so the cache carries a counter, `cache["seen"]`. You are done when the largest difference from `attention_full(x, WINDOW)` is below `1e-12` over 200 tokens and the cache length stays at 8. What does the last line of the output tell you?

<details>
<summary>Show answer</summary>

```python
import numpy as np

rng = np.random.default_rng(0)
D = 16
WINDOW = 8                                        # each position sees itself and the 7 before it
W_query, W_key, W_value = (rng.normal(0, 1 / np.sqrt(D), (D, D)) for _ in range(3))


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def rotate(x, positions):
    """RoPE (lesson 64): rotate pair i of every row by angle = position * speed of pair i."""
    size = x.shape[-1]
    angles = np.outer(positions, 10000.0 ** (-np.arange(0, size, 2) / size))
    cos, sin = np.cos(angles), np.sin(angles)
    out = np.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * cos - x[..., 1::2] * sin
    out[..., 1::2] = x[..., 0::2] * sin + x[..., 1::2] * cos
    return out


def attention_full(x, window):
    """Causal single-head attention in which position i sees only positions i - window + 1 .. i."""
    T = len(x)
    positions = np.arange(T)
    Q, K, V = rotate(x @ W_query, positions), rotate(x @ W_key, positions), x @ W_value
    i, j = positions[:, None], positions[None, :]
    scores = np.where((j > i) | (i - j >= window), -1e9, Q @ K.T / np.sqrt(D))
    return softmax(scores) @ V


def attention_step(x_new, cache, window):
    """One new token against a cache that never holds more than `window` keys and values."""
    position = cache["seen"]                                   # NOT len(cache["K"]): old entries are dropped
    q = rotate((x_new @ W_query)[None, :], [position])[0]
    k = rotate((x_new @ W_key)[None, :], [position])
    v = (x_new @ W_value)[None, :]
    K = np.concatenate([cache["K"], k])[-window:]              # append, then keep the newest `window`
    V = np.concatenate([cache["V"], v])[-window:]
    weights = softmax(K @ q / np.sqrt(D))
    return weights @ V, {"K": K, "V": V, "seen": position + 1}


T = 200
x = rng.normal(0, 1, (T, D))
reference = attention_full(x, WINDOW)

cache = {"K": np.zeros((0, D)), "V": np.zeros((0, D)), "seen": 0}
outputs, sizes, pairs = [], [], 0
for t in range(T):
    out, cache = attention_step(x[t], cache, WINDOW)
    outputs.append(out)
    sizes.append(len(cache["K"]))
    pairs += len(cache["K"])

print(f"largest difference from windowed attention over the whole sequence: "
      f"{np.abs(np.array(outputs) - reference).max():.1e}")
print(f"cache length after tokens 1, 5, 8, 50, 200: {[sizes[t - 1] for t in (1, 5, 8, 50, 200)]}")
print(f"numbers held at the end: {cache['K'].size + cache['V'].size} "
      f"(an unbounded cache would hold {2 * T * D:,})")
print(f"query-key pairs compared for {T} tokens: {pairs:,} "
      f"(an unbounded cache: {T * (T + 1) // 2:,})")

full = attention_full(x, T)                       # a window as long as the sequence = ordinary attention
moved = np.abs(reference - full).max(axis=1)
print(f"first position where the window changes the output: {int(np.flatnonzero(moved > 1e-9)[0])}")
```

Output:

```text
largest difference from windowed attention over the whole sequence: 4.4e-16
cache length after tokens 1, 5, 8, 50, 200: [1, 5, 8, 8, 8]
numbers held at the end: 256 (an unbounded cache would hold 6,400)
query-key pairs compared for 200 tokens: 1,572 (an unbounded cache: 20,100)
first position where the window changes the output: 8
```

The bounded cache gives exactly the windowed attention's output while holding 256 numbers instead of 6,400, and that number would stay at 256 for a sequence of a million tokens. The work per token is constant too: 1,572 pairs for 200 tokens against 20,100.

The trap is the position. If you write `position = len(cache["K"])` as in exercise 3, everything is right for the first 8 tokens and wrong from then on, because the cache length sticks at 8 while the true position keeps growing. With rotary positions the mistake matters: the new query would be rotated as if it stood at position 8 while the stored keys carry the rotations of their true positions, which are in the hundreds by the end, so the offsets between them are wrong.

The last line shows the price. Up to position 7 the window covers everything, and windowed and full attention agree. From position 8 onwards the outputs differ, because the head can no longer see the earliest tokens. In a single layer that information is simply gone. In a stack, as the lesson's reach test showed, it can still arrive second-hand through the positions in between.

</details>
