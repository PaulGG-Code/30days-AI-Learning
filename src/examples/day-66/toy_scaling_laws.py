"""
Lesson 66 Example 2: Scaling laws at toy scale (numpy only)

The method behind published scaling laws, small enough to run in a browser:

  1. train a FAMILY of models of increasing size on increasing amounts of data
  2. write the losses in a grid: one row per model size, one column per number of
     training tokens
  3. fit a straight line on log-log axes (a power law) and extrapolate
  4. check the extrapolation against models that were held back, and see where it fails
  5. for a fixed compute budget (6 * parameters * tokens), find the best split
     between model size and training tokens

The "language" is synthetic: 16 tokens, and the next token depends on the previous
two through a hidden rule. Because we made the rule, we know the lowest loss any
model could reach (the floor). With real text nobody knows that number.

The models are tiny one-hidden-layer language models (lesson 39's design, without
biases), trained with Adam on a single pass over fresh data: every token is seen once.
"""
import numpy as np
import matplotlib.pyplot as plt

V = 16                      # vocabulary size
BATCH = 32
SIZES = (2, 4, 8, 16, 32, 64)                         # hidden units; parameters = 48 * hidden
TOKENS = tuple(2048 * 2 ** i for i in range(6))       # 2,048 ... 65,536 training tokens


def softmax(z):
    exp = np.exp(z - z.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


# --- The hidden rule: next-token probabilities for each of the 256 possible contexts ----------
rule = np.random.default_rng(0)
teacher_logits = (2.0 * rule.normal(0, 1, (1, V, V))          # strong effect of the previous token
                  + 1.0 * rule.normal(0, 1, (V, 1, V))        # weaker effect of the token before it
                  + 1.0 * rule.normal(0, 1, (V, V, V)))       # and of the two together
P = softmax(teacher_logits).reshape(V * V, V)                 # row = context a * 16 + b
FLOOR = float(-(P * np.log(P)).sum(axis=1).mean())            # entropy of the rule: the lowest possible loss
ALL_A, ALL_B = np.divmod(np.arange(V * V), V)                 # every context, for exact evaluation


def train_and_measure(hidden, seed=0):
    """Train one model on a single pass over 65,536 tokens. Return its loss after each amount in TOKENS."""
    init = np.random.default_rng(seed)
    p = {"E_two_back": init.normal(0, 0.5, (V, hidden)), "E_previous": init.normal(0, 0.5, (V, hidden)),
         "W_logits": init.normal(0, 1 / np.sqrt(hidden), (hidden, V))}
    m = {name: np.zeros_like(w) for name, w in p.items()}
    v = {name: np.zeros_like(w) for name, w in p.items()}
    data = np.random.default_rng(100)                         # the same data stream for every model
    cumulative = np.cumsum(P, axis=1)
    losses = []
    for step in range(1, TOKENS[-1] // BATCH + 1):
        a, b = data.integers(0, V, BATCH), data.integers(0, V, BATCH)        # fresh contexts
        target = (data.random(BATCH)[:, None] > cumulative[a * V + b]).sum(axis=1)   # sample the next token
        h = np.tanh(p["E_two_back"][a] + p["E_previous"][b])
        d_logits = softmax(h @ p["W_logits"])
        d_logits[np.arange(BATCH), target] -= 1               # gradient of cross-entropy (lesson 39)
        d_logits /= BATCH
        d_h = (d_logits @ p["W_logits"].T) * (1 - h ** 2)
        g = {"W_logits": h.T @ d_logits, "E_two_back": np.zeros_like(p["E_two_back"]),
             "E_previous": np.zeros_like(p["E_previous"])}
        np.add.at(g["E_two_back"], a, d_h)
        np.add.at(g["E_previous"], b, d_h)
        for name in p:                                        # Adam (lesson 36), one fixed setting for all
            m[name] = 0.9 * m[name] + 0.1 * g[name]
            v[name] = 0.999 * v[name] + 0.001 * g[name] ** 2
            p[name] -= 0.01 * (m[name] / (1 - 0.9 ** step)) / (np.sqrt(v[name] / (1 - 0.999 ** step)) + 1e-8)
        if step * BATCH in TOKENS:
            # Exact loss: average over all 256 contexts, weighted by the rule's own probabilities.
            q = softmax(np.tanh(p["E_two_back"][ALL_A] + p["E_previous"][ALL_B]) @ p["W_logits"])
            losses.append(float(-(P * np.log(q)).sum(axis=1).mean()))
    return losses


def fit_power_law(x, y):
    """Least-squares line through (log x, log y). Returns a function x -> prediction, and the slope."""
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    return (lambda new_x: np.exp(intercept) * np.asarray(new_x, dtype=float) ** slope), slope


# --- 1. The grid -------------------------------------------------------------------------------
n_params = np.array([48 * hidden for hidden in SIZES])
loss = np.array([train_and_measure(hidden) for hidden in SIZES])       # (sizes, token counts)
print(f"Loss of guessing uniformly: log(16) = {np.log(V):.3f}.  Floor (entropy of the rule): {FLOOR:.3f}")
print("\n1. Loss after training, by model size (rows) and training tokens (columns)")
print("   parameters " + "".join(f"{t:>8,}" for t in TOKENS))
for n, row in zip(n_params, loss):
    print(f"   {n:>10,} " + "".join(f"{value:>8.3f}" for value in row))

# --- 2. Fit on the four smallest models, extrapolate to the two largest ---------------------------
print("\n2. Loss against model size at 65,536 tokens: fit the 4 smallest models, predict the 2 largest")
column = loss[:, -1]
naive, slope_naive = fit_power_law(n_params[:4], column[:4])                    # loss itself
excess, slope_excess = fit_power_law(n_params[:4], column[:4] - FLOOR)          # loss above the floor
print(f"   slopes on log-log axes: loss {slope_naive:.2f}, loss above the floor {slope_excess:.2f}")
print("   parameters  measured  line through loss  line through (loss - floor) + floor")
for i in (4, 5):
    print(f"   {n_params[i]:>10,}  {column[i]:>8.3f}  {naive(n_params[i]):>17.3f}"
          f"  {excess(n_params[i]) + FLOOR:>34.3f}")
print(f"   The first line would cross the floor ({FLOOR:.3f}) at about "
      f"{n_params[3] * (FLOOR / column[3]) ** (1 / slope_naive):,.0f} parameters: impossible.")

# --- 3. Same question, but let the data grow with the model ----------------------------------------
print("\n3. Grow model and data together: each step doubles both (4 times the compute)")
diagonal = np.array([loss[i, i] for i in range(len(SIZES))])
together, slope_together = fit_power_law(n_params[:4], diagonal[:4] - FLOOR)
print("   parameters   tokens  measured  predicted from the first 4 steps")
for i in range(len(SIZES)):
    predicted = f"{together(n_params[i]) + FLOOR:>10.3f}" if i >= 4 else "     (fit)"
    print(f"   {n_params[i]:>10,} {TOKENS[i]:>8,}  {diagonal[i]:>8.3f}  {predicted}")

# --- 4. A fixed compute budget: bigger model or more tokens? ----------------------------------------
print("\n4. Fixed compute = 6 * parameters * tokens. Each row: one budget, split in different ways.")
print("   Loss above the floor; * marks the best split.")
print("   compute (FLOPs)" + "".join(f"{'N=' + str(n):>9}" for n in n_params) + "   tokens for the best N")
frontier = []
for budget in range(3, 2 * len(SIZES) - 3):                 # sizes i and token counts j with i + j = budget
    cells, options = [], {}
    for i in range(len(SIZES)):
        j = budget - i
        if 0 <= j < len(TOKENS):
            options[i] = loss[i, j] - FLOOR
    best = min(options, key=options.get)
    for i in range(len(SIZES)):
        mark = "*" if i == best else " "
        cells.append(f"{options[i]:>8.3f}{mark}" if i in options else f"{'-':>8} ")
    compute = 6 * n_params[best] * TOKENS[budget - best]
    frontier.append((compute, options[best], n_params[best]))
    print(f"   {compute:>15,}" + "".join(cells) + f"   {TOKENS[budget - best]:>8,}")
(c0, e0, n0), (c1, e1, n1) = frontier[0], frontier[-1]
slope_compute = np.log(e1 / e0) / np.log(c1 / c0)
print(f"   Compute grew {c1 / c0:.0f} times; the best model grew {n1 / n0:.0f} times, and the best loss above the"
      f" floor fell from {e0:.3f} to {e1:.3f}.")
print(f"   That is a slope of {slope_compute:.2f} on log-log axes: halving the remaining loss costs about"
      f" {2 ** (-1 / slope_compute):.1f} times the compute.")

# --- Figure: the grid on log-log axes, and the size fit that fails ------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for j, tokens in enumerate(TOKENS):
    axes[0].plot(n_params, loss[:, j] - FLOOR, marker="o", label=f"{tokens:,} tokens")
axes[0].set_title("Loss above the floor, by model size")
axes[1].plot(n_params, column - FLOOR, "o-", label="measured, 65,536 tokens")
axes[1].plot(n_params, excess(n_params), "--", label="line fitted to the 4 smallest")
axes[1].plot(n_params, diagonal - FLOOR, "s-", label="measured, data grown with the model")
axes[1].set_title("Extrapolating model size")
for ax in axes:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("parameters")
    ax.set_ylabel("loss - floor")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
