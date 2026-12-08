"""
Lesson 67 Example: What fits in memory, and what 16 bits can and cannot hold

Five small experiments, all in numpy:

  1. A matrix multiplication is thousands of independent multiply-adds.
  2. A memory estimator for training a transformer: weights, gradients,
     optimiser state and the activations kept for backpropagation.
  3. Floating-point formats: 32-bit, 16-bit and a simulated bfloat16.
  4. Why a long sum of small numbers loses precision.
  5. Mixed precision: compute in 16 bits, keep a 32-bit master copy of the
     weights, and scale the loss so that small gradients survive.

The estimator in part 2 is an ESTIMATE made by counting arrays. A real
framework differs by a modest factor, so always measure before you trust it.
"""
import numpy as np

# --- 1. One matrix multiplication = many independent multiply-adds ------------------
rng = np.random.default_rng(0)
A = rng.normal(size=(64, 48))
B = rng.normal(size=(48, 32))
C = A @ B                                        # 64 x 32 results

# Each cell of C is its own little sum and needs nothing from any other cell,
# so the cells can be computed in any order, or all at the same time.
C_shuffled = np.zeros_like(C)
cells = [(i, j) for i in range(64) for j in range(32)]
for k in np.random.default_rng(1).permutation(len(cells)):
    i, j = cells[k]
    C_shuffled[i, j] = np.sum(A[i, :] * B[:, j])        # 48 multiply-adds

print("1. A 64x48 matrix times a 48x32 matrix")
print(f"   {C.size} output cells x 48 multiply-adds each = {C.size * 48:,} multiply-adds")
print(f"   computed cell by cell in a random order, largest difference from A @ B: "
      f"{np.abs(C - C_shuffled).max():.1e}")


# --- 2. A memory estimator for training ---------------------------------------------
def count_parameters(cfg):
    """Number of weights in a GPT-style transformer (lesson 40's blocks)."""
    d, layers, vocab, context = cfg["d_model"], cfg["n_layers"], cfg["vocab"], cfg["context"]
    embeddings = vocab * d + context * d         # token table + position table
    attention = 4 * d * d + 4 * d                # query, key, value, output (+ biases)
    mlp = 2 * 4 * d * d + 4 * d + d              # d -> 4d -> d (+ biases)
    norms = 2 * 2 * d                            # two layer norms per block
    final_norm = 2 * d                           # the output layer reuses the token table
    return embeddings + layers * (attention + mlp + norms) + final_norm


def activation_numbers(cfg, batch, seq_len, checkpointing=False):
    """Numbers kept from the forward pass so that the backward pass can run."""
    d, layers, heads, vocab = cfg["d_model"], cfg["n_layers"], cfg["n_heads"], cfg["vocab"]
    tokens = batch * seq_len
    # Per token, per block: about 16 arrays of width d (2 normed inputs, queries,
    # keys and values, 2 for the attention output, 8 for the 4d-wide MLP layer
    # before and after its activation, 1 for the MLP output), plus two rows of
    # attention scores per head (before and after the softmax).
    per_block = tokens * (16 * d + 2 * heads * seq_len)
    logits = 2 * tokens * vocab                  # logits and probabilities
    if checkpointing:
        # Keep only each block's input; rebuild one block at a time when needed.
        return layers * tokens * d + per_block + logits
    return layers * per_block + logits


def training_memory(cfg, batch, seq_len, weight_bytes=4, activation_bytes=4,
                    optimiser_copies=2, checkpointing=False):
    """Bytes needed for one training step, split by what occupies them."""
    n = count_parameters(cfg)
    return {
        "weights": n * weight_bytes,
        "gradients": n * weight_bytes,
        "optimiser state": n * weight_bytes * optimiser_copies,   # Adam: 2 copies
        "activations": activation_numbers(cfg, batch, seq_len, checkpointing) * activation_bytes,
    }


GB = 1024 ** 3
config = {"d_model": 768, "n_layers": 12, "n_heads": 12, "vocab": 50257, "context": 1024}
print(f"\n2. A 12-layer transformer, 768 wide: {count_parameters(config) / 1e6:.1f} million weights")
memory = training_memory(config, batch=8, seq_len=1024)
print("   Training with Adam, batch 8, sequences of 1024 tokens, 32-bit numbers:")
for name, size in memory.items():
    print(f"   {name:<16}{size / GB:6.2f} GB")
print(f"   {'total':<16}{sum(memory.values()) / GB:6.2f} GB")

print("\n   Total for other settings (GB):")
settings = [
    ("batch 8, length 1024 (as above)", dict(batch=8, seq_len=1024)),
    ("batch 16, length 1024", dict(batch=16, seq_len=1024)),
    ("batch 8, length 2048", dict(batch=8, seq_len=2048)),
    ("batch 8, 16-bit activations", dict(batch=8, seq_len=1024, activation_bytes=2)),
    ("batch 8, gradient checkpointing", dict(batch=8, seq_len=1024, checkpointing=True)),
    ("batch 1, length 1024", dict(batch=1, seq_len=1024)),
]
for label, kwargs in settings:
    total = sum(training_memory(config, **kwargs).values())
    print(f"   {label:<34}{total / GB:6.1f}")


# --- 3. Floating-point formats ------------------------------------------------------
def to_bfloat16(x):
    """Simulate bfloat16: keep the top 16 bits of a float32 (rounded), zero the rest."""
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x8000)) & np.uint32(0xFFFF0000)).view(np.float32)


print("\n3. The same numbers in three formats")
print(f"   {'value':<12}{'float32':>14}{'float16':>14}{'bfloat16 (simulated)':>24}")
with np.errstate(over="ignore"):                 # float16 overflow is the point here
    for value in [0.1, 1.001, 1234.567, 70000.0, 1e-10]:
        f32, f16 = np.float32(value), np.float16(value)
        bf16 = to_bfloat16(value)
        print(f"   {value:<12g}{f32:>14.9g}{f16:>14.9g}{float(bf16):>24.9g}")
for name, dtype in [("float32", np.float32), ("float16", np.float16)]:
    info = np.finfo(dtype)
    print(f"   {name}: largest {float(info.max):.3g}, smallest full-precision {float(info.tiny):.3g}, "
          f"gap between 1 and the next number {float(info.eps):.3g}")

# --- 4. A long sum of small numbers -------------------------------------------------
print("\n4. Adding 0.01 ten thousand times (the true answer is 100)")
for name, dtype in [("float32", np.float32), ("float16", np.float16)]:
    total = dtype(0)
    for _ in range(10_000):
        total = dtype(total + dtype(0.01))       # running total kept in this format
    print(f"   running total in {name}: {float(total):.4f}")
big, small = np.float16(32.0), np.float16(0.01)
print(f"   in float16, 32 + 0.01 = {float(np.float16(big + small))}: near 32 the gap between "
      f"neighbouring numbers is {float(np.spacing(big))}")

# --- 5. Mixed precision on a small regression ---------------------------------------
rng = np.random.default_rng(2)
N, D = 4096, 8
X = rng.normal(size=(N, D)).astype(np.float32)
true_w = (0.003 * rng.normal(size=D)).astype(np.float32)      # small targets, small gradients
y = X @ true_w
start_loss = float(np.mean(y.astype(np.float64) ** 2))       # loss with all weights at 0


def train(weight_dtype, compute_dtype, loss_scale=1.0, steps=300, lr=0.05):
    """Gradient descent on mean squared error. Returns final loss / starting loss."""
    w = np.zeros(D, dtype=weight_dtype)          # the master copy of the weights
    Xc, yc = X.astype(compute_dtype), y.astype(compute_dtype)
    factor = compute_dtype(loss_scale * 2.0 / N)  # d(scaled loss)/d(prediction) = factor * error
    for _ in range(steps):
        wc = w.astype(compute_dtype)             # low-precision copy for the arithmetic
        error = Xc @ wc - yc                     # forward pass, in the compute format
        grad = Xc.T @ (factor * error)           # backward pass, in the compute format
        grad = grad.astype(np.float32) / np.float32(loss_scale)     # unscale in 32 bits
        w = (w - (lr * grad).astype(weight_dtype)).astype(weight_dtype)
    final = float(np.mean((X.astype(np.float64) @ w.astype(np.float64) - y) ** 2))
    return final / start_loss


print("\n5. The same 300 training steps, five ways (final loss as a fraction of the starting loss)")
runs = [
    ("32-bit everywhere", np.float32, np.float32, 1.0),
    ("16-bit everywhere", np.float16, np.float16, 1.0),
    ("16-bit compute, 32-bit master weights", np.float32, np.float16, 1.0),
    ("16-bit compute, 32-bit master, loss x 1024", np.float32, np.float16, 1024.0),
    ("16-bit compute, 32-bit master, loss x 2**24", np.float32, np.float16, 2.0 ** 24),
]
with np.errstate(over="ignore", invalid="ignore"):          # the last run overflows on purpose
    for label, weight_dtype, compute_dtype, scale in runs:
        print(f"   {label:<46}{train(weight_dtype, compute_dtype, scale):.1e}")
signal = np.float32(2 * 5e-5 / N)                # the backward signal for an error of 0.00005
print(f"   why scaling helps: an error of 0.00005 sends back {float(signal):.1e}. The smallest "
      f"positive float16 is {float(np.float16(6e-8)):.1e},")
print(f"   so float16 stores it as {float(np.float16(signal)):.1e}. Multiplied by 1024 first, "
      f"it is stored as {float(np.float16(signal * 1024)):.3e} (exact: {float(signal) * 1024:.3e}).")
