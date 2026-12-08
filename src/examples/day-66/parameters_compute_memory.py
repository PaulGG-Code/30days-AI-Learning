"""
Lesson 66 Example 1: From a model's shape to its cost (plain arithmetic)

Three questions that can be answered before any training starts:

  1. how many parameters does a model of this shape have?        (lesson 63's formula)
  2. roughly how much computing does it take to train?           (the "6 * N * D" rule)
  3. how much memory do the weights need, at different precisions? (lesson 42)

and one that follows from them:

  4. which other shapes have the same number of parameters?      (depth against width)

Everything here is an estimate. The rule of thumb in part 2 is derived for one
matrix in the file, so that you can see where the 6 comes from and what it ignores.
"""
import numpy as np

# --- 1. Parameters ---------------------------------------------------------------------------
def count_parameters(vocab_size, d_model, n_blocks):
    """Modern-style model (lesson 63): tied embedding, rotary positions, no biases."""
    d = d_model
    return {"embedding": vocab_size * d,
            "blocks": n_blocks * (4 * d * d + 3 * d * (8 * d // 3)),     # attention + gated feed-forward
            "normalisation": (2 * n_blocks + 1) * d}


shapes = {"small": (32_000, 512, 8), "medium": (32_000, 1536, 16), "large": (32_000, 4096, 32)}
totals = {}
print("1. Parameters of three shapes (vocabulary 32,000)")
print("   name    d_model  blocks      parameters  of which in blocks")
for name, (vocab_size, d_model, n_blocks) in shapes.items():
    count = count_parameters(vocab_size, d_model, n_blocks)
    totals[name] = sum(count.values())
    print(f"   {name:<7} {d_model:>7}  {n_blocks:>6}  {totals[name]:>14,}  {100 * count['blocks'] / totals[name]:>17.1f}%")

# --- 2. Training compute: where "6 * N * D" comes from -----------------------------------------
# One matrix W with d_in rows and d_out columns has N = d_in * d_out parameters. For ONE token:
#   forward   y = x @ W            N multiplications + N additions            = 2 N operations
#   backward  dW = outer(x, dy)    N multiplications, N additions into the batch total
#             dx = dy @ W.T        N multiplications + N additions            = 4 N operations
# Total: about 6 operations per parameter per training token. Check it by counting on real shapes:
d_in, d_out = 512, 1365
x, W, dy = np.ones(d_in), np.ones((d_in, d_out)), np.ones(d_out)
forward_ops = 2 * (x @ W).size * d_in                      # each of d_out outputs: d_in multiply-adds
backward_ops = 2 * np.outer(x, dy).size + 2 * (dy @ W.T).size * d_out
print("\n2. Operations for one token through one matrix of shape", W.shape)
print(f"   parameters N = {W.size:,};  forward {forward_ops:,} = {forward_ops // W.size} N;"
      f"  backward {backward_ops:,} = {backward_ops // W.size} N;  together {(forward_ops + backward_ops) // W.size} N")

print("\n   Training compute = 6 * N * D floating-point operations (FLOPs), for D training tokens")
print("   name      parameters N    D = 1 billion tokens   D = 100 billion tokens   days at 10^15 FLOPs/s")
for name, n in totals.items():
    small_run, big_run = 6 * n * 1e9, 6 * n * 1e11
    print(f"   {name:<7} {n:>14,}  {small_run:>22.1e}  {big_run:>23.1e}  {big_run / 1e15 / 86400:>22.1f}")
print("   (10^15 operations per second is a round number for illustration, not a real machine.)")
print("   Generating text needs only the forward pass: about 2 * N operations per token.")

# What the rule glosses over. Looking a token up in the embedding table costs nothing, but the
# tied table is used again as the output matrix (lesson 63), and that is a real multiplication.
# Attention's table of scores costs extra, and grows with the sequence length T (lesson 65).
vocab_size, d_model, n_blocks = shapes["small"]
count = count_parameters(vocab_size, d_model, n_blocks)
rule = 2 * totals["small"]
matrices = 2 * count["blocks"] + 2 * count["embedding"]         # blocks + output layer
print("\n   The rule against a more careful count: small model, forward pass, operations per token")
print(f"   rule: 2 * N                                    {rule:>12,}")
print(f"   block matrices + output layer                  {matrices:>12,}")
for T in (512, 4096):
    score_tables = n_blocks * 2 * d_model * T                   # 2 * d * T * T per block, shared by T tokens
    print(f"   ... + attention score tables at T = {T:<5}       {matrices + score_tables:>12,}"
          f"   ({(matrices + score_tables) / rule:.2f} times the rule)")

# --- 3. Memory for the weights -------------------------------------------------------------------
print("\n3. Memory to hold the weights, by bits per weight")
print("   name       32-bit     16-bit      8-bit      4-bit    while training (32-bit, Adam)")
for name, n in totals.items():
    sizes = "".join(f"{n * bits / 8 / 1e9:>8.2f} GB" for bits in (32, 16, 8, 4))
    # Training holds the weights, their gradients, and Adam's two running averages: 4 numbers each.
    print(f"   {name:<7}{sizes}    {4 * n * 4 / 1e9:>8.2f} GB + activations")

# --- 4. Many shapes, one parameter count ----------------------------------------------------------
budget = sum(count_parameters(32_000, 1536, 16)[group] for group in ("blocks", "normalisation"))
print(f"\n4. Shapes whose blocks hold about {budget / 1e6:.0f} million parameters (12 * n_blocks * d_model^2)")
print("   blocks  d_model  parameters in blocks  embedding for 32,000 tokens  sub-layers in sequence")
for n_blocks in (1, 4, 16, 64, 256):
    d_model = int(round(np.sqrt(budget / (12 * n_blocks)) / 8)) * 8          # nearest multiple of 8
    count = count_parameters(32_000, d_model, n_blocks)
    print(f"   {n_blocks:>6}  {d_model:>7}  {count['blocks']:>20,}  {count['embedding']:>27,}  {2 * n_blocks:>22}")

# --- 5. If parameters and tokens should grow together ----------------------------------------------
# Compute C = 6 * N * D. If the best D is proportional to N, then N and D each grow with sqrt(C).
print("\n5. If the best number of training tokens is proportional to the model size:")
for factor in (1, 4, 100, 10_000):
    print(f"   compute x {factor:>6,}  ->  parameters x {np.sqrt(factor):>5.0f},  tokens x {np.sqrt(factor):>5.0f}")
