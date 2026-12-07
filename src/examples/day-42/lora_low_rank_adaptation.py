"""
Lesson 42 Example 1: LoRA, low-rank adaptation, from scratch (numpy only)

A "pretrained" model is adapted to a new task in three ways:

  1. train nothing     use the pretrained weights as they are
  2. train everything  full fine-tuning: every weight may change
  3. LoRA              freeze the weights W and learn only a small update B @ A

The model is one weight matrix W (40 outputs x 60 inputs = 2,400 weights), the same
kind of object that sits inside every attention and feed-forward layer of a transformer.
We only have 120 examples of the new task, as is typical for fine-tuning.
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
d_in, d_out = 60, 40

# --- Task A and the "pretrained" model ------------------------------------------------
W_task_a = rng.normal(0, 1 / np.sqrt(d_in), (d_out, d_in))        # the true rule behind task A
X_a = rng.normal(size=(2000, d_in))                                # plenty of task-A data
Y_a = X_a @ W_task_a.T + rng.normal(0, 0.1, (2000, d_out))
W_pretrained = np.linalg.lstsq(X_a, Y_a, rcond=None)[0].T          # fit by least squares

# --- Task B: the same rule, shifted -----------------------------------------------------
# The shift touches every weight, but it is "approximately low rank": it is a sum of
# 40 simple patterns whose strengths fall off quickly (3.0, 1.8, 1.08, ...), so a few
# patterns carry most of it. LoRA rests on the observation that the changes needed to
# adapt large pretrained models often look like this.
U, _ = np.linalg.qr(rng.normal(size=(d_out, d_out)))
V, _ = np.linalg.qr(rng.normal(size=(d_in, d_out)))
strengths = 3.0 * 0.6 ** np.arange(d_out)
W_task_b = W_task_a + (U * strengths) @ V.T


def task_b_data(n):
    X = rng.normal(size=(n, d_in))
    return X, X @ W_task_b.T + rng.normal(0, 0.1, (n, d_out))


X_train, Y_train = task_b_data(120)       # the small fine-tuning set
X_test, Y_test = task_b_data(2000)        # held out, to judge every method


def error(W, X, Y):
    """Mean squared error of the model y = W x."""
    return ((X @ W.T - Y) ** 2).mean()


def gradient_wrt_weights(W):
    """Gradient of the training error with respect to the full weight matrix W."""
    return 2 * (X_train @ W.T - Y_train).T @ X_train / Y_train.size


def adam(params, gradients, steps=500, lr=0.01):
    """A minimal Adam optimiser (lesson 41). Updates the arrays in `params` in place."""
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        for i, grad in enumerate(gradients()):
            m[i] = 0.9 * m[i] + 0.1 * grad
            v[i] = 0.999 * v[i] + 0.001 * grad ** 2
            params[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)


print(f"The weight matrix has {d_out} x {d_in} = {W_pretrained.size} weights.")
print(f"Fine-tuning examples: {len(X_train)}. Test examples: {len(X_test)}.\n")

# --- 1. Train nothing ----------------------------------------------------------------------
frozen_error = error(W_pretrained, X_test, Y_test)

# --- 2. Train everything (full fine-tuning) --------------------------------------------------
W_full = W_pretrained.copy()
adam([W_full], lambda: [gradient_wrt_weights(W_full)])
full_error = error(W_full, X_test, Y_test)


# --- 3. LoRA: freeze W, learn B @ A ------------------------------------------------------------
def train_lora(rank):
    A = rng.normal(0, 1 / np.sqrt(d_in), (rank, d_in))   # small random numbers
    B = np.zeros((d_out, rank))                          # zeros: B @ A = 0, so we START at the pretrained model

    def gradients():
        G = gradient_wrt_weights(W_pretrained + B @ A)   # how the error wants the weights to change
        return [G @ A.T, B.T @ G]                        # chain rule: the share of B, the share of A

    adam([B, A], gradients)                              # W_pretrained itself is never touched
    return B, A


results = []
for rank in (1, 2, 4, 8, 16):
    B, A = train_lora(rank)
    results.append((rank, B.size + A.size, error(W_pretrained + B @ A, X_test, Y_test)))

noise_floor = error(W_task_b, X_test, Y_test)     # the best any model can do: the noise in the data
print("Method                trainable weights   share of W   test error   gap closed")
print(f"train nothing         {0:>17}   {0:>9.1%}   {frozen_error:>10.4f}   {0:>9.0%}")
for rank, n_params, test_error in results:
    closed = (frozen_error - test_error) / (frozen_error - noise_floor)
    print(f"LoRA, rank {rank:<2}         {n_params:>17}   {n_params / W_pretrained.size:>9.1%}   "
          f"{test_error:>10.4f}   {closed:>9.0%}")
closed = (frozen_error - full_error) / (frozen_error - noise_floor)
print(f"train everything      {W_pretrained.size:>17}   {1:>9.1%}   {full_error:>10.4f}   {closed:>9.0%}")
print(f"(noise floor: no model can score below about {noise_floor:.4f} on this test set)")

# --- Why does a small rank work? Look at what full fine-tuning actually changed -----------------
singular_values = np.linalg.svd(W_full - W_pretrained, compute_uv=False)
print("\nStrength of each independent direction in the full fine-tuning update (largest first):")
print("  ", " ".join(f"{s:.2f}" for s in singular_values[:10]), "...")
print("  A few directions carry most of the change. LoRA learns only those.")
print("  Full fine-tuning also spent 120 examples on 2,400 weights, and fitted some noise:")
print(f"  its training error is {error(W_full, X_train, Y_train):.4f}, well below the noise floor.")

# --- Merging: the adapter costs nothing at prediction time -----------------------------------------
B, A = train_lora(4)
W_merged = W_pretrained + B @ A                       # fold the update into one ordinary matrix
two_step = X_test @ W_pretrained.T + (X_test @ A.T) @ B.T
difference = np.abs(X_test @ W_merged.T - two_step).max()
print(f"\nMerged weights vs. base + adapter: largest difference in any prediction = {difference:.1e}")
print(f"Storage for this task: {B.size + A.size} numbers (the adapter) instead of {W_merged.size}.")

# --- Figure ---------------------------------------------------------------------------------------
ranks = [r for r, _, _ in results]
plt.figure(figsize=(7, 4))
plt.plot(range(len(ranks)), [e for _, _, e in results], "o-", label="LoRA")
plt.axhline(frozen_error, color="gray", linestyle=":", label="train nothing")
plt.axhline(full_error, color="tab:red", linestyle="--", label="train everything (2,400 weights)")
plt.xticks(range(len(ranks)), [f"rank {r}\n{n} weights" for r, n, _ in results])
plt.yscale("log")
plt.ylabel("test error on task B (log scale)")
plt.title("A small low-rank update closes most of the gap")
plt.legend()
plt.tight_layout()
plt.show()
