"""
Lesson 42, Exercise 3: LoRA by hand

A pretrained weight matrix (20 x 30 = 600 weights) must be adapted to a new task
from 80 examples. You will do it the LoRA way: leave the matrix frozen and train
only two thin matrices, B (20 x 2) and A (2 x 30), whose product is added to it.

The script runs as it is, but nothing is learned yet: the error after "training"
equals the error before. Fill in the TODOs.
"""
import numpy as np

rng = np.random.default_rng(1)
d_in, d_out, rank = 30, 20, 2

# A "pretrained" weight matrix, and a new task whose true weights differ by a rank-2 shift.
W_pretrained = rng.normal(0, 1 / np.sqrt(d_in), (d_out, d_in))
shift = rng.normal(size=(d_out, 2)) @ rng.normal(size=(2, d_in)) / np.sqrt(d_in)
W_new_task = W_pretrained + shift


def new_task_data(n):
    X = rng.normal(size=(n, d_in))
    return X, X @ W_new_task.T + rng.normal(0, 0.1, (n, d_out))


X_train, Y_train = new_task_data(80)
X_test, Y_test = new_task_data(1000)


def error(W, X, Y):
    return ((X @ W.T - Y) ** 2).mean()


def gradient_wrt_weights(W):
    """Gradient of the training error with respect to a full weight matrix W."""
    return 2 * (X_train @ W.T - Y_train).T @ X_train / Y_train.size


def adam(params, gradients, steps=400, lr=0.01):
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        for i, grad in enumerate(gradients()):
            m[i] = 0.9 * m[i] + 0.1 * grad
            v[i] = 0.999 * v[i] + 0.001 * grad ** 2
            params[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)


def train_lora(A, B):
    def gradients():
        # TODO 1: the model's effective weights are the frozen matrix plus the low-rank update.
        #         Replace the line below by: W_effective = W_pretrained + B @ A
        W_effective = W_pretrained
        G = gradient_wrt_weights(W_effective)       # how the error wants the full matrix to change
        # TODO 2: pass that on to B and A with the chain rule. The gradient for B is G @ A.T,
        #         the gradient for A is B.T @ G. Return them in the same order as [B, A] below.
        return [np.zeros_like(B), np.zeros_like(A)]   # placeholder: nothing is learned

    adam([B, A], gradients)
    # TODO 3: return the MERGED weights, W_pretrained + B @ A, instead of the pretrained ones.
    return W_pretrained


print(f"Pretrained model on the new task: test error {error(W_pretrained, X_test, Y_test):.4f}")

A = rng.normal(0, 1 / np.sqrt(d_in), (rank, d_in))   # small random numbers
B = np.zeros((d_out, rank))                          # zeros, so training starts at the pretrained model
W_before = W_pretrained.copy()
W_merged = train_lora(A, B)
print(f"After LoRA with rank {rank}:           test error {error(W_merged, X_test, Y_test):.4f}")
print(f"Trainable numbers: {A.size + B.size} (A: {A.size}, B: {B.size}) instead of {W_pretrained.size}")
print("Pretrained weights left untouched:", bool((W_pretrained == W_before).all()))

two_step = X_test @ W_pretrained.T + (X_test @ A.T) @ B.T
print(f"Merged vs. base + adapter, largest difference: {np.abs(X_test @ W_merged.T - two_step).max():.1e}")

# TODO 4 (after the rest works): what if A starts at zero as well as B? The lines below try it.
#         Predict the result before you run it, then explain it using the two gradient formulas.
A0, B0 = np.zeros((rank, d_in)), np.zeros((d_out, rank))
W_stuck = train_lora(A0, B0)
print(f"\nWith A and B both starting at zero: test error {error(W_stuck, X_test, Y_test):.4f}")
print("Largest entry of A and of B after training:", np.abs(A0).max(), np.abs(B0).max())
