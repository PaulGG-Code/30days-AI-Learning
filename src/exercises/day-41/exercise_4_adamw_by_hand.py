"""
Lesson 41, Exercise 4: AdamW by hand, with the lesson's learning-rate schedule

A small regression problem whose three inputs live on very different scales.
Plain gradient descent has ONE learning rate for all weights, and no single value
works: too small for some weights, too large for others. AdamW gives every weight
its own step size.

The script runs as it is: the gradient-descent rows are real, and the two AdamW rows
show the starting loss (13.400) because the update is not written yet. Fill in the TODO.
"""
import numpy as np

rng = np.random.default_rng(0)
np.set_printoptions(suppress=True)

# A small regression problem whose three inputs live on very different scales,
# so the three weights receive gradients of very different sizes.
n = 200
X = rng.normal(size=(n, 3)) * np.array([1.0, 30.0, 0.05])
true_w = np.array([2.0, -0.1, 8.0])
y = X @ true_w + rng.normal(0, 0.1, n)

total_steps, warmup_steps = 300, 20


def loss_and_grad(w):
    error = X @ w - y
    return (error ** 2).mean(), 2 * X.T @ error / n


def learning_rate_at(step, max_lr, min_lr):
    """The lesson's schedule: linear warmup, then cosine decay."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + np.cos(np.pi * progress))


def train_sgd(lr):
    w = np.zeros(3)
    with np.errstate(over="ignore", invalid="ignore"):   # a diverging run overflows; keep it quiet
        for step in range(total_steps):
            _, grad = loss_and_grad(w)
            w = w - lr * grad
        return w, loss_and_grad(w)[0]


def train_adamw(max_lr, use_schedule, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01):
    w = np.zeros(3)
    m = np.zeros(3)        # running average of the gradient (its recent direction)
    v = np.zeros(3)        # running average of the squared gradient (its recent size)
    for step in range(total_steps):
        _, grad = loss_and_grad(w)
        lr = learning_rate_at(step, max_lr, max_lr / 10) if use_schedule else max_lr
        # TODO: write the AdamW update for this step. Five lines:
        #   1. m = beta1 * m + (1 - beta1) * grad            (running average of the gradient)
        #   2. v = beta2 * v + (1 - beta2) * grad ** 2       (running average of its square)
        #   3. m_hat = m / (1 - beta1 ** (step + 1))         (bias correction, because m and v
        #      v_hat = v / (1 - beta2 ** (step + 1))          start at zero)
        #   4. w = w - lr * m_hat / (np.sqrt(v_hat) + eps)   (each weight gets its own step size)
        #   5. w = w - lr * weight_decay * w                 (decoupled weight decay)
        pass   # placeholder: the weights never change
    return w


print("Gradient at the start, one number per weight:", loss_and_grad(np.zeros(3))[1].round(2))
print(f"Loss with all weights at zero: {loss_and_grad(np.zeros(3))[0]:.3f}\n")

print("Plain gradient descent, one learning rate for every weight:")
for lr in (0.0001, 0.001, 0.002, 0.003):
    w, loss = train_sgd(lr)
    if np.isfinite(loss) and loss < 1e6:
        print(f"  lr {lr:<7} final loss {loss:7.3f}   weights {w.round(2)}")
    else:
        print(f"  lr {lr:<7} diverged (the loss grew without limit)")

print("\nAdamW, constant learning rate 0.3:")
w = train_adamw(0.3, use_schedule=False)
print(f"  final loss {loss_and_grad(w)[0]:7.3f}   weights {w.round(2)}")

print("\nAdamW, warmup + cosine decay from 0.3 down to 0.03:")
w = train_adamw(0.3, use_schedule=True)
print(f"  final loss {loss_and_grad(w)[0]:7.3f}   weights {w.round(2)}")
print(f"\nTrue weights: {true_w}   (the noise in y puts a floor of about 0.01 under the loss)")
