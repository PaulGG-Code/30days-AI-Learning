"""
Lesson 56: what happens to a signal on its way through 32 layers

A network 32 layers deep and 64 units wide looks at a batch of 8x8 digits.
We do not train anything here. We only MEASURE, at initialisation:

  * the activation scale after each layer (how big the numbers are), and
  * the gradient scale arriving at each layer (how much learning signal it gets),

for five ways of wiring the same layers together:

  plain      h = branch(h)                 where branch(u) = relu(u) @ W
  norm       h = branch(norm(h))           layer normalisation before every layer
  residual   h = h + branch(h)             a skip connection around every layer
  pre-norm   h = h + branch(norm(h))       the wiring of a modern transformer block
  post-norm  h = norm(h + branch(h))       the wiring of the original transformer
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

DEPTH, WIDTH = 32, 64
SKIP = ("residual", "pre-norm", "post-norm")          # designs with a skip connection
SHOW = [0, 7, 15, 31]                                 # layers 1, 8, 16 and 32

digits = load_digits()
X = digits.data / 16.0
X = (X - X.mean()) / X.std()                          # inputs scaled, as in Lesson 36
x_batch, y_batch = X[:256], digits.target[:256]


def rms(a):
    """Root mean square: the typical size of the numbers in an array."""
    return float(np.sqrt(np.mean(a ** 2)))


def layer_norm(x):
    """Give each example's vector mean 0 and standard deviation 1."""
    centred = x - x.mean(axis=1, keepdims=True)
    std = np.sqrt((centred ** 2).mean(axis=1, keepdims=True)) + 1e-5
    return centred / std, std


def layer_norm_backward(grad, normed, std):
    """Gradient of layer_norm: remove the mean and the part along the output."""
    grad = grad - grad.mean(axis=1, keepdims=True)
    return (grad - normed * (grad * normed).mean(axis=1, keepdims=True)) / std


def make_weights(std, seed=0):
    rng = np.random.default_rng(seed)
    weights = [rng.normal(0, std, (WIDTH, WIDTH)) for _ in range(DEPTH)]
    W_out = rng.normal(0, np.sqrt(1.0 / WIDTH), (WIDTH, 10))      # final layer: 10 digits
    return weights, W_out


def forward_backward(weights, W_out, design, x, labels):
    """One forward and one backward pass. Returns the loss, the activation scale
    after each layer, the gradient scale arriving at each layer, and the gradients."""
    # ---- forward ----
    h, cache, act_scale = x, [], []
    for W in weights:
        u, normed, std = h, None, None
        if design in ("norm", "pre-norm"):
            u, std = layer_norm(h)
            normed = u
        mask = u > 0
        a = u * mask                                  # relu(u)
        out = a @ W                                   # the branch: relu, then one matrix
        if design in SKIP:
            out = h + out                             # the skip connection
        if design == "post-norm":
            out, std = layer_norm(out)
            normed = out
        cache.append((a, mask, normed, std))
        h = out
        act_scale.append(rms(h))
    if design == "pre-norm":                          # pre-norm needs one final norm
        h, final_std = layer_norm(h)
    logits = h @ W_out
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    rows = np.arange(len(labels))
    loss = float(-np.log(probs[rows, labels] + 1e-300).mean())

    # ---- backward ----
    d_logits = probs.copy()
    d_logits[rows, labels] -= 1
    d_logits /= len(labels)
    W_out_grad = h.T @ d_logits
    g = d_logits @ W_out.T                            # gradient arriving at the last layer
    if design == "pre-norm":
        g = layer_norm_backward(g, h, final_std)
    grad_scale, weight_grads = [0.0] * DEPTH, [None] * DEPTH
    for i in reversed(range(DEPTH)):
        grad_scale[i] = rms(g)
        a, mask, normed, std = cache[i]
        if design == "post-norm":
            g = layer_norm_backward(g, normed, std)   # back through the norm after the sum
        weight_grads[i] = a.T @ g
        back = (g @ weights[i].T) * mask              # back through the matrix and the relu
        if design in ("norm", "pre-norm"):
            back = layer_norm_backward(back, normed, std)
        g = g + back if design in SKIP else back      # the skip passes g on untouched
    return loss, act_scale, grad_scale, weight_grads, W_out_grad


def report(label, design, std):
    weights, W_out = make_weights(std)
    with np.errstate(over="ignore", invalid="ignore"):
        _, act, grad, _, _ = forward_backward(weights, W_out, design, x_batch, y_batch)
    relative = [g / grad[-1] for g in grad]           # 1.0 = as large as at the last layer
    print(f"   {label:<23}" + "".join(f"{act[i]:>9.1e}" for i in SHOW)
          + "   |" + "".join(f"{relative[i]:>9.1e}" for i in SHOW))
    return act, relative


SMALL, LARGE, SCALED = 0.05, 0.30, float(np.sqrt(2.0 / WIDTH))
header = ("   " + " " * 23 + "".join(f"{'L' + str(i + 1):>9}" for i in SHOW)
          + "   |" + "".join(f"{'L' + str(i + 1):>9}" for i in SHOW))
print("Left: activation scale after layers 1, 8, 16 and 32.")
print("Right: gradient scale arriving at those layers, relative to layer 32.\n")

print("1. Plain network, two innocent-looking initialisations")
print(header)
curves = {}
curves["plain, std 0.05"] = report("plain, std 0.05", "plain", SMALL)
curves["plain, std 0.30"] = report("plain, std 0.30", "plain", LARGE)

print(f"\n2. Plain network, scaled initialisation: std = sqrt(2 / {WIDTH}) = {SCALED:.3f}")
print(header)
curves["plain, scaled init"] = report("plain, scaled init", "plain", SCALED)
print("   How sharp is the right value? Final activation scale for std = sqrt(gain / 64):")
for gain in (1.0, 1.6, 2.0, 2.4, 3.0):
    weights, W_out = make_weights(np.sqrt(gain / WIDTH))
    _, act, _, _, _ = forward_backward(weights, W_out, "plain", x_batch, y_batch)
    print(f"      gain {gain:.1f}: {act[-1]:.1e}")

print("\n3. Layer normalisation before every layer: the scale no longer compounds")
print(header)
report("norm, std 0.05", "norm", SMALL)
curves["norm, std 0.30"] = report("norm, std 0.30", "norm", LARGE)

print("\n4. Skip connections alone: alive with small weights, still explodes with large ones")
print(header)
curves["residual, std 0.05"] = report("residual, std 0.05", "residual", SMALL)
report("residual, scaled init", "residual", SCALED)
report("residual, std 0.30", "residual", LARGE)

print("\n5. Skip connections plus normalisation: every initialisation is alive")
print(header)
report("pre-norm, std 0.05", "pre-norm", SMALL)
curves["pre-norm, scaled init"] = report("pre-norm, scaled init", "pre-norm", SCALED)
report("pre-norm, std 0.30", "pre-norm", LARGE)
report("post-norm, std 0.05", "post-norm", SMALL)
report("post-norm, scaled init", "post-norm", SCALED)
report("post-norm, std 0.30", "post-norm", LARGE)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
layers = np.arange(1, DEPTH + 1)
for name, (act, relative) in curves.items():
    axes[0].plot(layers, act, label=name)
    axes[1].plot(layers, relative, label=name)
axes[0].set_title("Activation scale after each layer")
axes[1].set_title("Gradient scale arriving at each layer (layer 32 = 1)")
for ax in axes:
    ax.set_yscale("log")
    ax.set_xlabel("layer")
    ax.set_ylim(1e-12, 1e12)
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
