"""
Lesson 52 Example: Gradients, the chain rule and backpropagation, checked by numbers

One tiny classifier carried all the way through, written exactly like the
network of Lesson 35: 4 inputs -> 5 hidden units (ReLU) -> 3 classes, 43 numbers
to learn, 6 examples. Every formula in the lesson is computed here twice:
once by the rule, once by nudging a number and watching the loss.

  1. a derivative is a sensitivity
  2. partial derivatives, and the gradient as the steepest way up
  3. the numerical gradient and its pitfalls (step size, cost, kinks)
  4. the chain rule on one neuron
  5. a Jacobian you can look at: softmax
  6. the three rules of backpropagation, each verified
  7. the gradient check, and a bug it catches that training does not
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)

# --- The model: Lesson 35's network, small enough to print ---------------------------
N, D, H, K = 6, 4, 5, 3                           # examples, inputs, hidden units, classes
X = rng.normal(0, 1, (N, D))                      # (6, 4): one example per row
labels = np.array([0, 2, 1, 2, 0, 1])
Y = np.eye(K)[labels]                             # (6, 3): one-hot rows
params = {"W1": rng.normal(0, 0.7, (D, H)), "b1": rng.normal(0, 0.1, H),
          "W2": rng.normal(0, 0.7, (H, K)), "b2": rng.normal(0, 0.1, K)}

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]          # (N, 5)
    a1 = np.maximum(0, z1)                        # ReLU
    z2 = a1 @ params["W2"] + params["b2"]         # (N, 3) scores
    return softmax(z2), (X, z1, a1)

def cross_entropy(probs, Y):
    return -np.mean(np.sum(Y * np.log(probs), axis=1))    # average of -log(p[correct])

def loss_of(params):
    return cross_entropy(forward(params, X)[0], Y)

def backward(params, probs, Y, cache, relu_mask=True):
    """Lesson 35's backward pass. Sections 4 to 6 explain every line."""
    X, z1, a1 = cache
    dz2 = (probs - Y) / len(X)                    # rule 1: softmax + cross-entropy
    dW2 = a1.T @ dz2                              # rule 2: linear layer, weights
    db2 = dz2.sum(axis=0)                         #         linear layer, bias
    da1 = dz2 @ params["W2"].T                    #         linear layer, input
    dz1 = da1 * (z1 > 0) if relu_mask else da1    # rule 3: ReLU (relu_mask=False plants a bug)
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

def numeric_gradient(f, array, eps=1e-5):
    """Central differences: nudge each entry up and down, measure the slope of f()."""
    grad = np.zeros_like(array)
    for index in np.ndindex(array.shape):
        original = array[index]
        array[index] = original + eps
        up = f()
        array[index] = original - eps
        down = f()
        array[index] = original                   # put the number back
        grad[index] = (up - down) / (2 * eps)
    return grad

probs, cache = forward(params, X)
grads = backward(params, probs, Y, cache)
print(f"loss = {loss_of(params):.6f}   ({sum(p.size for p in params.values())} parameters)")

# --- 1. A derivative is a sensitivity ---------------------------------------------------
print("\n1. Nudge ONE weight, W2[0, 0], and watch the loss")
base, w = loss_of(params), params["W2"][0, 0]
for h in (0.1, 0.01, 0.001, 0.0001):
    params["W2"][0, 0] = w + h
    change = loss_of(params) - base
    print(f"   nudge {h:<6}  loss changes by {change:+.8f}   change / nudge = {change / h:+.5f}")
params["W2"][0, 0] = w
print(f"   the ratio settles at the derivative. Backpropagation says {grads['W2'][0, 0]:+.5f}")

# --- 2. Partial derivatives and the gradient ----------------------------------------------
print("\n2. The gradient of the loss with respect to W2: one partial derivative per weight")
g = numeric_gradient(lambda: loss_of(params), params["W2"])
print(g)
step, W2 = 0.01, params["W2"].copy()
def change_along(direction):                      # move W2 a distance `step` along a unit direction
    params["W2"] = W2 + step * direction
    return loss_of(params) - base
uphill = g / np.linalg.norm(g)
random_changes = []
for _ in range(2000):
    d = rng.normal(0, 1, W2.shape)
    random_changes.append(change_along(d / np.linalg.norm(d)))
print(f"   step of length {step} along the gradient:   loss {change_along(uphill):+.6f}"
      f"   (predicted: step * length of gradient = {step * np.linalg.norm(g):+.6f})")
print(f"   best of 2,000 random directions:        loss {max(random_changes):+.6f}")
print(f"   step AGAINST the gradient:              loss {change_along(-uphill):+.6f}")
params["W2"] = W2

# --- 3. The numerical gradient and its pitfalls --------------------------------------------
print("\n3. Step size: error of the estimate for W2[0, 0], against backpropagation's value")
exact = grads["W2"][0, 0]
print("   step      one-sided error   central error")
for h in (1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13):
    params["W2"][0, 0] = w + h
    up = loss_of(params)
    params["W2"][0, 0] = w - h
    down = loss_of(params)
    print(f"   {h:.0e}   {abs((up - base) / h - exact):>15.1e}   {abs((up - down) / (2 * h) - exact):>13.1e}")
params["W2"][0, 0] = w
n_params = sum(p.size for p in params.values())
print(f"   cost: {2 * n_params} forward passes for {n_params} parameters; backpropagation: 1 forward + 1 backward")
relu = lambda z: np.maximum(0, z)
print(f"   kink: central difference of ReLU at exactly 0 gives {(relu(1e-5) - relu(-1e-5)) / 2e-5}, a slope ReLU has nowhere")

# --- 4. The chain rule on one neuron ---------------------------------------------------------
print("\n4. Chain rule: w -> z = w * x -> a = relu(z) -> L = (a - t) ** 2")
def one_neuron(w, x=1.5, t=2.0):
    z = w * x
    a = max(0.0, z)
    return (a - t) ** 2, z, a
for w1 in (0.8, -0.8):
    L, z, a = one_neuron(w1)
    dL_da, da_dz, dz_dw = 2 * (a - 2.0), float(z > 0), 1.5       # three local slopes
    numeric = (one_neuron(w1 + 1e-6)[0] - one_neuron(w1 - 1e-6)[0]) / 2e-6
    print(f"   w = {w1:+.1f}: L = {L:.2f}   dL/da {dL_da:+.1f} * da/dz {da_dz:.0f} * dz/dw {dz_dw} ="
          f" {dL_da * da_dz * dz_dw + 0.0:+.2f}   numeric {numeric:+.6f}")

# --- 5. A Jacobian you can look at: softmax ------------------------------------------------------
print("\n5. Jacobian of softmax for one example: entry [i, j] = d probs[i] / d scores[j]")
z = np.array([2.0, 1.0, -1.0])
p = softmax(z)
J_formula = np.diag(p) - np.outer(p, p)
J_numeric = np.zeros((3, 3))
for j in range(3):
    nudge = np.zeros(3)
    nudge[j] = 1e-6
    J_numeric[:, j] = (softmax(z + nudge) - softmax(z - nudge)) / 2e-6
print(f"   probs = {p}")
print(J_numeric)
print(f"   matches diag(p) - outer(p, p): {np.allclose(J_formula, J_numeric)}   each column sums to {J_numeric.sum(axis=0).round(6) + 0.0}")
correct = 0
dL_dp = np.zeros(3)
dL_dp[correct] = -1 / p[correct]                  # L = -log(p[correct])
print(f"   chain rule, J.T @ dL/dp = {J_formula.T @ dL_dp}")
print(f"   probs - one_hot         = {p - np.eye(3)[correct]}")

# --- 6. The three rules, each checked against nudging ------------------------------------------------
print("\n6. Backpropagation's rules against the numerical gradient (largest difference in each array)")
X_, z1, a1 = cache
dz2 = (probs - Y) / N
z2 = a1 @ params["W2"] + params["b2"]
numeric_dz2 = numeric_gradient(lambda: cross_entropy(softmax(z2), Y), z2)
print(f"   rule 1  dz2 = (probs - Y) / N          {np.abs(dz2 - numeric_dz2).max():.1e}")
outer_sum = sum(np.outer(a1[n], dz2[n]) for n in range(N))        # one outer product per example
print(f"   rule 2  dW2 = a1.T @ dz2               {np.abs(grads['W2'] - g).max():.1e}"
      f"   equals the sum of {N} outer products: {np.allclose(grads['W2'], outer_sum)}")
print(f"           dW2[1, 2] = sum over examples of a1[n, 1] * dz2[n, 2] = {(a1[:, 1] * dz2[:, 2]).sum():+.6f}"
      f"   dW2[1, 2] = {grads['W2'][1, 2]:+.6f}")
print(f"   rule 3  dz1 = da1 * (z1 > 0), then dW1 {np.abs(grads['W1'] - numeric_gradient(lambda: loss_of(params), params['W1'])).max():.1e}"
      f"   ({(z1 > 0).mean():.0%} of hidden units were active)")

# --- 7. The gradient check, and a bug that training does not reveal -------------------------------------
def relative_error(a, b):
    return np.abs(a - b).max() / max(np.abs(a).max() + np.abs(b).max(), 1e-12)

print("\n7. Gradient check: relative error per array   correct backward   ReLU mask forgotten")
buggy = backward(params, probs, Y, cache, relu_mask=False)
for name in params:
    numeric = numeric_gradient(lambda: loss_of(params), params[name])
    print(f"   {name}                                       {relative_error(grads[name], numeric):>14.1e}"
          f"   {relative_error(buggy[name], numeric):>18.1e}")

def train(relu_mask, steps, learning_rate=0.5):
    p = {name: value.copy() for name, value in params.items()}
    for _ in range(steps):
        probs, cache = forward(p, X)
        for name, grad in backward(p, probs, Y, cache, relu_mask).items():
            p[name] -= learning_rate * grad
    return cross_entropy(forward(p, X)[0], Y)

print(f"   training from loss {base:.4f}:  after 10 steps   correct {train(True, 10):.4f}   buggy {train(False, 10):.4f}")
print(f"                                 after 300 steps  correct {train(True, 300):.4f}   buggy {train(False, 300):.4f}")
