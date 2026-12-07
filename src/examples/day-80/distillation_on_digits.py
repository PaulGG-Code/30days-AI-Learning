"""
Lesson 80 Example: Knowledge distillation on handwritten digits, in numpy

A "teacher" network (64 hidden units) is trained on scikit-learn's digits.
A "student" six times smaller (10 hidden units) is then trained in several ways:

  A. on the true labels only
  B. on the labels AND the teacher's softened output distribution (distillation)
  C. on the teacher's output only, never seeing a true label
  D. on the labels of only 100 images
  E. on those 100 images with the teacher's output as well

Every student is trained from 3 different random starting points, because one
run of a small network proves little. All results are measured, not assumed.
"""
import numpy as np
from sklearn.datasets import load_digits

digits = load_digits()
X, y = digits.data / 16.0, digits.target                 # 1797 images of 8 x 8 pixels, scaled to 0..1
order = np.random.default_rng(0).permutation(len(X))
X_train, y_train = X[order[:1000]], y[order[:1000]]
X_test, y_test = X[order[1000:]], y[order[1000:]]

# --- 1. A small MLP and its training loop (lesson 35, with Adam from lesson 36) ------------
def softmax(logits, T=1.0):
    """Softmax at temperature T: divide the logits by T first. T > 1 flattens the result."""
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def forward(params, X):
    """params = [W1, b1, W2, b2]. Returns the logits and the hidden layer."""
    hidden = np.maximum(X @ params[0] + params[1], 0)    # ReLU
    return hidden @ params[2] + params[3], hidden

def distillation_loss(logits, onehot, soft, alpha, T):
    """(1 - alpha) * cross-entropy with the true labels          (ordinary softmax)
       + alpha * T*T * cross-entropy with the teacher's soft targets (both at temperature T)"""
    hard = -(onehot * np.log(softmax(logits) + 1e-12)).sum(axis=1).mean()
    soft_part = -(soft * np.log(softmax(logits, T) + 1e-12)).sum(axis=1).mean()
    return (1 - alpha) * hard + alpha * T * T * soft_part

def train(X, n_hidden, seed, labels=None, soft=None, alpha=0.0, T=1.0, steps=150, lr=0.02):
    """Full-batch Adam. labels: true digits (or None). soft: the teacher's softmax(logits / T) (or None)."""
    rng = np.random.default_rng(seed)
    params = [rng.normal(0, np.sqrt(2 / 64), (64, n_hidden)), np.zeros(n_hidden),
              rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, 10)), np.zeros(10)]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    onehot = np.eye(10)[labels] if labels is not None else None
    for step in range(1, steps + 1):
        logits, hidden = forward(params, X)
        # Gradient of the loss with respect to the logits.
        grad = np.zeros_like(logits)
        if labels is not None:                           # hard part: the usual "probabilities minus one-hot"
            grad += (1 - alpha) * (softmax(logits) - onehot)
        if soft is not None:                             # soft part: T*T from the loss, 1/T from logits / T
            grad += alpha * T * (softmax(logits, T) - soft)
        grad /= len(X)
        back = (grad @ params[2].T) * (hidden > 0)       # backpropagate through the ReLU layer
        grads = [X.T @ back, back.sum(axis=0), hidden.T @ grad, grad.sum(axis=0)]
        for i, g in enumerate(grads):                    # Adam update
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
    return params

def predict(params, X):
    return forward(params, X)[0].argmax(axis=1)

def n_params(params):
    return sum(p.size for p in params)

# --- 2. The teacher --------------------------------------------------------------------------
teacher = train(X_train, 64, seed=0, labels=y_train)
teacher_logits = forward(teacher, X_train)[0]
teacher_test = predict(teacher, X_test)
print(f"1. Teacher: 64 hidden units, {n_params(teacher):,} parameters")
print(f"   accuracy on 1000 training images {np.mean(predict(teacher, X_train) == y_train):.3f}, "
      f"on {len(y_test)} test images {np.mean(teacher_test == y_test):.3f}")

# --- 3. What a soft target says that a label does not ----------------------------------------
T = 4.0
soft_T = softmax(teacher_logits, T)                      # the teacher's softened distribution
# Pick the training image of a 9 that the teacher is least sure about.
nines = np.flatnonzero(y_train == 9)
example = nines[np.argmin(softmax(teacher_logits)[nines, 9])]
np.set_printoptions(precision=2, suppress=True)
print(f"\n2. One training image of a 9, as three kinds of target (columns = digits 0 to 9)")
print(f"   true label (one-hot)   {np.eye(10)[9]}")
print(f"   teacher, T = 1         {softmax(teacher_logits)[example]}")
print(f"   teacher, T = {T:.0f}         {soft_T[example]}")
print("   Average teacher output at T = 4 over all images of each digit: the two runners-up")
for digit in (1, 4, 9):
    mean_soft = soft_T[y_train == digit].mean(axis=0)
    second, third = np.argsort(-mean_soft, kind="stable")[1:3]
    print(f"     images of {digit}: {mean_soft[digit]:.2f} on {digit}, then {mean_soft[second]:.2f} on "
          f"{second} and {mean_soft[third]:.2f} on {third}")

# --- 4. Students, trained five ways ------------------------------------------------------------
N_HIDDEN, ALPHA, SEEDS, SMALL = 10, 0.9, (0, 1, 2), 100
recipes = {
    "A. labels only":                   dict(X=X_train, labels=y_train),
    "B. labels + teacher (distilled)":  dict(X=X_train, labels=y_train, soft=soft_T, alpha=ALPHA, T=T),
    "C. teacher only, no labels":       dict(X=X_train, soft=soft_T, alpha=1.0, T=T),
    "D. labels only":                   dict(X=X_train[:SMALL], labels=y_train[:SMALL]),
    "E. labels + teacher (distilled)":  dict(X=X_train[:SMALL], labels=y_train[:SMALL],
                                             soft=soft_T[:SMALL], alpha=ALPHA, T=T),
}
student_size = 64 * N_HIDDEN + N_HIDDEN + N_HIDDEN * 10 + 10
print(f"\n3. Students: {N_HIDDEN} hidden units, {student_size:,} parameters "
      f"({n_params(teacher) / student_size:.1f} times fewer). "
      f"Test accuracy over {len(SEEDS)} starting points; T = {T:.0f}, alpha = {ALPHA}")
print("                                        mean    lowest  highest   agrees with teacher")
for name, recipe in recipes.items():
    if name.startswith("A"):
        print("   trained on all 1000 training images")
    if name.startswith("D"):
        print(f"   trained on only {SMALL} training images")
    accuracy, agreement = [], []
    for seed in SEEDS:
        student = train(n_hidden=N_HIDDEN, seed=seed, **recipe)
        student_test = predict(student, X_test)
        accuracy.append(np.mean(student_test == y_test))
        agreement.append(np.mean(student_test == teacher_test))
    print(f"     {name:<33}  {np.mean(accuracy):.3f}   {min(accuracy):.3f}   {max(accuracy):.3f}   "
          f"{np.mean(agreement):12.3f}")
print(f"   (teacher's own test accuracy: {np.mean(teacher_test == y_test):.3f})")

# --- 5. Check: the gradient used in train() is the slope of distillation_loss ---------------
logits = forward(student, X_train[:5])[0]                # the last student trained above
onehot, soft = np.eye(10)[y_train[:5]], soft_T[:5]
formula = ((1 - ALPHA) * (softmax(logits) - onehot) + ALPHA * T * (softmax(logits, T) - soft)) / 5
bumped = logits.copy()
bumped[0, 3] += 1e-6                                     # nudge one logit and watch the loss
numeric = (distillation_loss(bumped, onehot, soft, ALPHA, T)
           - distillation_loss(logits, onehot, soft, ALPHA, T)) / 1e-6
print(f"\n4. Gradient check on one logit: formula {formula[0, 3]:.6f}, measured slope {numeric:.6f}")
