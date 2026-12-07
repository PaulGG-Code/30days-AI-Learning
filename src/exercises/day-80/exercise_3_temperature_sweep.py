"""
Lesson 80, Exercise 3: Which temperature, and how much teacher?

The lesson distilled at one setting: T = 4, alpha = 0.9. Here you sweep both
for the student that has only 100 training images, where distillation matters
most. Same teacher (64 hidden units), same student (10 hidden units).

The script runs as it is, but student_accuracy ignores the teacher, so every
row shows the labels-only result. Complete the two TODOs.
"""
import numpy as np
from sklearn.datasets import load_digits

digits = load_digits()
X, y = digits.data / 16.0, digits.target
order = np.random.default_rng(0).permutation(len(X))
X_train, y_train = X[order[:1000]], y[order[:1000]]
X_test, y_test = X[order[1000:]], y[order[1000:]]

def softmax(logits, T=1.0):
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def forward(params, X):
    hidden = np.maximum(X @ params[0] + params[1], 0)
    return hidden @ params[2] + params[3], hidden

def train(X, n_hidden, seed, labels=None, soft=None, alpha=0.0, T=1.0, steps=150, lr=0.02):
    """The lesson's training loop: full-batch Adam on the distillation loss."""
    rng = np.random.default_rng(seed)
    params = [rng.normal(0, np.sqrt(2 / 64), (64, n_hidden)), np.zeros(n_hidden),
              rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, 10)), np.zeros(10)]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    onehot = np.eye(10)[labels] if labels is not None else None
    for step in range(1, steps + 1):
        logits, hidden = forward(params, X)
        grad = np.zeros_like(logits)
        if labels is not None:
            grad += (1 - alpha) * (softmax(logits) - onehot)
        if soft is not None:
            grad += alpha * T * (softmax(logits, T) - soft)
        grad /= len(X)
        back = (grad @ params[2].T) * (hidden > 0)
        grads = [X.T @ back, back.sum(axis=0), hidden.T @ grad, grad.sum(axis=0)]
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
    return params

def test_accuracy(params):
    return float(np.mean(forward(params, X_test)[0].argmax(axis=1) == y_test))

teacher = train(X_train, 64, seed=0, labels=y_train)
SMALL, SEEDS = 100, (0, 1, 2)
X_small, y_small = X_train[:SMALL], y_train[:SMALL]
teacher_logits = forward(teacher, X_small)[0]            # the teacher's view of the 100 images

def student_accuracy(alpha, T):
    """Mean test accuracy of three students trained on the 100 images with this alpha and T."""
    # TODO 1: compute the teacher's soft targets for the 100 images at THIS temperature
    #         (softmax of teacher_logits at temperature T), and pass soft=..., alpha=alpha
    #         and T=T to train() as well as the labels.
    #         The placeholder below ignores the teacher, so every row prints the same number.
    return float(np.mean([test_accuracy(train(X_small, 10, seed, labels=y_small)) for seed in SEEDS]))

baseline = student_accuracy(0.0, 1.0)                    # alpha = 0: the teacher is ignored
print(f"teacher: {test_accuracy(teacher):.3f}    student on {SMALL} images, labels only: {baseline:.3f}")
print("\nTemperature sweep (alpha = 0.9)")
print("      T   accuracy   teacher's average confidence in its top digit at this T")
results = {}
for T in (1.0, 2.0, 4.0, 8.0):
    results[T] = student_accuracy(0.9, T)
    confidence = softmax(teacher_logits, T).max(axis=1).mean()
    print(f"   {T:4.0f}   {results[T]:8.3f}   {confidence:.2f}")
# TODO 2: set best_T to the temperature with the highest accuracy in `results`.
best_T = 1.0                                             # placeholder

print(f"\nAlpha sweep at the best temperature (T = {best_T:.0f})")
print("   alpha   accuracy")
print(f"     0.0   {baseline:8.3f}   (labels only)")
print(f"     0.5   {student_accuracy(0.5, best_T):8.3f}")
print(f"     0.9   {results[best_T]:8.3f}")
print(f"     1.0   {student_accuracy(1.0, best_T):8.3f}   (teacher only)")
