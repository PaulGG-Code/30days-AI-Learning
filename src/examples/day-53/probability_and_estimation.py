"""
Lesson 53 Example: Probability and statistics for machine learning, by simulation

The thread through the file: a model answers a question correctly with
probability 0.8, and we get to see only 50 graded answers. What can we say?

  1. three distributions, by sampling: Bernoulli, categorical, Gaussian
  2. expectation and variance
  3. conditional probability and Bayes' rule: a filter and a base rate
  4. independence, and why text is not independent
  5. likelihood and maximum likelihood: a coin, a Gaussian, a line, a categorical
  6. sampling error and the standard error: why 50 examples are noisy
  7. the law of large numbers and the central limit theorem
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# --- 1. Three distributions, by sampling -------------------------------------------------
print("1. Distributions")
P_CORRECT = 0.8                                    # the truth, which in real life we never see
answers = rng.random(50) < P_CORRECT               # 50 graded answers: True = correct (Bernoulli)
print(f"   Bernoulli(0.8), 50 draws: {''.join('1' if a else '0' for a in answers)}  ({answers.sum()} correct)")

tokens = np.array(["the", "a", "map", "river"])
token_probs = np.array([0.5, 0.25, 0.15, 0.10])    # a categorical distribution: must sum to 1
draws = rng.choice(4, size=10_000, p=token_probs)
print(f"   categorical {token_probs}, 10,000 draws: frequencies {np.bincount(draws.astype(int)) / 10_000}")

heights = rng.normal(loc=170.0, scale=10.0, size=10_000)       # Gaussian: mean 170, standard deviation 10
print(f"   Gaussian(170, 10), 10,000 draws: within 1 standard deviation {np.mean(np.abs(heights - 170) < 10):.1%},"
      f" within 2: {np.mean(np.abs(heights - 170) < 20):.1%}")

# --- 2. Expectation and variance -----------------------------------------------------------
print("\n2. Expectation and variance")
many = rng.random(100_000) < P_CORRECT
print(f"   Bernoulli: expectation p = {P_CORRECT}, variance p * (1 - p) = {P_CORRECT * (1 - P_CORRECT):.2f};"
      f" from 100,000 samples: {many.mean():.3f} and {many.var():.3f}")
lengths = np.array([len(t) for t in tokens])       # a number attached to each outcome: 3, 1, 3, 5
expected = (token_probs * lengths).sum()           # expectation = sum of probability * value
variance = (token_probs * (lengths - expected) ** 2).sum()
print(f"   word length under the categorical: expectation {expected:.2f}, variance {variance:.2f};"
      f" from the 10,000 draws: {lengths[draws].mean():.2f} and {lengths[draws].var():.2f}")

# --- 3. Conditional probability and Bayes' rule ----------------------------------------------
print("\n3. Bayes' rule: a filter flags a message. How likely is the message to be harmful?")
def posterior(base_rate, hit_rate=0.90, false_alarm_rate=0.05):
    """P(harmful | flagged) = P(flagged | harmful) * P(harmful) / P(flagged)"""
    flagged = hit_rate * base_rate + false_alarm_rate * (1 - base_rate)
    return hit_rate * base_rate / flagged

harmful = rng.random(1_000_000) < 0.01                                   # 1% of messages are harmful
flagged = np.where(harmful, rng.random(1_000_000) < 0.90, rng.random(1_000_000) < 0.05)
print(f"   of 1,000,000 simulated messages: {harmful.sum():,} harmful, {flagged.sum():,} flagged,"
      f" {(harmful & flagged).sum():,} both")
print(f"   P(harmful | flagged): by counting {(harmful & flagged).sum() / flagged.sum():.3f},"
      f" by Bayes' rule {posterior(0.01):.3f}")
print(f"   same filter, other base rates:  0.1% -> {posterior(0.001):.3f}   20% -> {posterior(0.20):.3f}")

# --- 4. Independence ----------------------------------------------------------------------------
print("\n4. Independence")
a, b = rng.random(100_000) < 0.8, rng.random(100_000) < 0.8             # answers to two unrelated questions
print(f"   two separate answers:  P(both correct) {np.mean(a & b):.3f}   P(a) * P(b) {a.mean() * b.mean():.3f}"
      f"   P(b | a correct) {b[a].mean():.3f}   P(b) {b.mean():.3f}")
text = "the explorer thought the path through the thick heather led to the other hut then on to the north"
prev, nxt = np.array(list(text[:-1])), np.array(list(text[1:]))
print(f"   characters in a sentence:  P(next is 'h') {np.mean(nxt == 'h'):.3f}"
      f"   P(next is 'h' | previous is 't') {np.mean(nxt[prev == 't'] == 'h'):.3f}   not independent")

# --- 5. Likelihood and maximum likelihood ---------------------------------------------------------
print("\n5. Maximum likelihood")
k, n = answers.sum(), len(answers)
grid = np.linspace(0.01, 0.99, 99)
log_likelihood = k * np.log(grid) + (n - k) * np.log(1 - grid)          # log P(these 50 answers | p)
print(f"   coin: log-likelihood at p = 0.5: {log_likelihood[49]:.2f}   at p = 0.8: {log_likelihood[79]:.2f}"
      f"   highest at p = {grid[log_likelihood.argmax()]:.2f}   correct / total = {k / n:.2f}")
print(f"   why logs: the likelihood itself is {np.exp(log_likelihood.max()):.1e} for 50 answers,"
      f" and the product of 2,000 probabilities of 0.5 is {np.prod(np.full(2000, 0.5))}")

def gaussian_nll(data, mean, std):
    """Average negative log-likelihood of the data under a Gaussian."""
    return np.mean(np.log(std * np.sqrt(2 * np.pi)) + (data - mean) ** 2 / (2 * std ** 2))

sample = heights[:200]
means, stds = np.linspace(165, 175, 101), np.linspace(8, 12, 81)
nll = np.array([[gaussian_nll(sample, m, s) for s in stds] for m in means])
i, j = np.unravel_index(nll.argmin(), nll.shape)
print(f"   Gaussian: lowest NLL on a grid at mean {means[i]:.1f}, std {stds[j]:.2f};"
      f"   sample mean {sample.mean():.2f}, sample std {sample.std():.2f}")

x = rng.uniform(0, 4, 100)
y = 2.5 * x + rng.normal(0, 1.0, 100)              # a line through the origin plus Gaussian noise
slopes = np.linspace(2.0, 3.0, 1001)
sse = np.array([((y - s * x) ** 2).sum() for s in slopes])              # sum of squared errors
line_nll = np.array([len(x) * gaussian_nll(y, s * x, 1.0) for s in slopes])
print(f"   line: slope with least squared error {slopes[sse.argmin()]:.3f},"
      f" slope with highest Gaussian likelihood {slopes[line_nll.argmin()]:.3f}")
gap = line_nll - sse / 2
print(f"         NLL - SSE / 2 is the same for every slope: from {gap.min():.4f} to {gap.max():.4f}")

sample_tokens = draws[:200]
freq = np.bincount(sample_tokens.astype(int), minlength=4) / 200
def cross_entropy(q):
    """Average of -log q[token] over the 200 observed tokens."""
    return -np.mean(np.log(q[sample_tokens]))
rivals = rng.dirichlet(np.ones(4), size=5000)      # 5,000 other distributions over the 4 tokens
print(f"   categorical: observed frequencies {freq}")
print(f"         cross-entropy with q = frequencies {cross_entropy(freq):.4f}   q = true probabilities"
      f" {cross_entropy(token_probs):.4f}   q = uniform {cross_entropy(np.full(4, 0.25)):.4f}")
print(f"         best of 5,000 random distributions: {min(cross_entropy(q) for q in rivals):.4f}")

# --- 6. Sampling error and the standard error --------------------------------------------------------
print("\n6. The same model, measured again and again on n fresh questions (true accuracy 0.80)")
print("       n   standard error   spread of 20,000 simulated scores   middle 95% of scores   B (0.84) beats A (0.80)")
for n_questions in (50, 200, 1000, 5000):
    standard_error = np.sqrt(P_CORRECT * (1 - P_CORRECT) / n_questions)
    scores = rng.binomial(n_questions, P_CORRECT, 20_000) / n_questions
    scores_b = rng.binomial(n_questions, 0.84, 20_000) / n_questions
    low, high = np.percentile(scores, [2.5, 97.5])
    print(f"   {n_questions:>5}   {standard_error:>14.4f}   {scores.std():>33.4f}   {low:>10.3f} to {high:.3f}"
          f"   {np.mean(scores_b > scores):>22.1%}")
estimate = answers.mean()
se = np.sqrt(estimate * (1 - estimate) / len(answers))
print(f"   our 50 answers: {estimate:.2f} correct, standard error {se:.3f},"
      f" rough 95% interval {estimate - 1.96 * se:.2f} to {estimate + 1.96 * se:.2f}")

# --- 7. The law of large numbers and the central limit theorem ------------------------------------------
print("\n7. Law of large numbers: the running average of more and more answers")
stream = rng.random(1_000_000) < P_CORRECT
running = np.cumsum(stream) / np.arange(1, len(stream) + 1)
print("   " + "   ".join(f"n={m:,}: {running[m - 1]:.4f}" for m in (10, 100, 1000, 10_000, 100_000, 1_000_000)))

print("   Central limit theorem: averages of n draws from a lopsided distribution (exponential, mean 1)")
def skewness(v):
    return np.mean((v - v.mean()) ** 3) / v.std() ** 3                  # 0 for a symmetric shape
averages = {}
for n_draws in (1, 2, 50):
    averages[n_draws] = rng.exponential(1.0, (20_000, n_draws)).mean(axis=1)
    v, se_n = averages[n_draws], 1 / np.sqrt(n_draws)
    print(f"     n = {n_draws:>2}: std of the averages {v.std():.3f} (1 / sqrt(n) = {se_n:.3f})   skewness {skewness(v):.2f}"
          f"   within 1 standard error {np.mean(np.abs(v - 1) < se_n):.1%}, within 2: {np.mean(np.abs(v - 1) < 2 * se_n):.1%}")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
for ax, n_draws in zip(axes, (1, 2, 50)):
    ax.hist(averages[n_draws], bins=60, density=True, color="steelblue")
    ax.set_title(f"average of {n_draws} draw{'s' if n_draws > 1 else ''}")
    ax.set_xlabel("value")
curve_x = np.linspace(0.5, 1.5, 200)
curve_sd = 1 / np.sqrt(50)
axes[2].plot(curve_x, np.exp(-(curve_x - 1) ** 2 / (2 * curve_sd ** 2)) / (curve_sd * np.sqrt(2 * np.pi)),
             color="black", label="Gaussian")
axes[2].legend()
plt.tight_layout()
plt.show()
