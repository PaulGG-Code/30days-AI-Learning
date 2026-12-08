"""
Lesson 66, Exercise 4: Spend a compute budget with a fitted law

This extends exercise 3. Published scaling studies fit a law with TWO inputs:

    loss = floor + (a term that shrinks as the model grows)
                 + (a term that shrinks as the training data grows)

Given such a law and a compute budget (compute = 6 * parameters * tokens), you
can ask which split of the budget gives the lowest predicted loss. The law in
this file is invented for the exercise; only its form is the published one.

Your job: write best_split, then read how the best model size grows with the
budget. The script runs as it is, but best_split is a placeholder that always
picks a model of 10^8 parameters.
"""
import numpy as np


def predicted_loss(n_params, n_tokens, alpha, beta):
    """A fitted law of the published form: floor + (a term that shrinks with model size)
    + (a term that shrinks with data). The numbers are invented for this exercise."""
    return 1.70 + 400.0 * n_params ** -alpha + 900.0 * n_tokens ** -beta


def best_split(compute, alpha, beta):
    """Among model sizes from 10^5 to 10^12 parameters, the one with the lowest predicted loss
    when the rest of the budget is spent on tokens: n_tokens = compute / (6 * n_params)."""
    candidates = 10 ** np.arange(5.0, 12.0001, 0.01)
    # TODO: for every candidate size, work out how many tokens the budget still pays for,
    #       compute the predicted loss, and return (parameters, tokens, loss) of the best one.
    #       np.argmin finds the position of the smallest loss.
    n_params = 1e8                                                        # placeholder
    n_tokens = compute / (6 * n_params)
    return n_params, n_tokens, predicted_loss(n_params, n_tokens, alpha, beta)


budgets = 10.0 ** np.arange(17, 24)                       # 10^17 ... 10^23 FLOPs
for alpha, beta in ((0.35, 0.35), (0.35, 0.30)):
    print(f"model-size exponent {alpha}, data exponent {beta}")
    print("   compute   best parameters   best tokens   tokens per parameter   predicted loss")
    best_n = []
    for compute in budgets:
        n, d, loss = best_split(compute, alpha, beta)
        best_n.append(n)
        print(f"   {compute:.0e}   {n:>15.2e}   {d:>11.2e}   {d / n:>20.1f}   {loss:>14.3f}")
    slope = np.polyfit(np.log(budgets), np.log(best_n), 1)[0]
    print(f"   best model size grows as compute ** {slope:.2f}"
          f"   (theory: beta / (alpha + beta) = {beta / (alpha + beta):.2f})\n")

# What a lopsided choice costs at one budget.
compute, alpha, beta = 1e21, 0.35, 0.35
n_best, d_best, loss_best = best_split(compute, alpha, beta)
print("One budget of 1e+21 FLOPs, spent three ways (exponents 0.35 and 0.35):")
for label, n in (("best split", n_best), ("model 10 times too big", 10 * n_best),
                 ("model 10 times too small", n_best / 10)):
    d = compute / (6 * n)
    print(f"   {label:<25} {n:.1e} parameters, {d:.1e} tokens: loss {predicted_loss(n, d, alpha, beta):.3f}")
