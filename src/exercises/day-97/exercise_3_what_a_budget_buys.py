"""
Lesson 97, Exercise 3: What does a budget buy?

The lesson went from a model's size to its cost. Turn the chain round: given
the money for ONE training run, how large a model can it train?

One more assumption is needed. Lesson 66 found that parameters and training
tokens should grow together, so we assume a fixed number of training tokens
per parameter. Then cost depends on the model size alone.

The script runs as it is, but largest_model returns a placeholder.
"""
import math

# --- ASSUMPTIONS, as in the lesson: change any of them -----------------------------------
ASSUME = {
    "peak_ops_per_second": 1e15,           # one accelerator flat out
    "training_utilisation": 0.4,           # share of that peak achieved over a run
    "dollars_per_accelerator_hour": 2.5,
    "tokens_per_parameter": 20,            # how much text per parameter (lesson 66: both grow together)
}


def words(x):
    for size, name in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
        if abs(x) >= size:
            return f"{x / size:.3g} {name}"
    return f"{x:.3g}"


def run_cost(parameters, tokens, a=ASSUME):
    """Dollars for one training run: 6 * N * D operations, turned into rented hours."""
    hours = 6 * parameters * tokens / (a["peak_ops_per_second"] * a["training_utilisation"] * 3600)
    return hours * a["dollars_per_accelerator_hour"]


def largest_model(budget, a=ASSUME):
    """The largest N whose run, on tokens_per_parameter * N tokens, fits the budget."""
    # TODO 1: with D = r * N the cost is  6 * N * (r * N) * price / ops_per_hour.
    #         Set that equal to the budget and solve for N (you will need math.sqrt).
    return 1_000_000.0                               # placeholder: always one million


print("What one training run's budget buys, under the ASSUMPTIONS above")
print("   budget, $        parameters N    training tokens D   accelerator-hours   check: cost, $")
budgets = [100, 10_000, 1_000_000, 100_000_000]
sizes = []
for budget in budgets:
    n = largest_model(budget)
    d = ASSUME["tokens_per_parameter"] * n
    hours = budget / ASSUME["dollars_per_accelerator_hour"]
    sizes.append(n)
    # The last column should equal the budget once largest_model is right.
    print(f"   {words(budget):>12}   {words(n):>14}   {words(d):>18}   {words(hours):>17}   {words(run_cost(n, d)):>14}")

# TODO 2: print how many times the budget grew from the first row to the last,
#         and how many times the model grew.
# TODO 3: print how much larger the model gets when a budget is doubled.
print("\nComparison of rows: not done yet.")
