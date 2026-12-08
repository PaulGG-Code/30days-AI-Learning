These exercises practise order-of-magnitude reasoning with stated assumptions: checking a claim, advising a small team, and turning the lesson's calculator round. Use the lesson's assumptions unless told otherwise: `10^15` operations per second at peak, 40% utilisation in training and 20% in serving, 2.5 dollars per accelerator-hour.

## Exercise 1: Does the announcement add up?

A company announces: "We trained our 7-billion-parameter model on 2 trillion tokens in three days, on 64 accelerators." Using the lesson's chain, decide whether this is plausible. If it is not, by what factor is it off, and what are the possible explanations? Which would you ask about first?

<details>
<summary>Show answer</summary>

Operations needed, by lesson 66's rule: `6 * N * D = 6 * 7e9 * 2e12 = 8.4e22`.

Operations available: 64 accelerators for 72 hours is `64 * 72 * 3600 = 1.66e7` accelerator-seconds. At the assumed peak of `10^15` per second that is `1.66e22` operations if every accelerator ran flat out for the whole three days. At 40% utilisation it is `6.6e21`.

So the claim needs about 5 times what the hardware could deliver at its peak, and about 13 times what it would deliver at a realistic utilisation. Taken literally, with our assumptions, it does not add up.

That is a statement about the combination of the claim and the assumptions, so list what could give:

*   **"Trained on 2 trillion tokens" may not mean one pass over 2 trillion tokens.** Perhaps the dataset holds 2 trillion tokens and the run sampled a fraction of it. This is the most common source of confusion and the first thing to ask.
*   **"Trained" may mean fine-tuned.** If most of the training happened earlier, or elsewhere, three days could be the last stage only.
*   **The accelerators may be faster than we assumed.** A factor of 13 is a lot to explain this way, but a newer generation and a very efficient run could cover part of it. Ask which accelerator and what throughput in tokens per second was measured.
*   **The parameter count may include parts that are not used on every token**, for which the `6 * N * D` rule over-counts.
*   **The announcement may simply be loose.** Three days could be the final phase, or 64 could be the number of machines, each holding several accelerators.

The value of the calculation is not the verdict. It turns "is that impressive?" into a specific question: "your figures imply about `5e15` operations per accelerator-second; which of them should I read differently?"

</details>

## Exercise 2: Advice for a team of four

A firm of four people wants an assistant that answers questions about its own field's documents. They have 50,000 dollars for compute this year, about 50 million tokens of their own well-organised documents, and expect to serve about 2 million tokens a day. One of them proposes training a 3-billion-parameter model from scratch on 300 billion tokens of general text plus their own. Another proposes fine-tuning an openly released model of about 7 billion parameters on their documents. Work out roughly what each costs with the lesson's assumptions, then say what actually decides between them. Finally, work out the serving cost two ways: by operations, and by renting one accelerator all day.

<details>
<summary>Show answer</summary>

**Training from scratch.** `6 * 3e9 * 3e11 = 5.4e21` operations. One accelerator-hour at 40% utilisation delivers `1e15 * 0.4 * 3600 = 1.44e18`, so the run is 3,750 accelerator-hours, about 9,400 dollars. With the lesson's research multiplier of five, for the experiments and failures that a first attempt will certainly include, about 47,000 dollars. On paper it fits the budget, with nothing left.

**Fine-tuning.** Three passes over 50 million tokens is 150 million tokens through a 7-billion-parameter model: at most `6 * 7e9 * 1.5e8 = 6.3e18` operations, about 4 accelerator-hours, about 11 dollars. Even with dozens of attempts it stays in the hundreds.

**What decides.** Not the compute, although the factor of several thousand is striking. The from-scratch plan needs 300 billion tokens of general text that the firm does not have and would have to collect, license and clean (lessons 60 and 61). It needs people who can run and debug a large training job. And its result would be a 3-billion-parameter model trained by a first-time team, which would almost certainly be weaker than the openly released model they could start from, whose makers spent far more than 47,000 dollars. The firm's scarce resources are its four people and its documents. Fine-tuning, or retrieval over the documents (lesson 43) with an unmodified model, spends those on what is specific to the firm. The compute they save should go on evaluation: a few hundred questions with trusted answers from their own field, which is the only way they will know whether any version is good enough.

**Serving, by operations.** `2 * 7e9 * 2e6 = 2.8e16` operations a day. An accelerator-hour at 20% utilisation is `7.2e17`, so this is 0.04 accelerator-hours a day: about ten cents.

**Serving, by the clock.** But requests arrive through the day and must be answered at once, so an accelerator has to be on, whether busy or not. One accelerator rented around the clock is `24 * 2.5 = 60` dollars a day, about 22,000 dollars a year: several hundred times the first figure.

The two figures differ because the first assumes the hardware is 20% busy and the second is the truth for a small user, whose accelerator is almost always idle. At low volume, cost is capacity kept waiting, not operations performed. The practical conclusion, in the terms of lesson 82: at this scale, paying a provider per token, sharing hardware with other users, or running a smaller quantised model on a modest machine will all beat renting an accelerator of one's own.

</details>

## Exercise 3: What does a budget buy?

The lesson went from a model's size to its cost. Turn the chain round. Open the "Run it" tab and pick `exercise_3_what_a_budget_buys.py` from the file list. It adds one assumption, 20 training tokens per parameter (lesson 66 argued that parameters and tokens should grow together), and asks how large a model one training run's budget can pay for. The function `largest_model` is a placeholder. Complete the TODOs: solve the cost formula for the model size, then print how the model grows when the budget grows. You are done when the last column of the table equals the budget in every row. Before running it, guess: if the budget is a million times larger, how many times larger is the model?

<details>
<summary>Show answer</summary>

```python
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
    """The largest N whose run, on tokens_per_parameter * N tokens, fits the budget.
    cost = 6 * N * (r * N) * price / ops_per_hour, so N = sqrt(budget * ops_per_hour / (6 * r * price))."""
    ops_per_hour = a["peak_ops_per_second"] * a["training_utilisation"] * 3600
    return math.sqrt(budget * ops_per_hour / (6 * a["tokens_per_parameter"] * a["dollars_per_accelerator_hour"]))


print("What one training run's budget buys, under the ASSUMPTIONS above")
print("   budget, $        parameters N    training tokens D   accelerator-hours   check: cost, $")
budgets = [100, 10_000, 1_000_000, 100_000_000]
sizes = []
for budget in budgets:
    n = largest_model(budget)
    d = ASSUME["tokens_per_parameter"] * n
    hours = budget / ASSUME["dollars_per_accelerator_hour"]
    sizes.append(n)
    print(f"   {words(budget):>12}   {words(n):>14}   {words(d):>18}   {words(hours):>17}   {words(run_cost(n, d)):>14}")

print(f"\nBudget grew {budgets[-1] // budgets[0]:,} times; the model grew {sizes[-1] / sizes[0]:,.0f} times.")
double = largest_model(2 * budgets[2]) / sizes[2]
print(f"Doubling a budget makes the model {double:.2f} times larger.")
print(f"To make the model 10 times larger you need {10 ** 2} times the budget.")
```

```text
What one training run's budget buys, under the ASSUMPTIONS above
   budget, $        parameters N    training tokens D   accelerator-hours   check: cost, $
            100      693 million         13.9 billion                  40              100
    10 thousand     6.93 billion          139 billion          4 thousand      10 thousand
      1 million     69.3 billion        1.39 trillion        400 thousand        1 million
    100 million      693 billion        13.9 trillion          40 million      100 million

Budget grew 1,000,000 times; the model grew 1,000 times.
Doubling a budget makes the model 1.41 times larger.
To make the model 10 times larger you need 100 times the budget.
```

A million times the money buys a thousand times the model. With tokens tied to parameters, cost grows with the square of the model size, so size grows with the square root of the budget: doubling the budget gives a model 1.41 times larger, and a model ten times larger costs a hundred times as much. This is lesson 66's diminishing returns expressed in money, and it cuts both ways. It is why the largest models are so expensive. It is also why a small budget goes further than one would guess: under these assumptions a hundred dollars pays for one run of a model with several hundred million parameters.

Read that first row with care. It is one run that works, at an assumed utilisation, with nothing for the experiments before it. And it presumes 14 billion tokens of good text ready to use, which is the harder thing to come by. The compute for a modest model is no longer the obstacle. The data, the know-how and the evaluation are.

</details>

## Exercise 4: When does serving overtake research?

Open the "Run it" tab and pick `exercise_4_serving_break_even.py` from the file list. It extends the lesson's calculator for the very large scenario. Complete the TODOs: write the daily serving cost, then print, for four levels of use, the day on which the money spent on serving passes the whole research bill. Then suppose a share of the tokens is routed to a model with a tenth of the parameters (lesson 80) and print the daily cost for shares of 0%, 50%, 90% and 99%. You are done when both tables are printed. What do they suggest a laboratory should spend engineering effort on?

<details>
<summary>Show answer</summary>

```python
# --- ASSUMPTIONS, as in the lesson: change any of them -----------------------------------
ASSUME = {
    "peak_ops_per_second": 1e15,           # one accelerator flat out
    "training_utilisation": 0.4,
    "serving_utilisation": 0.2,
    "dollars_per_accelerator_hour": 2.5,
    "research_multiplier": 5,              # all research compute = this many final runs
}
PARAMETERS, TRAINING_TOKENS = 300_000_000_000, 10_000_000_000_000     # the lesson's very large scenario


def words(x):
    for size, name in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
        if abs(x) >= size:
            return f"{x / size:.3g} {name}"
    return f"{x:.3g}"


def research_cost(a=ASSUME):
    hours = 6 * PARAMETERS * TRAINING_TOKENS / (a["peak_ops_per_second"] * a["training_utilisation"] * 3600)
    return hours * a["dollars_per_accelerator_hour"] * a["research_multiplier"]


def serving_cost_per_day(tokens_per_day, parameters=PARAMETERS, a=ASSUME):
    """A forward pass is about 2 * N operations per token."""
    hours = 2 * parameters * tokens_per_day / (a["peak_ops_per_second"] * a["serving_utilisation"] * 3600)
    return hours * a["dollars_per_accelerator_hour"]


research = research_cost()
print(f"Research compute for the very large scenario: ${words(research)}")

# 1. Break-even: the day on which the serving bill passes the research bill.
print("\n1. How long until serving has cost more than all the research?")
print("   tokens served per day   serving, $ per day   days to pass the research bill")
for tokens_per_day in (10**10, 10**11, 10**12, 10**13):
    per_day = serving_cost_per_day(tokens_per_day)
    print(f"   {words(tokens_per_day):>21}   {words(per_day):>18}   {research / per_day:>30,.0f}")

# 2. Routing: send a share of the requests to a model ten times smaller.
print("\n2. One trillion tokens a day, with a share routed to a model 10 times smaller")
print("   share to the small model   serving, $ per day   saving")
full = serving_cost_per_day(10**12)
for share in (0.0, 0.5, 0.9, 0.99):
    big_part = serving_cost_per_day(10**12 * (1 - share))
    small_part = serving_cost_per_day(10**12 * share, parameters=PARAMETERS // 10)
    per_day = big_part + small_part
    print(f"   {share:>24.0%}   {words(per_day):>18}   {1 - per_day / full:>6.0%}")
```

```text
Research compute for the very large scenario: $156 million

1. How long until serving has cost more than all the research?
   tokens served per day   serving, $ per day   days to pass the research bill
              10 billion        20.8 thousand                            7,500
             100 billion         208 thousand                              750
              1 trillion         2.08 million                               75
             10 trillion         20.8 million                                8

2. One trillion tokens a day, with a share routed to a model 10 times smaller
   share to the small model   serving, $ per day   saving
                         0%         2.08 million       0%
                        50%         1.15 million      45%
                        90%         396 thousand      81%
                        99%         227 thousand      89%
```

The research bill of 156 million dollars is passed in 75 days at a trillion tokens a day, and in about a week at ten trillion. At ten billion a day it takes twenty years, which means never: a model with few users is a research cost, and a model with many users is a serving cost. The same model, the same training run, and a completely different bill, decided by an input that is not a property of the model at all.

The second table shows why so much effort goes into the serving side. Routing half the tokens to a model ten times smaller saves 45% of the daily cost; routing 90% saves 81%. The saving can never exceed 90%, because the small model is not free, and the last row shows the returns flattening as that limit approaches. A saving of 81% on two million dollars a day pays for a great deal of work on distillation and on deciding which requests are easy (lessons 80 and 82), and that work has to be weighed against the answers getting worse for the requests that were routed wrongly. The calculator can price the first half of that trade. Only evaluation can price the second.

</details>
