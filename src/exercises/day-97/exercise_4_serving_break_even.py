"""
Lesson 97, Exercise 4: When does serving overtake research?

Extends the lesson's calculator. Section 3 of the example showed serving
dominating the lifetime bill under one assumed level of use. Here you find
the DAY on which the serving bill passes the research bill, for several
levels of use, and then see what routing easy requests to a smaller model
(lesson 80) does to the daily cost.

The script runs as it is and prints the research bill; the tables are TODO.
"""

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
    # TODO 1: operations per day = 2 * parameters * tokens_per_day. Turn them into
    #         accelerator-hours (use serving_utilisation, not the training one)
    #         and then into dollars.
    return 0.0                                       # placeholder


research = research_cost()
print(f"Research compute for the very large scenario: ${words(research)}")

# TODO 2: for 10**10, 10**11, 10**12 and 10**13 tokens served per day (Python
#         integers: these are too large for a 32-bit numpy integer), print the
#         serving cost per day and the number of days until the total spent on
#         serving passes the research bill.

# TODO 3: at 10**12 tokens a day, suppose a share of the tokens goes to a model
#         with a tenth of the parameters. For shares of 0%, 50%, 90% and 99%
#         print the daily serving cost and the saving against sending
#         everything to the large model.
print("Break-even table: not computed yet.")
