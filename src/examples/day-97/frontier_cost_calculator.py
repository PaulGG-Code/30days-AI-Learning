"""
Lesson 97 Example: What does a training run take? A calculator made of assumptions

Nothing in this file is a measured fact about any real model or company.
Every input is an ASSUMPTION: a round number of a plausible order of
magnitude, written in one place so that you can change it and watch the
answer move. The value of the exercise is the CHAIN, not the last digit:

  parameters -> training tokens -> operations (lesson 66: 6 * N * D)
             -> accelerator-hours -> days on a cluster -> energy -> cost
             -> the experiments around the final run -> serving it to users

All arithmetic uses plain Python numbers, which never overflow.
"""

# --- ASSUMPTIONS: change any of these ---------------------------------------------------
ASSUME = {
    "peak_ops_per_second": 1e15,     # one data-centre accelerator flat out, low-precision arithmetic
    "training_utilisation": 0.4,     # share of that peak achieved over a whole training run
    "serving_utilisation": 0.2,      # lower: demand rises and falls, replies must be fast
    "watts_per_accelerator": 1000,   # including its share of the host machine, network and cooling
    "dollars_per_accelerator_hour": 2.5,   # renting one accelerator for one hour
    "dollars_per_kwh": 0.08,         # electricity
    "research_multiplier": 5,        # all research compute = this many final runs (experiments,
                                     #   failed runs, smaller trial models, evaluation)
    "serving_days": 365,             # how long the model is in service
    "laptop_ops_per_second": 5e10,   # a laptop processor doing matrix arithmetic
    "words_per_token": 0.75,         # English text, a typical subword tokeniser
    "bytes_per_token": 4,
    "reading_words_per_day": 300 * 60 * 8,   # one person reading 8 hours a day
    "household_kwh_per_year": 5000,
}

# Three scenarios, many orders of magnitude apart. Round numbers, not real models.
SCENARIOS = {
    #                 parameters N      training tokens D     accelerators   tokens served per day
    "small (course)": (1_000_000,           20_000_000,              1,            1_000_000),
    "mid-size":       (1_000_000_000,      100_000_000_000,        100,        1_000_000_000),
    "very large":     (300_000_000_000,    10_000_000_000_000,   10_000,    1_000_000_000_000),
}


def words(x):
    """A number the way people say it: 12.5 million, 3 billion."""
    if abs(x) >= 1e15:
        return f"{x:.0e}"
    for size, name in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
        if abs(x) >= size:
            return f"{x / size:.3g} {name}"
    return f"{x:.3g}"


def chain(parameters, tokens, accelerators, served_per_day, a=ASSUME):
    """Follow the chain for one scenario. Returns a dictionary of every link."""
    c = {}
    c["train_ops"] = 6 * parameters * tokens                         # lesson 66's rule
    per_hour = a["peak_ops_per_second"] * a["training_utilisation"] * 3600
    c["train_hours"] = c["train_ops"] / per_hour                     # accelerator-hours
    c["train_days"] = c["train_hours"] / accelerators / 24           # wall-clock, if all run in parallel
    c["train_kwh"] = c["train_hours"] * a["watts_per_accelerator"] / 1000
    c["train_cost"] = c["train_hours"] * a["dollars_per_accelerator_hour"]
    c["electricity_cost"] = c["train_kwh"] * a["dollars_per_kwh"]
    c["research_cost"] = c["train_cost"] * a["research_multiplier"]  # includes the final run
    # Serving: generating or reading one token is a forward pass, about 2 * N operations.
    c["serve_ops"] = 2 * parameters * served_per_day * a["serving_days"]
    c["serve_hours"] = c["serve_ops"] / (a["peak_ops_per_second"] * a["serving_utilisation"] * 3600)
    c["serve_cost"] = c["serve_hours"] * a["dollars_per_accelerator_hour"]
    c["lifetime_cost"] = c["research_cost"] + c["serve_cost"]
    c["serving_share"] = c["serve_cost"] / c["lifetime_cost"]
    return c


# --- 1. The chain, link by link -----------------------------------------------------------
results = {name: chain(*inputs) for name, inputs in SCENARIOS.items()}
names = list(SCENARIOS)


def line(label, values):
    print(f"   {label:<34}" + "".join(f"{v:>18}" for v in values))


print("1. From parameters to cost, for three ASSUMED scenarios")
line("", names)
line("parameters N", [words(SCENARIOS[n][0]) for n in names])
line("training tokens D", [words(SCENARIOS[n][1]) for n in names])
line("operations = 6 * N * D", [f"{results[n]['train_ops']:.1e}" for n in names])
line("accelerator-hours", [words(results[n]["train_hours"]) for n in names])
line("accelerators used at once", [words(SCENARIOS[n][2]) for n in names])
line("days of wall-clock time", [f"{results[n]['train_days']:.3g}" for n in names])
line("energy, kilowatt-hours", [words(results[n]["train_kwh"]) for n in names])
line("cost of the final run, $", [words(results[n]["train_cost"]) for n in names])
line("  of which electricity, $", [words(results[n]["electricity_cost"]) for n in names])
small_ops = results["small (course)"]["train_ops"]
print(f"   The small model on a laptop instead: {small_ops / ASSUME['laptop_ops_per_second'] / 60:.0f} minutes.")
big = results["very large"]
print(f"   The very large run's energy is what {words(big['train_kwh'] / ASSUME['household_kwh_per_year'])}"
      f" households use in a year (at {ASSUME['household_kwh_per_year']} kWh each).")

# --- 2. The data, in human terms ----------------------------------------------------------
print("\n2. The training text")
line("", names)
line("words", [words(SCENARIOS[n][1] * ASSUME["words_per_token"]) for n in names])
line("gigabytes of plain text", [words(SCENARIOS[n][1] * ASSUME["bytes_per_token"] / 1e9) for n in names])
line("years for one person to read it",
     [words(SCENARIOS[n][1] * ASSUME["words_per_token"] / ASSUME["reading_words_per_day"] / 365) for n in names])
rated, minutes = 1_000_000, 15          # ASSUMED: examples written or rated by people, minutes each
print(f"   Human feedback, if {words(rated)} examples take {minutes} minutes each: "
      f"{rated * minutes / 60 / 2000:.0f} person-years of work (2000 hours a year).")

# --- 3. The final run is not the bill -----------------------------------------------------
print("\n3. Beyond the final run")
line("", names)
line("final training run, $", [words(results[n]["train_cost"]) for n in names])
line(f"all research compute (x{ASSUME['research_multiplier']}), $", [words(results[n]["research_cost"]) for n in names])
line("tokens served per day", [words(SCENARIOS[n][3]) for n in names])
line(f"serving for {ASSUME['serving_days']} days, $", [words(results[n]["serve_cost"]) for n in names])
line("serving's share of the total", [f"{results[n]['serving_share']:.0%}" for n in names])
line("accelerators busy serving", [words(results[n]["serve_hours"] / ASSUME["serving_days"] / 24) for n in names])

# --- 4. Which assumption moves the answer most? -------------------------------------------
# For the very large scenario: move ONE input across a plausible range, hold the rest.
N, D, K, S = SCENARIOS["very large"]
RANGES = [  # (label, low, high, how to apply it)
    ("tokens served per day", S // 10, S * 10, "served"),
    ("research_multiplier", 2, 10, "assume"),
    ("dollars_per_accelerator_hour", 1.0, 5.0, "assume"),
    ("serving_utilisation", 0.1, 0.4, "assume"),
    ("peak_ops_per_second", 5e14, 2e15, "assume"),
    ("serving_days", 180, 730, "assume"),
    ("parameters N", N // 3, N * 3, "parameters"),
    ("training_utilisation", 0.2, 0.6, "assume"),
    ("training tokens D", D // 3, D * 3, "tokens"),
]


def lifetime(label, value, how):
    a, n, d, s = dict(ASSUME), N, D, S
    if how == "assume":
        a[label] = value
    elif how == "served":
        s = value
    elif how == "parameters":
        n = value
    else:
        d = value
    return chain(n, d, K, s, a)["lifetime_cost"]


print("\n4. Sensitivity of the very large scenario's lifetime cost "
      f"(central estimate ${words(big['lifetime_cost'])})")
print("   assumption moved                 from          to        cost at each end, $        ratio")
table = []
for label, low, high, how in RANGES:
    at_low, at_high = lifetime(label, low, how), lifetime(label, high, how)
    ratio = max(at_low, at_high) / min(at_low, at_high)
    table.append((ratio, label, low, high, at_low, at_high))
table.sort(key=lambda r: -r[0])                       # list.sort is stable
for ratio, label, low, high, at_low, at_high in table:
    print(f"   {label:<29}{words(low):>12}{words(high):>12}   {words(at_low):>12} to {words(at_high):<12}{ratio:>6.1f}x")
