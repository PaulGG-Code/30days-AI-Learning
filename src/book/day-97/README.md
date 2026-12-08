
# Lesson 97: What a frontier model really takes: compute, data, people and money

## Counting the cost before the climb

Our explorer has climbed every hill in this course with a day pack. On the horizon stands a peak of a different order, and the honest question before admiring it is: what does an expedition to that height carry? Not as rumour, and not as a figure read in a headline, but worked out on paper, so that when the figure changes the reasoning still stands.

A **frontier model** means one of the largest and most capable language models of its day. This lesson gives an order-of-magnitude account of what building one takes, in compute, data, people and time. It then says plainly what this course has and has not given you, and what remains open to someone with a laptop.

## The rule of this lesson: assumptions, not facts

Real figures for particular models are partly unpublished, quickly out of date, and often quoted without saying what they include. So this lesson quotes none. It does **order-of-magnitude** reasoning: getting the number of zeros right and not pretending to know the leading digit. Every input is a labelled **assumption**, kept in one place in the example file so that you can change it:

```python
ASSUME = {
    "peak_ops_per_second": 1e15,     # one data-centre accelerator flat out, low-precision arithmetic
    "training_utilisation": 0.4,     # share of that peak achieved over a whole training run
    "serving_utilisation": 0.2,      # lower: demand rises and falls, replies must be fast
    "watts_per_accelerator": 1000,   # including its share of the host machine, network and cooling
    "dollars_per_accelerator_hour": 2.5,   # renting one accelerator for one hour
    "dollars_per_kwh": 0.08,         # electricity
```

Are these the right order? As a check that will date: in the mid-2020s, specification sheets for data-centre accelerators (lesson 67) listed peak rates of the order of `10^15` low-precision operations per second and a power draw of several hundred watts for the chip alone, and renting one cost from a few dollars to more than ten dollars an hour, depending on the provider and the length of the contract. When you read this, look up the current numbers and put them in. The chain will not have changed.

The three scenarios are also assumptions: round numbers, many orders of magnitude apart, describing no real model. The first is the size of model this course trains. The third has parameters in the hundreds of billions and training tokens in the trillions, the order that the largest openly documented models of the mid-2020s reported.

## Compute: from parameters to accelerator-hours

Lesson 66 gave the first link: training takes about `6 * N * D` operations for `N` parameters and `D` training tokens. An **accelerator-hour** is one accelerator running for one hour. No accelerator delivers its peak rate for a whole run: time goes to loading data, to communication between machines (lesson 69), to checkpoints and restarts. **Utilisation** is the share of the peak actually achieved.

```python
    c["train_ops"] = 6 * parameters * tokens                         # lesson 66's rule
    per_hour = a["peak_ops_per_second"] * a["training_utilisation"] * 3600
    c["train_hours"] = c["train_ops"] / per_hour                     # accelerator-hours
    c["train_days"] = c["train_hours"] / accelerators / 24           # wall-clock, if all run in parallel
    c["train_kwh"] = c["train_hours"] * a["watts_per_accelerator"] / 1000
    c["train_cost"] = c["train_hours"] * a["dollars_per_accelerator_hour"]
```

```text
1. From parameters to cost, for three ASSUMED scenarios
                                         small (course)          mid-size        very large
   parameters N                               1 million         1 billion       300 billion
   training tokens D                         20 million       100 billion       10 trillion
   operations = 6 * N * D                       1.2e+14           6.0e+20           1.8e+25
   accelerator-hours                           8.33e-05               417      12.5 million
   accelerators used at once                          1               100       10 thousand
   days of wall-clock time                     3.47e-06             0.174              52.1
   energy, kilowatt-hours                      8.33e-05               417      12.5 million
   cost of the final run, $                    0.000208     1.04 thousand      31.2 million
     of which electricity, $                   6.67e-06              33.3         1 million
   The small model on a laptop instead: 40 minutes.
   The very large run's energy is what 2.5 thousand households use in a year (at 5000 kWh each).
```

Read the columns as distances. From the course's model to the very large one, the operations grow from about `10^14` to about `10^25`: eleven orders of magnitude. The small run is forty minutes on a laptop. (The first column's accelerator figures are there for completeness; a model that small cannot keep a data-centre accelerator busy.) The very large run is more than ten million accelerator-hours, and even spread over ten thousand accelerators running at once it takes seven weeks.

Two things in the table surprise most people. First, the mid-size run, a billion parameters on a hundred billion tokens, comes to hundreds of accelerator-hours and about a thousand dollars under these assumptions. A single run of a model that would once have been a major project is within reach of a small team. Second, electricity is about 3% of the rented cost. Most of what an accelerator-hour costs is the hardware and the building around it, not the power.

Remember what the rule leaves out (lesson 66): attention over long contexts adds to it, and the rule counts one clean run with no restarts.

## The final run is not the bill

The table above prices one training run that works. Nobody gets one for free. Before it come experiments at smaller scale, runs that fail or are abandoned, and models trained to test an idea and never released. Around it comes evaluation (lesson 91), which for a large model means running it over a great many test inputs. The example folds all of this into one assumption, a multiplier of five. Published estimates drawn from company disclosures have put final training runs at a minority of research compute, so a multiplier well above one is the right kind of number; its exact value for any laboratory is not public.

Then people use the model. Reading or generating one token is a forward pass, about `2 * N` operations (lesson 66), and it happens for every token of every request for as long as the model is in service:

```python
    c["serve_ops"] = 2 * parameters * served_per_day * a["serving_days"]
    c["serve_hours"] = c["serve_ops"] / (a["peak_ops_per_second"] * a["serving_utilisation"] * 3600)
```

```text
3. Beyond the final run
                                         small (course)          mid-size        very large
   final training run, $                       0.000208     1.04 thousand      31.2 million
   all research compute (x5), $                 0.00104     5.21 thousand       156 million
   tokens served per day                      1 million         1 billion        1 trillion
   serving for 365 days, $                      0.00253     2.53 thousand       760 million
   serving's share of the total                     71%               33%               83%
   accelerators busy serving                   1.16e-07             0.116     34.7 thousand
```

Under the assumed use of a trillion tokens a day, serving the very large model for a year costs about five times all the research and about twenty-five times the final run, and keeps more than three times as many accelerators busy as the training did. Change the assumed use and this changes completely, which is the point of the next table. But the shape is general: a training run is paid for once, and serving is paid for with every token. For a model that many people use, serving comes to dominate. That is why lessons 79, 80 and 82 spent so long on making generation cheap.

## Which assumption moves the answer most

An estimate with more than a dozen inputs raises an obvious question: which of them matter? The example moves one input at a time across a range it might plausibly take, holding the others fixed:

```text
4. Sensitivity of the very large scenario's lifetime cost (central estimate $917 million)
   assumption moved                 from          to        cost at each end, $        ratio
   tokens served per day         100 billion 10 trillion    232 million to 7.76 billion  33.4x
   parameters N                  100 billion 900 billion    306 million to 2.75 billion   9.0x
   dollars_per_accelerator_hour            1           5    367 million to 1.83 billion   5.0x
   peak_ops_per_second          500 trillion       2e+15   1.83 billion to 458 million    4.0x
   serving_days                          180         730    531 million to 1.68 billion   3.2x
   serving_utilisation                   0.1         0.4   1.68 billion to 536 million    3.1x
   training tokens D            3.33 trillion 30 trillion    812 million to 1.23 billion   1.5x
   research_multiplier                     2          10    823 million to 1.07 billion   1.3x
   training_utilisation                  0.2         0.6   1.07 billion to 865 million    1.2x
```

How much the model is used moves the total by a factor of more than thirty. The model's size moves it by nine, because size is paid for in training and again in every served token. Everything about training alone, the tokens, the research multiplier, the training utilisation, moves it by less than a factor of two, because under these assumptions training is the smaller part of the bill.

So the central figure of 917 million dollars is not a fact about anything. The honest summary is "hundreds of millions to a few billions, depending mostly on how much the model is used", and the inputs that move it most are the ones an outsider knows least. Treat with suspicion any single quoted figure for "what a model cost", and ask which of these rows it includes.

The calculator also omits a great deal: the people, the data, storage and networking, and the difference between renting accelerators and buying them, which turns an hourly price into years of investment in buildings and power supply.

## Data

```text
2. The training text
                                         small (course)          mid-size        very large
   words                                     15 million        75 billion      7.5 trillion
   gigabytes of plain text                         0.08               400       40 thousand
   years for one person to read it                0.285     1.43 thousand      143 thousand
   Human feedback, if 1 million examples take 15 minutes each: 125 person-years of work (2000 hours a year).
```

Ten trillion tokens is about forty thousand gigabytes of plain text, more than one person reading eight hours a day could get through in a hundred thousand years. Storing it is easy. The work is everything lessons 60 and 61 described, at that scale: finding it, establishing the right to use it (**licensing**, and the legal questions around text gathered from the public web, which at the time of writing are unsettled and differ between countries), removing duplicates and junk, filtering, and choosing the mixture. A cleaning rule that is wrong one time in a thousand is wrong across ten billion tokens.

The second kind of data is small in volume and expensive per item: the demonstrations and ratings written by people that turn a text predictor into an assistant (lessons 71 and 72). The last line of the output shows why it is costly. A million examples at a quarter of an hour each is 125 person-years of skilled attention, and for specialised subjects the people must be specialists.

## People and time

No head counts here, because they vary and date. The kinds of work are more stable, and you have met a small version of each:

*   **Research**: architectures, training recipes, what to try next (lessons 63 to 66, 95 and 96).
*   **Training infrastructure**: keeping thousands of machines training one model through failures (lessons 67 to 70).
*   **Data**: collection, cleaning, licensing, human feedback (lessons 60, 61, 71, 72).
*   **Evaluation**: knowing what the model can and cannot do (lessons 44 and 91).
*   **Safety**: red-teaming, alignment, interpretability, safeguards (lessons 87 to 94).
*   **Serving and product**: making it fast, cheap, reliable and useful (lessons 79 to 82).
*   **Security**: protecting the weights, the training data and users' data.
*   **Policy and legal**: what may be built and released, and under what rules (lesson 94).

As for time, the final run in our scenario takes seven weeks, and it is the short part. Experiments come before it, evaluation and safety testing after it, and the data pipeline and the hardware have to exist before any of it starts.

## What this course gives you, and what it does not

Why is the distance from this course's models to a frontier model so great? Mostly it is three things. **Scale**: the eleven orders of magnitude above. **Engineering maturity**: the difference between a training loop that works and one that runs for weeks on thousands of machines without losing a day, built by many people over years. And a long tail of **unpublished know-how**: the many small choices of data mixture, settings and fixes that each laboratory has found by spending compute, and that papers do not fully record.

It is not, for the most part, different principles. The transformer you built in numpy in lesson 40 is the same kind of object. The loss is the same loss. This course has given you an understanding of every stage and a small working version of each. It has not given you, and no course can, the accelerators, the data or the accumulated experience. Knowing how a cathedral is built is not the same as owning a quarry.

## What an individual or a small team can do

More than the size of the bill suggests, because most useful work is not training the largest model.

*   **Fine-tune open models** for a particular task (lesson 42). The compute is hours, not millions of hours.
*   **Build small specialised models**. Exercise 3 turns the calculator round: a single run of a model with hundreds of millions of parameters costs, under our assumptions, about as much as a meal.
*   **Evaluation**. Good tests are scarce, need care more than compute, and shape what everyone builds (lesson 91).
*   **Interpretability and safety research**. Much of it can be done on small or openly released models (lessons 87 to 93).
*   **Reproduction** (lesson 95), **open tooling and open datasets**, which the whole field relies on.

## Common mistakes, and how to check an estimate

*   **Quoting the final run as "the cost".** It is one row of several, and often not the largest.
*   **Using peak speed.** Real runs achieve a fraction of it. Utilisation is an input, not a detail.
*   **Forgetting serving**, or forgetting that it scales with use, not with the model alone.
*   **False precision.** "917 million" should be read as "around a billion, give or take a factor of several".
*   **Treating the answer as lasting.** Hardware gets faster per dollar and per watt, and methods improve. The chain lasts; the inputs do not.

When not to use such a calculator: for an actual budget. Then you measure. And that is also how you check it. Time a training step of your own model on your own machine, compare with what `6 * N * D` and your assumed speed predict, and adjust the utilisation until they agree. One measured point is worth any number of assumed ones.

## Where this leads

Our explorer now knows the weight of the expedition, and knows that weight is most of what separates the day pack from the summit party. But some things nobody has, whatever they carry. Lesson 98 draws the other map: the questions about these systems that no laboratory can yet answer, with one of them demonstrated for real at toy scale.

---

*"Before you envy the summit party, count what they carried; then notice how much of the mountain needs no porters at all."*

**End of Lesson 97**

---
