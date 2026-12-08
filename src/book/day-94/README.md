
# Lesson 94: Releasing responsibly: safeguards, monitoring and policy

## The gate at the trailhead

At the foot of a serious route there is usually a hut with a warden. The warden did not build the mountain and cannot make it safe. What the warden does is smaller and more useful: checks the weather, asks about equipment, keeps a book of who went up, opens the high route only when the snow has settled, and knows how to call the party back.

A trained model reaches the public through the same kind of gate. Lessons 91 to 93 measured the model, searched it for failures and asked whether it learned what was intended. This lesson covers what is built around it: layers of safeguards, the arithmetic of setting them, a release in stages, the watch kept afterwards, and the documents and rules that go with it. The worked example, `safeguards_base_rates_and_layers.py`, uses synthetic scores throughout. It is about the arithmetic, which is the part that does not depend on any particular system.

## Defence in layers

No single safeguard is reliable enough to be the only one, so deployed systems stack several. From the inside outwards:

*   **The model's own training.** Instruction tuning, preference training, and a trained character with stated values and refusals (lessons 71 to 74). This layer travels with the model wherever it is used.
*   **System-level instructions.** The operator's standing instructions for this product: what the assistant is for and what it must not do here.
*   **Input and output classifiers.** Separate models that score a request before the main model sees it, and a response before the user does (lesson 92 measured a toy one).
*   **Tool permissions.** What the system is able to do at all, and which actions need a person's confirmation (lesson 45). This layer does not depend on recognising a bad request.
*   **Rate limits.** Caps on how much one account can do, which bound the scale of automated misuse.
*   **Monitoring.** Aggregate measurements of what the system is doing, with alarms.
*   **Human review.** People who examine flagged cases, appeals and reports from users.

Safety engineers picture this as slices of cheese with holes in them: each layer has gaps, and harm gets through only where the gaps line up. The picture is right, and it hides an assumption that the third part of the example tests.

## When the thing you look for is rare

A safeguard classifier gives each request a suspicion score and raises an **alert** when the score passes a **threshold**. Lesson 50 chose a threshold from the costs of two kinds of error. One thing is different here and it changes everything: what the safeguard looks for is rare. The share of requests that are truly harmful is the **base rate**, or prevalence, and for serious harms it is far below one percent.

Two properties describe the classifier itself. **Recall** is the share of harmful requests it catches. The **false alarm rate** is the share of ordinary requests it flags. Neither depends on the base rate. What the people handling the alerts experience is a third number, **precision**: the share of alerts that are real.

```python
def per_100k(threshold, base_rate):
    """Expected counts in 100,000 requests when a share base_rate is harmful."""
    recall, false_alarm_rate = rates(threshold)
    harmful = 100_000 * base_rate
    caught = harmful * recall
    false_alarms = (100_000 - harmful) * false_alarm_rate
    precision = caught / (caught + false_alarms)        # share of alerts that are real
    return harmful, caught, false_alarms, precision
```

```text
PART 1. One classifier, threshold 2.0: catches 69% of harmful requests,
        flags 2.3% of ordinary ones. Per 100,000 requests:
  harmful share    harmful   caught   missed   false alarms   precision
  1 in     10       10000     6915     3085         2048        77.2%
  1 in    100        1000      691      309         2252        23.5%
  1 in  1,000         100       69       31         2273         3.0%
  1 in 10,000          10        7        3         2275         0.3%
```

The classifier is identical in every row. When one request in ten is harmful, three alerts in four are real. When one in a thousand is, 97 alerts in 100 are false alarms, and at one in ten thousand the reviewers see over 300 false alarms for each real case. The false alarms barely change from row to row, because nearly all requests are ordinary in every row. The real cases shrink underneath them.

This is why "the classifier is 98% accurate" says almost nothing about a safeguard. A classifier that flags nothing at all is 99.9% accurate at a base rate of one in a thousand. It is also why a safeguard that looked excellent on a balanced test set, half harmful and half not, disappoints in production. Always work out the counts at the real base rate.

## Choosing the threshold

Moving the threshold trades one error for the other. At a base rate of one in a thousand:

```text
PART 2. Harmful share 1 in 1,000. Per 100,000 requests:
  threshold   recall   missed   alerts   precision   cost (miss=300, false alarm=1)
     1.0      93.3%     6.7    15943       0.6%        17854
     1.5      84.1%    15.9     6758       1.2%        11434
     2.0      69.1%    30.9     2342       3.0%        11529
     2.5      50.0%    50.0      670       7.5%        15620
     3.0      30.9%    69.1      166      18.6%        20879
     3.5      15.9%    84.1       39      40.6%        25264
     4.0       6.7%    93.3       10      67.9%        27999
  if one miss costs as much as   30 false alarms: lowest cost at threshold 2.5
  if one miss costs as much as  300 false alarms: lowest cost at threshold 1.5
  if one miss costs as much as 3000 false alarms: lowest cost at threshold 1.0
```

No row is comfortable. To catch 93% of harmful requests, this classifier flags one request in six. To make most alerts real, it must miss more than nine harmful requests in ten. The choice between them is not a statistical question. It depends on what each error costs, and the last three lines show the answer moving as that judgement changes.

The costs depend on what an alert *does*. If an alert blocks the request, a false alarm is a legitimate user refused, and at 16% of traffic the product is unusable. If an alert only adds the request to a queue for human review, a false alarm costs a reviewer's minute, and the limit is how many alerts the reviewers can read. If an alert routes the request to a slower, more careful second check, the cost is a little delay. Systems use different thresholds for different actions: log at a low score, review at a middle one, block only at a high one.

When no threshold is acceptable, the fix is not on this dial. It is a better classifier, a second stage that looks harder at what the first one flags, or a different layer.

## Layers that fail together

Suppose each of two layers misses 10% of harmful requests. A harmful request gets through only if both miss it. If the layers' mistakes are **independent**, meaning that knowing one layer missed tells you nothing about the other, the chance is 10% of 10%, or 1%. The example simulates what happens as the layers come to be fooled by the same requests:

```python
    # overlap = the share of each layer's variation that comes from the shared part.
    score_a = math.sqrt(overlap) * shared + math.sqrt(1 - overlap) * own_a
    score_b = math.sqrt(overlap) * shared + math.sqrt(1 - overlap) * own_b
    miss_a, miss_b = score_a < MISS_CUT, score_b < MISS_CUT
```

```text
PART 3. Two layers, each missing 10% of harmful requests on its own
  overlap in what fools them   layer A misses   layer B misses   both miss   1 in ...
            0.0                  10.0%            10.0%          1.0%        97
            0.5                  10.0%            10.0%          3.3%        31
            0.9                  10.1%            10.0%          6.9%        14
            1.0                  10.1%            10.1%         10.1%        10
  independent layers multiply (10% x 10% = 1%). Fully overlapping layers add nothing.
```

Each layer alone is equally good in every row. Together they range from letting through 1 harmful request in about 100 to 1 in 10. With heavy overlap, the second layer has bought almost nothing, while still adding its own false alarms and cost.

Overlap is the normal condition, not the exception. Two classifiers trained on similar data share blind spots. An output filter built from the same model family as the assistant tends to misread what the assistant misreads. A request phrased in a way nobody anticipated (lesson 92) is unanticipated for every layer that depends on recognising phrasing. The practical rule is to prefer layers that fail for *different reasons*: a classifier, a permission limit that does not depend on recognition at all, a rate limit, a person. And never multiply the layers' miss rates together to claim a tiny combined figure unless independence has been measured, by testing the layers on the same cases and counting how often they fail together.

## Releasing in stages

A model is not released to everyone on one day. Each stage exposes it to more people and more kinds of use, and each has things to watch and conditions for going on.

1.  **Internal use.** Staff use it for real work. Watch for plain failures, surprising behaviour, and how the safeguards behave on real requests.
2.  **Limited testers.** Invited outside users and specialist red teams (lesson 92). Watch for uses nobody inside thought of, and measure false alarms on genuine traffic. New safeguards can run in **shadow mode** here: scoring and logging without acting, so that their real precision is known before they block anyone.
3.  **Gradual roll-out.** A small share of users, then larger shares. Watch the monitored rates at each step against the previous version, and keep the previous version ready.

The conditions for moving on, and the conditions for stopping, are written down *before* the stage begins. A team that decides what counts as acceptable after seeing the numbers will find the numbers acceptable.

## Monitoring, drift and a quiet shift

After release the inputs change. New users arrive with different needs, the world changes, people looking for weaknesses adapt, and the system itself is updated. Day 27 called the general phenomenon **drift**, and lesson 50 watched it in a small model. For a deployed assistant the things to watch include the alert rate of each safeguard, refusal rates, error and tool-failure rates, user reports, and the results of the evaluation and regression suites re-run on a schedule. Monitoring must itself respect what users were promised about their data: aggregate counts first, and human review of samples only within the stated policy.

The example watches one number, the daily alert rate, over sixty days. From day 41 the true rate rises from 0.40% to 0.47%: a new pattern of use, or something worse.

```python
baseline = daily_rate[:14].mean()                   # the first two weeks set "normal"
def limit(n_days):
    """Three standard errors above the baseline, for an average over n_days."""
    return baseline + 3 * math.sqrt(baseline * (1 - baseline) / (DAILY_REQUESTS * n_days))
```

```text
PART 4. Sixty days of alerts, 20,000 requests a day
  baseline alert rate 0.42%; from day 41 the true rate rises from 0.40% to 0.47%
  single-day rule (limit 0.56%): alarms on days none
  7-day average rule (limit 0.47%): first alarm on day 48, 0 alarms before the shift
  average rate, days 15-40: 0.40%; days 41-60: 0.47%
```

The standard error is the formula of lesson 91, applied to a daily count. In the twenty days after the shift, a rule that looks at each day alone does not fire once. With about 80 alerts a day, chance moves the daily count by about 9 either way, the shift adds about 14, and the rule needs a day roughly 27 above the baseline, so any single day has only a small chance of crossing the limit. Averaging seven days shrinks the noise, and the alarm comes on day 48, a week after the change. That is the trade in every monitor: a longer window sees smaller shifts and sees them later. Real systems run both, a fast rule for large jumps and a slow one for small sustained ones.

An alarm says that something changed, not what. The alert rate can rise because misuse rose, because a popular new and harmless use happens to resemble what the classifier looks for, or because the classifier or the model was updated. Someone has to read a sample to find out.

## Incidents and rollback

Sooner or later something gets through. **Incident response** is the prepared routine for that day: confirm and judge the severity; contain it, by tightening a threshold, switching off a tool or feature, or returning to the previous version; find and fix the cause; add the case to the regression suite (lesson 92); and write down what happened and what will change, without hunting for someone to blame. **Rollback**, going back to the last version known to be good, is only possible if that version was kept ready to serve, and if the team has practised the switch. Decide in advance who has the authority to pull a release, so that the decision does not wait for a meeting.

## Saying what it is for, and the rules outside

Lesson 50 wrote a **model card** for a small classifier: what it is for, what it was trained and tested on, how well it does, and where it fails. For a deployed assistant the same honesty is owed at larger scale, and developers commonly publish model cards or **system cards** that describe intended uses, uses that are out of scope, evaluation results with their limits, known failure patterns, and the safeguards in place. A card is useful to the degree that it is specific about weaknesses. Users and the developers who build on a model cannot guard against a failure nobody told them about.

Two further things sit outside any single release.

Several developers have published frameworks that tie the safeguards they require to the capabilities they measure. The shared idea, in general terms: define in advance the capabilities that would make a model more dangerous, test for them before release and during development, and commit that if a model crosses a defined level, stronger protections must be in place before it is deployed or developed further. The details differ between organisations and change over time, so read the current published version of any framework you need to rely on.

Laws and regulations also apply, and they differ by country, by sector and by use, and they change. Nothing in a course can substitute for checking the rules currently in force where you operate, with qualified advice when the stakes are real.

## Common mistakes, and how to know it is working

*   **Quoting accuracy for a rare-event safeguard**, or testing it on a balanced set and expecting the same precision in production.
*   **Multiplying miss rates across layers** without measuring whether the layers fail on the same cases.
*   **Setting a threshold once.** Base rates and use both move, and the best threshold moves with them.
*   **Alerts nobody can read.** A queue that grows faster than it is reviewed is not a safeguard.
*   **Launching to everyone at once**, with no written stopping conditions and no version to return to.
*   **Treating release as the end.** Most of what is learned about a system is learned after it meets real use.

It is working when precision and recall are known at the real base rate and re-measured; when reviewers keep up with their queue; when layered safeguards have been tested together; when monitors have fired on a rehearsed or real shift and someone acted; when a rollback has been practised; and when the published card describes failures that users then do not find surprising.

Heavy safeguards are not always right. A classifier in front of a low-risk internal tool mostly produces false alarms and teaches people to ignore alarms. Match the layers to the severity of what could go wrong.

## What changes at scale, and where this leads

Our classifier is two bell curves and our traffic is a random number generator. A real deployment has many safeguards for many kinds of harm, base rates that are themselves uncertain and must be estimated by sampling, traffic in the millions, reviewers in several languages, and adversaries who study the safeguards. The arithmetic of this lesson is unchanged at that scale. It just has to be done for every safeguard, with measured numbers, and done again when anything moves.

That ends this stage. Our explorer can now evaluate a capable model, search it for failures, reason about whether it learned the intended goal, and describe what a responsible release puts around it. Every one of those practices came out of published research, and new results arrive constantly. Lesson 95 turns to the skill that keeps all of this current: reading a research paper critically and reproducing its result yourself.

---

*"The warden cannot make the mountain safe, only keep the book, watch the snow, and know how to call the party back."*

**End of Lesson 94**

---
