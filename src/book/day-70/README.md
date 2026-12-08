
# Lesson 70: Watching a long run: stability, diagnostics and evaluating a base model

## The logbook

On a long crossing our explorer writes in the logbook every evening: position, distance, weather, the state of the supplies. Most evenings the entry is dull. The book earns its weight on the one evening the numbers stop making sense, because by then there are weeks of ordinary entries to compare against.

A training run that lasts weeks on thousands of devices (lesson 69) cannot be inspected by looking at it. All anyone sees is the log. This lesson is about what to write in it, how to read it, what to do when it shows trouble, and, at the end of the road, how to judge the model that comes out. That model is called a **base model**: the result of pre-training, a pure text predictor that has not yet been turned into an assistant.

The worked example is lesson 68's small next-character model, trained for 400 steps on a stream of synthetic sentences in which every training window is used at most once, as in a large run.

## What to log

Six numbers, at every step or every few steps.

*   **Training loss.** The loss on the batch just used. Cheap, immediate and noisy.
*   **Validation loss.** The loss on held-out text, measured every so often on the same fixed examples (lesson 68).
*   **Gradient norm.** The length of the whole gradient, measured before clipping. After clipping it can never exceed the limit, so it would hide exactly what you want to see.
*   **Learning rate.** The rate that was actually used, not the one the schedule was supposed to give.
*   **Update-to-weight ratio.** The length of the change one step made to the weights, divided by the length of the weights. It answers "how fast is the model changing?" in a way that does not depend on the model's size.
*   **Tokens per second.** The throughput of lesson 69. A sudden drop is a systems problem, not a learning problem, and it is cheaper to notice in the log than on the bill.

In the example, the bookkeeping is three lines at the end of each step:

```python
        update_ratio = norm({k: w[k] - before[k] for k in w}) / norm(before)
        val_loss = loss_and_gradient(w, X_watch, y_watch, want_gradient=False)[0]
        run["log"].append((step + 1, lr, loss, val_loss, grad_norm, update_ratio))
```

```text
1. A healthy run
   step      lr   train     val  grad norm  update/weight
      1  0.0003   3.301   3.262       0.52         0.0016
     25  0.0083   2.543   2.445       0.48         0.0222
     50  0.0099   1.861   1.657       0.57         0.0145
    100  0.0092   1.010   1.047       0.61         0.0079
    150  0.0079   0.918   0.745       0.83         0.0054
    200  0.0061   0.606   0.582       0.67         0.0033
    250  0.0042   0.487   0.505       0.40         0.0018
    300  0.0026   0.481   0.455       0.64         0.0013
    350  0.0014   0.382   0.436       0.39         0.0008
    400  0.0010   0.365   0.420       0.44         0.0006
```

This is what healthy looks like. The first loss, 3.30, is close to `log(26) = 3.26`, the loss of guessing uniformly among 26 characters, as it should be for random weights. The loss falls quickly, then slowly. The gradient norm wanders around 0.5 without a trend. The update-to-weight ratio rises with the warmup and then declines smoothly with the learning rate. A widely repeated rule of thumb for large networks puts a healthy ratio near one part in a thousand; this tiny model runs higher early on. The exact value matters less than its smoothness: a healthy ratio changes gradually.

## Reading the curves: plateau, spike, divergence

Three shapes account for most of what goes wrong.

A **plateau** is a loss that has stopped falling. Late in a run it is expected. Early, it has a cause, and the other columns say which. If the update-to-weight ratio is tiny, the model is barely moving: the learning rate is too low (exercise 3). If the ratio looks normal, look at each part of the model separately, because one part may not be learning at all (exercise 4). A plateau is not always a fault: models sometimes sit on one for a while and then drop without any intervention.

A **spike** is a sudden jump in the loss followed by a return. Lesson 68 produced one. It may heal completely, or leave the run permanently behind.

**Divergence** is a loss that rises and does not come back. The level to compare against is the loss of uniform guessing, `log(vocabulary size)`. A loss at or above it means the model is now worse than knowing nothing. The end of that road is `nan`.

## Two curves at scale: why large runs underfit

Lesson 36 taught the two-curve picture: training loss keeps falling, validation loss turns upward, and the gap between them is overfitting. Lesson 41's small GPT showed it after 750 steps, because it had far more parameters than its 2,500 characters of text could keep busy.

Look at the table above again. The two curves lie on top of each other, crossing back and forth with the noise of the batches, and both are still falling at the last step. That is the picture of a large run. When the data stream is so long that each example is seen once, or a handful of times, a fresh training batch is exactly as unseen as the validation set. There is nothing to memorise, so there is no gap. And because the data has not run out when the compute budget does, the loss is still improving at the end. Such a model **underfits**: it has not extracted everything its data could teach. Lesson 66's scaling laws describe this regime, in which more compute keeps buying a lower loss.

The validation curve still earns its place. It catches a training stream that repeats itself, and it is the reference when the stream goes wrong, as we are about to see. And overfitting returns the moment the data is small again, which it will be when we fine-tune.

## A fault, seen through the diagnostics

The example repeats the run with one change. For eight steps, 201 to 208, the data stream delivers garbage: random characters, as if one shard of the dataset were corrupted.

```text
2. The same run, but steps 201-208 are fed garbage
   step      lr   train     val  grad norm  update/weight
    198  0.0062   0.552   0.588       0.45         0.0032
    200  0.0061   0.606   0.582       0.67         0.0033
    201  0.0061   7.332   0.580       1.66         0.0041
    202  0.0060   7.741   0.580       1.77         0.0051
    204  0.0060   7.268   0.585       1.73         0.0066
    208  0.0058   7.384   0.619       1.55         0.0088
    209  0.0058   0.745   0.630       0.63         0.0079
    212  0.0057   0.701   0.654       0.50         0.0057
    220  0.0053   0.677   0.655       0.53         0.0035
    240  0.0046   0.561   0.609       0.45         0.0027
    280  0.0032   0.540   0.533       0.42         0.0019
```

Read it column by column. The learning rate is innocent: it follows its schedule throughout. The training loss leaps from 0.6 to above 7, more than twice the loss of uniform guessing: the model is confidently wrong, which is what a model trained on sentences should be on random characters. The gradient norm triples. The validation loss, at the first bad step, has not moved at all. It worsens only over the following steps, as the weights are dragged towards the garbage, and it peaks after the garbage has stopped. The update-to-weight ratio climbs to nearly three times its previous value and takes a dozen steps to settle.

That combination is the signature of a **data fault**: the training loss jumps at once, with no warning in the other signals, and the validation loss follows late. An **optimisation instability** reads differently. There the update-to-weight ratio and the gradient norm move first, the learning rate column is often the culprit, and training and validation loss rise together. Exercise 3 has two such runs.

A spike this size is easy to flag automatically. The example compares each step's training loss with the median of the previous twenty:

```python
flagged = [i + 1 for i in range(20, STEPS) if train_loss[i] > 1.5 * np.median(train_loss[i - 20:i])]
```

```text
3. Steps whose training loss is more than 1.5 x the median of the previous 20: [201, 202, 203, 204, 205, 206, 207, 208]
```

## What causes spikes, and what teams do about them

The causes fall into three groups. Unusual data: corrupted files, a long run of one repeated token, text unlike anything else in the stream. Steps that are too large for the current shape of the loss: a peak learning rate that is too high, a warmup that is too short. And numerical trouble of the kind lesson 67 described. Often it is a combination, a batch that would be harmless at another moment meeting the model in a fragile state.

The general remedies are few. Lower the learning rate or lengthen the warmup. Clip gradients, or clip tighter. Skip the offending batches. And when a spike has done damage, go back to a checkpoint from before it. One published account of a very large run describes about twenty spikes in the course of training, despite gradient clipping. The team restarted from a checkpoint about a hundred steps before each spike and skipped a few hundred batches, after which the spike did not return. They also reported that the same batches caused no spike when fed to the model from a different checkpoint, so the batches were not simply bad data.

Our toy can try the same repair, since we kept a checkpoint at step 150:

```python
repaired = train(copy.deepcopy(checkpoint), STEPS, skip_steps=BAD)
```

```text
4. Final loss on all the held-out text
   healthy run                                           0.416
   fault, carried on regardless                          0.467
   fault, restarted from step 150, bad batches skipped   0.424
```

The run that carried on recovered most of the lost ground within a hundred steps, and its curve looked ordinary again. But it never caught up: it finished clearly behind. Going back and skipping the bad batches recovers almost everything, at the price of redoing 50 steps and giving up eight batches of data. That is the calculation a team makes each time: the cost of the rewind against the cost of carrying the damage.

## Evaluating a base model: perplexity

The run is over. How good is the model? The first number is the one already in the log, the loss on held-out text, usually reported as **perplexity**: `perplexity = exp(loss)`. It reads as the number of equally likely options the model is, in effect, choosing between at each step. It only means something beside a baseline:

```text
5. Perplexity = exp(loss): how many characters the model is, in effect, choosing between
   guessing uniformly among 26 characters       26.00
   guessing by character frequency              17.50
   the model, held-out text from the generator   1.52
   the model, familiar words in a new order      2.92
```

Knowing which characters are common brings 26 down to 17.5. The model brings it to 1.5: on average it is nearly certain of the next character. The last row is the caution. On sentences made of the same words in orders the generator never produces, perplexity almost doubles. Perplexity is a property of a model and a text together. Two perplexities can be compared only on the same text, split into tokens the same way.

## Probes, benchmarks and reading samples

A low perplexity says the model predicts well on average. It does not say what the model can do. For that, ask it things whose answers you know. A **probe** is a prompt with a known continuation.

```python
def complete(prompt, n):
    """Greedy decoding: append the most probable next character, n times."""
    out = prompt
    for _ in range(n):
        context = np.array([[chars.index(c) for c in out[-CONTEXT:]]])
        out += chars[int(np.argmax(loss_and_gradient(w, context, np.array([0]), False)[1]))]
    return out[len(prompt):]
```

```text
6. Probes: prompts with a known continuation (greedy decoding)
   local        the old map...   expected 'maker'  got 'maker' ok
   local        in the mor...    expected 'ning'   got 'ning'  ok
   local        without a w...   expected 'ord'    got 'ord'   ok
   local        the high p...    expected 'ass'    got 'ass'   ok
   long-range   the expl...      expected 'orer'   got 'ore '  WRONG
   long-range   before the r...  expected 'ain'    got 'ive'   WRONG
   long-range   a quiet val...   expected 'ley'    got 'ler'   WRONG
   unseen word  the gla...       expected 'cier'   got ' map'  WRONG
   4 of 8 correct
```

"Four of eight" is nearly useless as a number. The pattern is informative. Every probe that can be answered from the last three characters is right. Every probe that needs to remember more is wrong: in the training stream `ore` is followed by a space (as in "before ") just as often as by an `r` (as in "explorer"), and three characters cannot tell the two apart. And it cannot produce a word it never saw. Reading which items fail tells you what kind of model you have: here, one with a memory of three characters.

That limit also means our toy cannot be given the standard probe for a real base model, the **few-shot prompt**. A base model continues text; it does not reliably follow instructions. So the task is written as a pattern for it to continue, with several solved examples and one left open, such as `France: Paris. Japan: Tokyo. Kenya:`. If the continuation is "Nairobi", the model has both the knowledge and the ability to pick up a pattern from context. Much of what is known about base models was measured this way.

**Benchmark suites** are large fixed collections of such tasks with an agreed scoring rule, which makes models comparable. They have two standing weaknesses. **Contamination** (lesson 61): if benchmark items, or close copies, were in the training data, the score measures memory. **Saturation**: once strong models all score near the top, the benchmark no longer separates them, and small differences are noise. Scores also shift with the wording and layout of the prompt.

Finally, sample from the model and read what it writes.

```text
7. A sample to read:
   the ride folvelley beforer in the at dawn. the rivea long the river in the long. the mornin the long raker crosse
```

A perplexity of 1.52 sounded excellent. The sample shows what it buys: real fragments, invented words ("folvelley"), and sentences that lose their thread after a few characters. No number in this lesson would have told you that as quickly. Teams keep a fixed set of prompts and read the samples from each checkpoint side by side.

## Common mistakes, and how to know it is working

*   **Watching one heavily smoothed loss curve.** Smoothing hides spikes, and the loss alone can say that something is wrong but never why.
*   **Logging the gradient norm after clipping, or the learning rate from the plan.** Log what happened, not what was intended.
*   **Averaging diagnostics over the whole model.** One part that is not learning disappears in the average (exercise 4).
*   **Comparing perplexities across different texts or tokenisers**, or reporting a benchmark score without reading a single output.
*   **Judging a base model as if it were an assistant.** Asked a question, it may continue with another question. That is correct behaviour for a text predictor.

A run is healthy when the first loss is near `log(vocabulary size)`; training and validation loss fall together; the gradient norm stays below the clipping limit with rare exceptions; the update-to-weight ratio moves smoothly with the schedule; throughput is steady; and samples at fixed prompts improve from checkpoint to checkpoint. A caution on the remedies: skipping batches by reflex can hide a broken data pipeline. If spikes recur on the same data, fix the data.

## What the toy leaves out, and where this leads

Our run is 400 steps and we could afford to measure validation loss at every one. A real run measures it on a small fixed subset every few hundred or thousand steps, runs the larger evaluations as separate jobs on saved checkpoints, tracks the diagnostics for every layer, and sends alerts when a signal leaves its usual range. Our fault was planted where we knew to look. A real one arrives unannounced, and the diagnosis is a judgement made by people comparing hypotheses against the log, which is why the log must already contain the columns they will need.

With that, the base model is trained, watched and measured. It predicts text well and it is not yet useful to talk to. Lesson 71 begins the next stage: instruction tuning, which turns a text predictor into an assistant.

---

*"The logbook is dull on every evening but one, and on that evening it is the only thing that knows where you have been."*

**End of Lesson 70**

---
