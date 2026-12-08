
# Lesson 89: Circuits: tracing how a model computes an answer

## Three ropes and one bell

At the top of the pass there is a bell that rings in the valley station, and three ropes run down the mountain to it. Our explorer wants to know which rope rings the bell. Watching does not settle it: all three ropes twitch when the bell rings. So they do what any engineer would. They hold one rope still and see whether the bell still sounds. Then they try something subtler: they tug one rope by hand, at a moment when nobody is ringing, and listen.

Lessons 87 and 88 were about watching. A probe reads what a layer holds, and a sparse autoencoder lists the features in it. Both are **observations**, and Lesson 87 ended with the stamp that could be read and was not used. This lesson is about holding ropes and tugging them: **interventions**. We change something inside the network during a forward pass and measure what happens to the output. That is the only way to learn how a model computes an answer, as opposed to what it happens to contain.

## From what is represented to how it is computed

The parts we intervene on are called **components**. In a transformer the natural components are each attention head, each MLP layer, and the vector at each position that they all read from and add to (Lesson 40 called this the residual connection). A **circuit** is a small set of components, and the connections between them, that together implement one behaviour of the model.

Two interventions do most of the work:

*   **Ablation**: remove a component's contribution and measure how much the behaviour suffers.
*   **Activation patching**: run the model on two inputs, copy one component's activation from one run into the other, and measure how much of the first run's behaviour comes with it.

As in the last two lessons, we work on a model small enough, and a task simple enough, that the right answer is known in advance.

## The worked example: a pointer task

The input is six letters followed by a pointer, and the answer is the letter the pointer points to. For the input `g a c h b f 1` the answer is `g`, the first letter. For `g a c h b f 4` it would be `h`.

We know the structure of this task completely. The answer depends on exactly one of the six letters, the pointer says which, and the other five are irrelevant. Whatever the trained model does inside, a correct account of it must agree with that.

The model is Lesson 40's attention layer with one change: it has three heads instead of one, each with its own query, key and value matrices, and each adding its output to the vector at the last position. Only the last position (the pointer) has to produce an answer. It reaches 100.0% accuracy on 1,000 new sequences. (How a trained model shares the work among its heads depends on its random starting weights. This starting seed was chosen, after trying a few, because the result is instructive; with another seed the heads divide the work differently, and the methods below apply in the same way.)

The one piece of new machinery is a hook. The forward pass names three of its intermediate values, and lets the caller replace any of them on the way through:

```python
    def site(name, value):
        if edit and name in edit:
            value = edit[name](value)
        cache[name] = value
        return value

    X = site("embed", p["tok"][x] + p["pos"])                    # (batch, 7, d_model)
    last = X[:, -1]                                              # the pointer position asks the question
    q = last @ p["Wq"]                                           # (heads, batch, d_key)
    K = X @ p["Wk"][:, None]                                     # (heads, batch, 7, d_key)
    A = site("pattern", softmax((K @ q[..., None])[..., 0] / np.sqrt(d_key)))   # (heads, batch, 7)
    mix = (A[:, :, None, :] @ X)[:, :, 0]                        # each head's attention-weighted average of X
    out = site("head_out", mix @ p["Wv"])                        # (heads, batch, d_model)
    resid = last + out.sum(axis=0)                               # residual: every head adds its output
```

The three sites are `embed` (the vector at each of the 7 positions before attention), `pattern` (each head's attention weights) and `head_out` (what each head adds to the last position). Every experiment below is one call to `forward` with an `edit`. Libraries for interpretability on real models are built round the same idea.

## Observation first: reading the attention pattern

Start with what can be seen without intervening. An **attention pattern** is the row of weights saying how much a head draws from each position.

```text
1. Attention from the pointer position, for the input  g a c h b f 1  (answer: g)
                g     a     c     h     b     f     1
   head 0    0.88  0.00  0.05  0.00  0.00  0.05  0.00
   head 1    0.98  0.00  0.02  0.00  0.00  0.00  0.00
   head 2    0.28  0.06  0.08  0.25  0.11  0.14  0.09
   Average attention on the pointed-to letter:  head 0: 0.91,  head 1: 0.99,  head 2: 0.23
```

Heads 0 and 1 look almost entirely at the letter the pointer points to. Head 2 spreads its attention around. A natural story writes itself: heads 0 and 1 fetch the answer, head 2 does something else. Hold on to that story. It is a hypothesis, and we have not yet tested any of it.

## Ablation: switch a component off

To ablate a head we overwrite its output. **Zero-ablation** sets it to zero. **Mean-ablation** sets it to the head's average output over many inputs, which removes what the head says about this particular input while keeping its output at a typical size.

```python
def ablate(heads, kind):
    def edit(out):
        out = out.copy()
        for h in heads:
            out[h] = 0.0 if kind == "zero" else out[h].mean(axis=0)   # mean over the 1,000 inputs
        return out
    ablated, _ = forward(params, x, {"head_out": edit})
    return (ablated.argmax(axis=1) == y).mean(), softmax(ablated)[rows, y].mean()
```

```text
2. Ablation (guessing among 8 letters would score 12.5%)
   heads removed     zero-ablation accuracy    mean-ablation accuracy    probability of the right answer
   [0]                   100.0%                   100.0%                     0.972
   [1]                    98.7%                    95.9%                     0.837
   [2]                   100.0%                   100.0%                     1.000
   [0, 1]                 16.0%                    17.1%                     0.148
   [0, 1, 2]              13.4%                    13.5%                     0.126
```

Head 2 can be removed with no effect at all. That part of the story holds.

Now look at head 0. It puts 0.91 of its attention on the right letter, and removing it leaves accuracy at 100.0%. Removing head 1 costs a few points. On this evidence alone you would conclude that no single head matters much. Then remove heads 0 and 1 together, and accuracy falls to 17.1%, close to guessing.

The two heads are **redundant**. Each carries enough of the answer for the model to get it right alone, so removing either one changes little. This is the most common way ablation misleads: a component can be doing real work and show no effect when removed, because something else covers for it. The last column gives a hint that accuracy hides: without head 1 the model's probability for the right answer drops to 0.837. Accuracy only moves when the answer flips. A finer measure moves sooner.

Why mean-ablation as the default? A zero is a value the rest of the model may never have seen from that head, so some of the damage from zero-ablation can come from the strangeness of the input and not from the missing information. Here the two agree closely. In a deep model they can differ a great deal.

## Activation patching: copy from a clean run

Ablation asks "what breaks without this?". **Activation patching** asks a sharper question: "which component carries the information that makes the answer what it is?"

It needs two inputs. The **clean** input is one where the model behaves as we want to explain. The **corrupted** input is a deliberately changed version, on which the right answer is different. Run both. Then run the corrupted input again, but at one site, overwrite the activation with the one saved from the clean run. If the output moves back towards the clean answer, that site carries information that distinguishes the two inputs.

We score it on a scale from 0% (no better than the corrupted run) to 100% (as good as the clean run), using the gap between the logit of the clean answer and the logit of the corrupted answer:

```python
def patching_scores(x_corrupt):
    """Run the corrupted input, copy ONE activation in from the clean run, and measure how far the
    output moves back: 0% = no better than the corrupted run, 100% = as good as the clean run."""
    y_corrupt = x_corrupt[rows, x_corrupt[:, -1] - n_letters]      # the answer to the corrupted input
    gap = lambda lg: (lg[rows, y] - lg[rows, y_corrupt]).mean()   # logit of clean answer minus corrupted answer
    low, high = gap(forward(params, x_corrupt)[0]), gap(logits)
    scores = []
    for _, name, where in patches:
        def edit(value):
            value = value.copy()
            value[where] = clean[name][where]            # the patch: clean activation into the corrupted run
            return value
        scores.append((gap(forward(params, x_corrupt, {name: edit})[0]) - low) / (high - low))
    return scores
```

We use two different corruptions. **Corruption A** keeps the pointer and changes the letter it points to. **Corruption B** keeps all the letters and moves the pointer.

```text
3. Activation patching: share of the clean behaviour restored by copying one activation from the clean run
   patched from the clean run              corruption A: letter changed    corruption B: pointer changed
   embedding at the pointed-to position          100.0%                          0.0%
   embedding at the other five letters             0.0%                          0.0%
   embedding at the pointer position               0.0%                        100.0%
   output of head 0                               41.2%                         41.4%
   output of head 1                               56.5%                         57.6%
   output of head 2                                2.4%                          1.3%
   output of heads 0 and 1                        97.6%                         98.9%
   attention pattern of heads 0 and 1              0.3%                         98.9%
```

Read the first three rows under corruption A. Restoring the vector at the pointed-to position restores everything. Restoring the other five letters, all of them at once, restores nothing. That is the known structure of the task, found by experiment: one position matters.

The head rows now give what ablation could not: a share for each head. Head 0 carries about 41% of the answer and head 1 about 57%, and head 2 almost nothing. Head 0, which ablation scored as dispensable, carries two fifths of the result. The shares add up to 100% here because every head writes directly to the output. In a deep model, later layers react to what earlier ones did, and shares need not add up.

## Why the attention pattern alone is not an explanation

The last row of the table is the important one. Under corruption A, patching in the clean attention patterns of heads 0 and 1 restores 0.3%. Under corruption B, it restores 98.9%.

Under corruption A the heads look at the same position in both runs. What differs is the letter found there. So where a head looks tells you nothing about why the answer is `g` and not `c`. A pattern shows **where** a head reads from. It does not show **what** it copies from that place (that is the job of the value matrix `Wv`), or whether anything downstream uses the result.

This lesson has now shown three separate gaps between an attention pattern and an explanation:

*   Head 0 attends strongly to the right letter, and removing it changes no answers.
*   Heads 0 and 1 have the same patterns on the clean and corrupted inputs of corruption A, while the model's answers differ.
*   Head 2's pattern suggests it gathers something from everywhere. Causally it contributes about 2%.

Whether attention weights can be read as explanations has been argued over in published work for years. The safe position is the one we took in the section on observation: a pattern is a hypothesis about a mechanism, to be tested by intervention.

## The circuit

Putting the experiments together, the circuit for this behaviour is:

1.  The pointer token's vector, at the last position, forms the queries of heads 0 and 1 (corruption B: patching that one position restores 100%).
2.  Those queries select the pointed-to position. The selection depends on the pointer and not on which letters are present (under corruption A, swapping in the clean patterns changes nothing).
3.  Each of the two heads copies the vector found there through its value matrix and adds it to the last position (41% and 57%).
4.  The output layer reads the letter from that sum.

Head 2 is not part of it. This matches what the task requires, and each step rests on a measurement, which is the standard a circuit claim should meet.

## Limits

**Results depend on the corrupted input.** The two columns of the patching table disagree on almost every row, and both are correct. Patching finds the components that carry the **difference** between the clean and corrupted inputs. Corruption A isolates the route by which the letter's identity travels. Corruption B isolates the route by which the choice of position travels. Neither shows the whole computation, and a badly chosen corruption (random noise, say) can produce results that describe the oddness of the corrupted input more than the model.

**Effects can be distributed and redundant.** Our two heads backed each other up. In large models, published circuit studies have also found backup components that stay quiet until the main ones are removed and then take over. Single-component ablation understates the importance of anything that has cover.

**The measure matters.** Accuracy said head 0 was unnecessary. Probability and the logit gap said otherwise.

**A circuit is a claim about a set of inputs.** Ours was tested on one distribution of sequences. It says nothing about inputs outside it.

## Common mistakes, what changes at scale, and how to know it is working

*   **Stopping at the pattern.** Any diagram of "what the model attends to" needs an intervention behind it.
*   **Ablating one component at a time and concluding nothing matters.**
*   **Using one corruption.** Use at least two that differ in what they change, and say which was used.
*   **Reporting only the components that fit.** Report what share of the behaviour the proposed circuit accounts for (here 97.6% and 98.9%), so the reader can see what is left over.

At scale the method is the same and everything is harder. A real model has many layers, so components feed each other and effects stop adding up. There are thousands of components and many token positions, so patching each in turn is expensive, and published work uses gradient-based approximations to rank candidates first. Clean and corrupted prompts have to be written with care, and the published circuits that exist were found in small models, for narrow behaviours on narrow families of prompts, with a great deal of effort. More recent published work traces connections between dictionary features of the kind built in Lesson 88, instead of whole heads. None of it yet amounts to reading a large model's reasoning off its weights.

Do not use these methods to make claims about a model's behaviour in general from a circuit found on one prompt family. A circuit analysis is working when the proposed components, patched in alone, restore most of the behaviour; when removing them together destroys it; when the result survives a second kind of corruption; and when it predicts something you then check.

## Where this leads

Our explorer now knows which ropes ring the bell, and has learned to distrust a rope merely for twitching. One intervention remains. If a property is a direction in a layer (Lesson 87), then pushing the activations along that direction should change what the model does. Lesson 90 tries it: steering a model from the inside, and editing what it has learned.

---

*"Every rope twitches when the bell rings; to find the one that rings it, hold each still in turn, and then hold two."*

**End of Lesson 89**

---
