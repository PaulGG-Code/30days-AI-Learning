
# Lesson 98: Open problems: what nobody knows yet

## The edge of the map

Old maps marked the limit of the surveyed country honestly: the coastline stops, and the paper beyond it is blank. Our explorer has spent ninety-seven lessons inside the surveyed country. This lesson walks its edge.

Everything in this course so far has been something somebody knows how to do. This lesson is a list of things nobody knows how to do, or nobody understands, at the time of writing. That is not an embarrassment for the field. It is where the work is, and a reader who has built a small version of every stage is equipped to understand each of these questions and to work on some of them.

## How to read this map

For each problem there are three things: what is known, why it is hard, and what progress would look like. There are no predictions and no dates. Nobody knows which of these will be solved soon, which will turn out to have been the wrong question, and which will still be open when this lesson is old.

Be careful with the word "solved". A higher benchmark score is not a solution, and a method that reduces a problem is not one that removes it. The first problem below is demonstrated for real, at toy scale, so that you can see the difference between a mitigation and an answer.

## One open problem in your hands: forgetting

A person who learns to recognise the digits 5 to 9 does not lose the digits 0 to 4. A neural network trained in the ordinary way does. This was described in 1989 by McCloskey and Cohen, who called it catastrophic interference; it is now usually called **catastrophic forgetting**. Learning from a stream of new things without losing old ones is **continual learning**.

The example trains the small network of lesson 35 on task A, the handwritten digits 0 to 4, and then goes on training the same network on task B, the digits 5 to 9:

```python
net = train(new_network(), XA, yA, seed=1)
after_A = {k: v.copy() for k, v in net.items()}            # keep a copy to restart from
report("1. after training on A", net)
```

```text
   accuracy on test images            task A    task B   average   A, told it is 0-4
   1. after training on A               99.6%      0.0%     49.8%           99.6%
   2. then trained on B                  0.0%     97.0%     48.5%           89.3%
   3. trained on B + 25 replayed        79.7%     97.0%     88.4%           98.1%
   4. trained on A and B together       98.5%     96.2%     97.3%           99.2%
```

Row 2 is the phenomenon. After learning B, accuracy on A has gone from 99.6% to zero. Not lower: zero. And it is fast:

```text
Task-A accuracy during the training on B, pass by pass:
   pass                 0     1     2     3     5    10    20
   plain             100%   40%   11%    2%    0%    0%    0%
   with replay       100%   87%   82%   79%   80%   80%   80%
```

Why? Gradient descent changes whatever weights reduce the loss on the data in front of it. While it trains on B, nothing in the loss mentions A, so nothing protects what A needed. The last column of the table shows where the damage is. If the network is told the answer is one of 0 to 4, it still gets 89% right. Most of the knowledge is not erased. The output layer has learned never to say "0" to "4", because during task B those answers were always wrong, and the features underneath have drifted somewhat as well.

### A mitigation: replay

The simplest remedy is **replay**: keep a few examples of the old task and mix them into the new training.

```python
            if replay is not None:
                old = rng.integers(0, len(replay[1]), size=8)
                xb, yb = np.vstack([xb, replay[0][old]]), np.concatenate([yb, replay[1][old]])
```

```text
Replay stored 25 of 640 task-A images (4%) and made every step 25% larger.
It won back 80 points of accuracy on A; the gap to training on everything together is still 19 points.
```

Twenty-five stored images, five per digit, bring task A back from 0% to 80%. That is a real improvement, and it is not an answer. It costs storage and a quarter more computation per step. It requires keeping old data, which may be impossible when the data was private, licensed for a time, or simply too large. It leaves a gap of 19 points to row 4. And with a long sequence of tasks, a fixed memory is shared ever more thinly (exercise 4).

Row 4 is how the problem is avoided in practice: keep all the data and train on everything together. Large language models are built this way. They are retrained or fine-tuned on mixtures that include the old data, and new knowledge is often supplied through retrieval and the context window (lessons 43 and 78) without changing the weights at all. Other published methods protect the weights that mattered for old tasks, or give each task some parameters of its own.

**Why it is hard.** One set of weights serves every task, and the learning rule has no term for the past. **Progress would look like** a system that learns continually from a stream, keeps what it knew at a measured rate, and does not need to store and revisit everything it has seen.

Our toy is the harshest version of the problem: two tasks with no overlap and one shared output layer. A large pretrained model fine-tuned on new material forgets more gradually. It does forget.

## Open problems about learning

### Why trained networks generalise

**Known.** Networks with far more parameters than training examples can memorise completely random labels, and the same networks, trained on real data, do well on examples they have never seen. Lesson 95's double descent is one face of this. Classical reasoning, which bounds test error by counting parameters, predicts failure where there is success. Part of the explanation seems to be that gradient descent, among the many solutions that fit the data, tends to find simple ones, as the minimum-norm rule did in lesson 95.

**Hard because** the answer depends on the data, the architecture and the optimiser together, and no theory yet predicts from first principles how well a given network will do on a given task. The scaling laws of lesson 66 are measurements, not derivations.

**Progress would look like** a theory that predicts test performance before training, and says in advance where generalisation will fail.

### Sample efficiency

**Known.** Lesson 97's large scenario used 7.5 trillion words. A person reading eight hours a day for eighty years would get through less than a thousandth of that, and people become fluent on far less than a lifetime of reading. A trained model can pick up a new pattern from a few examples in its prompt, which is called in-context learning, but that leaves no trace in its weights.

**Hard because** nobody knows what gives people their efficiency: structure present from birth, learning by acting in the world, senses other than text, or something not yet named. The comparison is not even clean, since a child's experience is not a text file.

**Progress would look like** equal ability from orders of magnitude less data.

### Efficiency

**Known.** Lesson 97 priced the compute. The human brain runs on roughly twenty watts. Quantisation, distillation and caching (lessons 79 and 80) reduce the cost of a given model by useful factors.

**Hard because** it is not known how much of today's cost is necessary. It might be the price of the capability, or of the method.

**Progress would look like** the same ability for orders of magnitude less computation in training and in use, or a proof of how much is needed.

## Open problems about reliability

### Truthfulness, and knowing what it does not know

**Known.** Language models produce fluent statements that are false. The training objective rewards likely text, and likely is not the same as true. Retrieval with sources (lesson 43) and training a model to decline help; they do not remove the problem. Exercise 3 shows the smallest version: a network that has never seen the digits 5 to 9 gives every one of them a label from 0 to 4, and no confidence threshold cleanly separates what it knows from what it does not.

**Hard because** a model has access to text, not to the world, and "I do not know" requires an accurate picture of the limits of its own knowledge. Training that rewards helpfulness also rewards a confident guess.

**Progress would look like** stated confidence that matches how often the model is right, including on questions unlike its training data, and claims that can be checked against sources.

### Robustness

**Known.** Performance falls on inputs unlike the training data. Inputs can also be crafted to cause failure: small deliberate changes to an image that change a classifier's answer, and for language models, jailbreaks and instructions hidden inside documents (lessons 45 and 92). Layers of safeguards (lesson 94) reduce the rate of success.

**Hard because** the space of possible inputs is beyond listing. The defender must cover all of it and the attacker needs one gap. And to a language model, instructions and data are both just text.

**Progress would look like** attack success that stays low against attackers who adapt to the defence, and guarantees that hold for whole classes of input, not only for the cases tested.

### Long tasks

**Known.** Agents (lessons 77 and 78) can carry out tasks of many steps, and errors compound. If each step succeeds 99 times in 100 and nothing catches the failures, a hundred steps succeed `0.99 ** 100`, about 37% of the time. Good agents notice and repair some errors, which is why they do better than that arithmetic.

**Hard because** the worst errors are the ones not noticed, long tasks strain memory and judgement (when to stop, when to ask), and evaluating them is slow and costly (lesson 91).

**Progress would look like** dependable completion of tasks that take a person days, with a measured rate of unrecoverable mistakes.

## Open problems about understanding

### What is computed inside

**Known.** Lessons 87 to 90 read information from activations, separated features, traced circuits for particular behaviours and steered a model by its internals. These methods work on parts of models and on chosen behaviours.

**Hard because** of scale, of superposition (lesson 88), and of verification: an explanation can be plausible and incomplete, and "readable is not the same as used" (lesson 87). Whether a full account of what a large model computes is possible at all is itself an open question.

**Progress would look like** explanations that predict behaviour on new inputs, that state how much of the computation they cover, and that find a fault before it shows in behaviour.

### Whether stated reasoning is the real reasoning

**Known.** Models that write out their reasoning before answering often answer better (lesson 75). But the written reasoning is itself generated text. Published experiments have found cases where an answer was swayed by something in the prompt that the written reasoning never mentioned.

**Hard because** there is no direct record of "the real reason" to compare against. Getting one is the previous problem.

**Progress would look like** ways to measure how faithfully the text reflects the computation, and training methods that make it do so.

## Open problems about control

### Specifying and verifying what we want

**Known.** Lesson 93: a trained system pursues what was measured, which is never exactly what was meant, and good behaviour on the cases tested does not establish good behaviour elsewhere. This is the **alignment** problem.

**Hard because** what people want is difficult to state completely and people disagree about it. Testing covers finitely many situations. And the more capable the system, the better it is at finding the gap between the specification and the intent, and the harder it is to rule out that it behaves differently when tested (lesson 91).

**Progress would look like** evidence about a system's behaviour in situations that were not tested, from interpretability and evaluation together, and methods of oversight that keep working as capability grows.

### Evaluating what matches or exceeds the evaluator

**Known.** Lesson 91: benchmarks saturate, and marking an answer requires someone, or something, able to tell whether it is right. Some tasks have answers that are hard to find and easy to check (lesson 76). Many do not.

**Hard because** checking can be as hard as doing, and a model used as a judge passes on its own blind spots.

**Progress would look like** evaluation methods whose own reliability has been demonstrated, on cases where the truth later became known.

## A different kind of open question

One question is not an engineering problem. Could systems like these have experiences, or interests of their own that matter morally?

This is unresolved. Researchers who study it seriously, in philosophy, neuroscience and machine learning, disagree, and they disagree partly because there is no accepted scientific theory of consciousness to apply. The usual evidence is of little help in either direction. A language model's statements about itself were learned from human writing about human experience, so they would be much the same whether or not anything lay behind them. Behaviour alone does not settle it, and neither does knowing the arithmetic, since we know a good deal of the brain's chemistry without that settling the question for brains.

It matters because both mistakes have costs: treating as a mere object something that has interests, or attributing feelings to something that has none and being misled by it. This lesson asserts neither answer. Progress would look like theories of experience precise enough to test, and methods, perhaps from interpretability, for checking whether what a system says about itself corresponds to anything inside it.

## Common mistakes when reading about open problems

*   **Taking a benchmark for the problem.** A test of forgetting, truthfulness or robustness covers some cases. Passing it is evidence, not a solution.
*   **Taking a mitigation for an answer.** Replay took us from 0% to 80%. The honest report includes the 19 points still missing and what the 80 cost.
*   **Taking a toy for the real thing.** Our network shows that forgetting exists and why. It does not show how a large model forgets, or how much.
*   **Believing dates.** Confident timelines for any problem on this map, in either direction, are not knowledge.

How would you know a claimed advance is real? By the habits of lessons 95 and 96: what was measured, against which baseline, on how many runs, and has anyone reproduced it. And when not to struggle with an open problem at all: when you can go round it. If you can keep the old data and retrain, do that.

## Where this leads

Our explorer has now seen the whole surveyed country and stood at its edge. One thing remains, and it is the oldest test there is: to build the thing. Lessons 99 and 100 are the grand capstone. In lesson 99 you build and train your own small language model, from tokeniser to trained weights. In lesson 100 you turn it into an assistant, evaluate it honestly and serve it.

---

*"The blank part of the map is not a failure of the mapmakers; it is an invitation, and the honest ones drew its edge clearly."*

**End of Lesson 98**

---
