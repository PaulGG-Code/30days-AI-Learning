
# Lesson 54: Information theory: entropy, cross-entropy and why the loss is what it is

## The signal lamp

From a ridge, our explorer sends reports to base camp with a signal lamp: short flash, long flash. Every flash costs time and oil. It does not take long to see that "all well", sent every evening, deserves a very short signal, and that "avalanche" can afford a long one, because it is almost never sent. The best codebook depends on how often each message is expected. Guess those frequencies well and the reports are short. Guess them badly and oil is wasted every night.

That is the central idea of **information theory**, the subject Claude Shannon founded in a 1948 paper: the amount of information in a message is measured by how unexpected it was, and a good predictor and a good compressor are the same thing. It is also the last piece of mathematics this stage needs. Lesson 53 showed that a language model's loss is a negative log-likelihood. This lesson explains what that number measures, in what units, and why it is the right thing to minimise.

The example file is `entropy_cross_entropy_and_compression.py`. Most of the lesson uses one tiny source of four tokens, and then a small text with the character models of Lesson 39.

## Surprise: `-log(p)`

How surprising is an event that had probability `p`? Three requirements settle the answer. A certain event (`p = 1`) should carry no surprise. Rarer events should carry more. And the surprise of two independent events together should be the sum of their surprises, even though their probabilities multiply. The function that turns multiplication into addition is the logarithm, and so **surprise** (also called information content) is `-log(p)`.

The base of the logarithm sets the unit. With base 2 the unit is the **bit**: one bit is the surprise of a fair coin flip. With the natural logarithm the unit is the **nat**. They differ only by a constant factor, like inches and centimetres: 1 nat is 1.4427 bits. Information theory usually speaks in bits; machine-learning code, including every loss this course has printed, uses nats, because `np.log` is the natural logarithm.

```text
   probability    bits (log base 2)    nats (natural log)
           1.0                0.000                 0.000
           0.5                1.000                 0.693
          0.25                2.000                 1.386
           0.1                3.322                 2.303
          0.01                6.644                 4.605
         0.001                9.966                 6.908
   two independent events add: -log2(0.5 * 0.25) = 3 = 1 + 2 bits.   1 nat = 1.4427 bits
```

Halving the probability adds exactly one bit. An event with probability 0.001 carries about 10 bits: it is as surprising as calling ten coin flips correctly in a row.

## Entropy: the average surprise

A **source** emits outcomes according to a distribution. Its **entropy** is the average surprise per outcome, where the average is the expectation of Lesson 53: each outcome's surprise weighted by its probability.

```python
def entropy(p):
    """Average surprise, in bits, of a source that emits outcome i with probability p[i]."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]                                   # an outcome that never happens adds nothing
    return -(p * np.log2(p)).sum()
```

```text
   fair coin 1.000   coin that lands heads 90% 0.469   coin that always lands heads 0.000   fair 8-sided die 3.000
   source {'the': 0.5, 'a': 0.25, 'map': 0.125, 'river': 0.125}
   surprise of each token: [1. 2. 3. 3.] bits   entropy = 1.750 bits per token
   average surprise of 10,000 sampled tokens: 1.752 bits
```

Entropy measures uncertainty. It is zero when the outcome is certain, and largest when every outcome is equally likely, where it equals `log2(K)` for `K` outcomes: 1 bit for a fair coin, 3 bits for a fair eight-sided die. A coin that lands heads 90% of the time has less than half a bit: its flips are mostly predictable.

Our worked example is the four-token source in the second line. Its tokens carry 1, 2, 3 and 3 bits, and its entropy is `0.5 * 1 + 0.25 * 2 + 0.125 * 3 + 0.125 * 3 = 1.75` bits per token. Entropy is a property of the source alone. Nobody's model is involved yet.

## Prediction is compression

Now the signal lamp. We want to write tokens as strings of 0s and 1s, using as few as possible. The obvious code spends 2 bits on each of four tokens. A better one gives each token a word whose length **is its surprise**: 1 bit for "the", 2 for "a", 3 each for "map" and "river".

```python
code = {"the": "0", "a": "10", "map": "110", "river": "111"}           # no word starts another word
fixed = {"the": "00", "a": "01", "map": "10", "river": "11"}            # the obvious 2-bit code
```

No code word is the beginning of another, so a stream of bits can be cut back into words without any separators. The example encodes a real message and decodes it again:

```text
   message: a the the the map river a a a river map the map the a the
   encoded: 1000011011110101011111001100100   (31 bits; the 2-bit code needs 32)
   decodes back to the same message: True
   all 10,000 tokens: 17,515 bits = 1.752 per token   (2-bit code: 20,000; entropy says no code can average below 1.750)
```

On sixteen tokens the saving happens to be a single bit; this stretch contains more rare tokens than usual. Over 10,000 tokens the code averages 1.752 bits each, which is the source's entropy to within sampling noise, against 2 for the fixed code.

This is Shannon's source coding theorem at work: **the entropy is the limit of lossless compression.** No code can average fewer bits per outcome than the entropy of the source, and good codes come very close. The rule for getting there is the one we used: an outcome with probability `p` should cost `-log2(p)` bits. When surprises are not whole numbers, as with real text, a single token cannot be given a fractional word, but a method called arithmetic coding encodes the whole message at once and reaches the ideal total to within a couple of bits.

Read that rule backwards and it is the link between prediction and compression. To compress well you need good probabilities for what comes next. Anything that predicts well, including a language model, is a compressor, and the number of bits it would need is the sum of its surprises.

## Cross-entropy and KL divergence: the price of a wrong model

In practice we never know the true distribution `p`. We have a model `q`, and we build our code, or place our bets, according to `q`. The outcomes still arrive according to `p`. The average surprise we then experience is the **cross-entropy**:

```python
def cross_entropy(p, q):
    """Average surprise, in bits, when outcomes come from p but we predict with q."""
    return -(p * np.log2(q)).sum()

def kl(p, q):
    """Extra bits per outcome paid for using q when the truth is p. Never negative."""
    return (p * np.log2(p / q)).sum()
```

The surprise of each outcome is computed with the model's probability `q`, and it is weighted by how often the outcome really happens, `p`. Here is the same source seen through four models:

```text
   model q                                 cross-entropy H(p, q)   = entropy H(p)   + KL(p || q)
   q = p, the truth             [0.5, 0.25, 0.125, 0.125]     1.750            1.750          0.000
   uniform, knows nothing       [0.25, 0.25, 0.25, 0.25]      2.000            1.750          0.250
   reversed, has it backwards   [0.125, 0.125, 0.25, 0.5]     2.625            1.750          0.875
   overconfident in 'the'       [0.97, 0.01, 0.01, 0.01]      3.344            1.750          1.594
   measured: the code built for the reversed model costs 2.629 bits per token on our message
```

Three facts are visible in the table.

*   **Cross-entropy is never below the entropy**, and equals it only when the model is exactly right. The source's own entropy is a floor that no model can beat.
*   **The gap has a name: the Kullback-Leibler divergence**, or KL divergence, written `KL(p || q)`. It is the number of extra bits per outcome that you pay for believing `q` when the truth is `p`. So `cross-entropy = entropy + KL`, in every row.
*   **These are real costs, not abstractions.** The code built for the reversed model, with a 3-bit word for the most common token, was measured on our 10,000 tokens at 2.629 bits each, as the formula predicts.

Look at the last row. The overconfident model is right about which token is most common, and it is the worst of the four. It gave the other three tokens a probability of 0.01 each, so each of their appearances costs 6.6 bits, and they appear half the time. Cross-entropy punishes confident mistakes severely, and a model that gives probability zero to something that then happens pays an infinite price. That is why Lesson 39 needed smoothing.

## KL is not symmetric

KL divergence is often described as a distance between two distributions. It is not one, because it depends on which distribution you call the truth:

```text
   KL is not symmetric: KL(p || q) = 1.594 bits, KL(q || p) = 0.808 bits
```

`KL(p || q)` averages over what really happens under `p`, so it is large when `q` gives low probability to things that `p` does often. It hardly cares if `q` spends probability on things that never happen. Swap the roles and the penalties swap too.

This matters for language models, because training minimises the first form, with the data as `p` and the model as `q`. The model is pushed hard to give reasonable probability to everything that appears in the data, and is punished only mildly for leaving some probability on continuations that never appear. A model trained this way spreads its bets. That is one reason the sampling methods of Lesson 41 cut off the unlikely tail when generating text.

## Why a language model's loss is cross-entropy

Put the pieces together. The true distribution of the next token, given everything before it, is unknown. What we have is text: samples from it. The model outputs a distribution `q` over the next token. The training loss is the average, over every position in the training text, of `-log q(the token that actually came next)`.

That average is a cross-entropy between the data and the model, estimated from samples in the same way that we estimated the entropy above by averaging over 10,000 sampled tokens. Since `cross-entropy = entropy + KL` and the entropy of language is fixed, whatever it is, lowering the loss can only mean lowering the KL divergence between the data and the model. **Minimising the cross-entropy loss pulls the model's distribution towards the true one, and the unreachable minimum is the entropy of the text itself.** A language model's loss never goes to zero, and should not: language is genuinely uncertain, and a training loss that keeps falling while the held-out loss does not is memorisation, not skill.

This is the same statement as Lesson 53's "training is maximum likelihood", in other words. Maximising the probability of the data, minimising the average surprise, and minimising the bits needed to compress the data are one objective under three names.

## Reading a loss: perplexity and bits per character

Now a real, if tiny, case. The example builds two character models from 1,010 characters of text by counting, as Lesson 39 did, and scores them on 252 characters they were not built from.

```python
n = len(val) - 1                                   # characters predicted: every one after the first
losses = {"uniform over the characters": np.full(n, np.log(V)),
          "unigram (how common it is)":  -np.log(unigram[val[1:]]),
          "bigram (given the last one)": -np.log(bigram[val[:-1], val[1:]])}
```

```text
   model                          loss (nats)   perplexity   bits per character   bits for the held-out text
   no model: 8 bits a character                                           8.000                        2,016
   uniform over the characters          3.219        25.00                4.644                        1,170
   unigram (how common it is)           2.681        14.60                3.868                          975
   bigram (given the last one)          1.890         6.62                2.726                          687
   the bigram model's own average entropy on that text: 2.733 bits (its loss was 2.726); on the text it was built from: loss 2.527
   a loss of 2.3 nats: perplexity 10.0, 3.32 bits per token
```

The loss column is the cross-entropy in nats, the number a training loop prints. The other columns are the same quantity in other clothes.

*   **Perplexity** is `exp(loss)`. It converts the average surprise back into a count: the model is as unsure as if it were choosing among that many equally likely options. A loss of 2.3 nats is a perplexity of about 10. The uniform model has a perplexity of exactly 25, the number of distinct characters, which is why an untrained model's loss should be close to `log(vocabulary size)`.
*   **Bits per character** is the loss divided by `log(2)`. It is the compression rate.
*   **Total bits** is the sum of the surprises: the size of the held-out text if it were compressed with this model. Stored plainly, the text takes 2,016 bits. Knowing only that there are 25 distinct characters brings it to 1,170. Knowing how common each is: 975. Knowing which character came before: 687, about a third of the original.

Every improvement in prediction is an improvement in compression, bit for bit. Shannon ran this experiment with people in 1951, asking them to guess the next letter of English text, and estimated that English carries roughly one bit per character once long context is used. Our bigram model, at 2.7 bits, sees one character back. Much of the history of language modelling can be read as closing that gap.

The fifth line holds two checks worth making on any model. Its loss on the text it was built from (2.527) is lower than on held-out text (2.726), as always; only the held-out number says how well it predicts. And the model's own average entropy, how unsure it *says* it is, is 2.733 bits, almost equal to its actual loss. A model whose stated uncertainty matches its real surprise is well calibrated. A model whose entropy is far below its loss is overconfident.

One caution about the compression reading: the receiver needs the same model to decode, and we have not counted the cost of sending it. For our count tables that is small. For a large neural network it is enormous.

## Temperature and entropy

Lesson 41 divided the logits by a temperature `T` before the softmax. Entropy says exactly what that does. Here is the bigram model's distribution for the character after "e":

```text
   T =   0.1: entropy 0.000 bits   most likely character ' ' with probability 1.000
   T =   0.5: entropy 1.072 bits   most likely character ' ' with probability 0.832
   T =   1.0: entropy 2.835 bits   most likely character ' ' with probability 0.443
   T =   2.0: entropy 3.929 bits   most likely character ' ' with probability 0.198
   T =   5.0: entropy 4.506 bits   most likely character ' ' with probability 0.087
   T = 100.0: entropy 4.644 bits   most likely character ' ' with probability 0.042
   the ceiling is log2(25) = 4.644 bits: every character equally likely
```

Temperature is an entropy dial. At `T = 1` you sample from what the model learned. Lowering `T` drains entropy until, near zero, the choice is certain and sampling becomes greedy. Raising it adds entropy until the distribution is uniform and the model's knowledge is gone. The ranking of the options never changes; only how unequal they are.

A related trick works on the training side. **Label smoothing** replaces the one-hot target with a slightly softened one (for example 0.9 on the correct class and the remaining 0.1 shared evenly among all classes), so that the cross-entropy no longer rewards the model for pushing its confidence towards certainty.

## Common mistakes, and how to know it is working

*   **Mixing units.** A loss of 2.0 nats and an entropy of 2.0 bits are different amounts. Before comparing two numbers, find out which logarithm produced each.
*   **Comparing across tokenisers.** Loss per token depends on what a token is. A model with long tokens has a higher loss per token and may still be the better predictor. Convert to bits per character (bits per token divided by the average number of characters per token) or compare only models that share a tokeniser, on the same held-out text.
*   **Swapping the arguments.** `H(p, q)` and `KL(p || q)` are not symmetric. Library functions differ in which argument is the truth, and in whether they expect probabilities, log-probabilities or logits. Test yours on a case you can do by hand, such as the table above.
*   **Taking the log of zero.** In entropy, an outcome with probability 0 contributes nothing. In cross-entropy, a model probability of 0 for something that happens is infinite. Compute log-probabilities directly from logits instead of taking the log of a softmax.

You know things are right when the numbers obey the laws: cross-entropy at or above entropy, KL never negative and zero only for identical distributions, an untrained model's loss near `log(vocabulary size)`, and held-out loss above training loss.

What cross-entropy does not tell you: whether the text a model produces is true, useful or safe. It measures how well the model predicts held-out text and nothing more. A model with a lower loss is usually a stronger base, but judging an assistant takes the task-level evaluations of Lesson 44. Likewise, low entropy in a model's output means it is sure of its wording, which is not the same as being right.

At scale the quantities are the same and the sizes are not. A large model predicts tokens from a vocabulary of tens of thousands or more, so its loss starts at around 10 to 12 nats and training is the long work of bringing that down on held-out text. Published experiments have paired language models with arithmetic coding and compressed text better than standard general-purpose compressors, at a very much greater cost in computation, which makes the equivalence of this lesson literal.

## Where this leads

Our explorer now has the four tools under the whole subject: matrices to hold and transform numbers, gradients to improve them, probability to say what is being estimated, and information theory to say what the loss means. So far every one of them has been written by hand in numpy. Building a large model that way is not practical. Lesson 55, "PyTorch in earnest: tensors, modules and the training loop", takes up the framework that does this work at scale, and with this stage behind us nothing inside it needs to be taken on trust.

---

*"The lamp is cheapest in the hands of whoever best guesses the next message; to predict well and to say much with little are the same craft."*

**End of Lesson 54**

---
