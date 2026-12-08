
# Lesson 81: Structured output: grammars, schemas and constrained decoding

## The quartermaster's form

At base camp the quartermaster does not accept notes on scraps of paper. Every report goes on a printed form with boxes: camp number here, weather there, one of three words allowed. Our explorer grumbles, and then watches the quartermaster total forty reports in a minute, because every one can be read the same way.

Programs are stricter than quartermasters. A program that receives a model's output has to parse it, and one stray word breaks the parse. This lesson is about making a model's output fit a form. It covers the weak ways and their failure rates, then **constrained decoding**, which makes the output valid by construction, and then, at some length, what that guarantee does not cover.

The worked example is one expedition log entry, written as a small record:

`{"camp":12,"weather":"snow"}`

The keys are fixed and come in this order. The camp number is from 1 to 99 with no leading zero. The weather is one of `"clear"`, `"snow"` or `"storm"`. The example file is `constrained_decoding_json.py`.

## Why a program needs a form

Lesson 45 showed where this matters most. When a model calls a tool, it writes the tool's name and arguments as **JSON**, a text format of keys and values, and the application parses that text and runs the tool. The arguments must match a **schema**: a description of which fields exist and what type each one has. The same need appears whenever software, not a person, reads the answer: extracting fields from a document, filling a database row, choosing one label from a fixed list.

Lesson 45 also gave the warning that drives this lesson: the model's request "is generated text and can be wrong in every way text can be wrong". There are two different ways for it to be wrong. It can be **malformed**: a missing comma, a chatty sentence before the record, a value outside the allowed list. Or it can be well-formed and false. Keep the two apart; this lesson's technique fixes only the first.

## The weak ways: ask nicely, validate and retry

The first approach is to ask: describe the format in the prompt and show an example. With a capable model this works most of the time. "Most" is the problem. A system that makes a million calls a day and fails on one in a thousand has a thousand failures a day.

Our toy model is much worse than a real one, which makes the failures easy to see. It is a trigram table (lesson 79 used the same kind) counted from 600 log entries written by sloppy people. Some start with a friendly "Sure:", some forget the comma, half of the storm reports end with an exclamation mark, and 30% record the weather as "windy", which the form does not allow. Sampled freely, the model reproduces all of these habits:

```text
1. Free sampling from the model: the first six outputs
   {"camp":8,"weather":"snow"}        valid
   {"camp":4,"weather":"snow"}        valid
   {"camp":9"weather":"snow"}         INVALID at: after digit
   Sure:{"camp":29,"weather":"clear"} INVALID at: start
   {"camp":25,"weather":"storm"}      valid
   {"camp":5,"weather":"clear"}       valid
   valid: 1028 of 2000 (51.4%). Where the invalid ones went wrong:
      start         217
      after digit    62
      comma          86
      key 2          10
      value         455
      end           128
```

The second approach accepts that failures happen: **validate** each output against the schema, and if it fails, generate again.

```text
2. Validate and retry (from the measured validity rate)
   tries allowed   still invalid after all tries   average tokens generated
               1                         48.6%                       11.1
               2                         23.6%                       16.5
               3                         11.5%                       19.1
               5                          2.7%                       21.0
```

Retrying drives the failure rate down and the cost up, and it never reaches zero. The table also flatters retrying, because it assumes each try is independent. In a real system an input that confuses the model once tends to confuse it again. Validation is still essential, as later sections show. Retrying alone is a patch.

## A state machine: what may come next

The alternative is not to let an invalid token be chosen in the first place. That needs a way to answer, at every step, one question: given what has been written so far, which tokens may legally come next?

For our record the answer comes from a **state machine**: a list of states ("where we are in the record"), and for each state the tokens allowed there and the state each one leads to.

```python
MACHINE = {                       # state -> {token that is legal here: state it leads to}
    "start":        {"{": "key 1"},
    "key 1":        {'"camp"': "colon 1"},
    "colon 1":      {":": "first digit"},
    "first digit":  {d: "after digit" for d in DIGITS[1:]},                       # no leading zero
    "after digit":  {**{d: "comma" for d in DIGITS}, ",": "key 2"},               # 2nd digit or comma
    "comma":        {",": "key 2"},
    "key 2":        {'"weather"': "colon 2"},
    "colon 2":      {":": "value"},
    "value":        {w: "close" for w in ('"clear"', '"snow"', '"storm"')},       # the enum
    "close":        {"}": "end"},
    "end":          {"<end>": "done"},
}
```

Read it as the form's rules. At the start only `{` is allowed. The first digit cannot be zero. After one digit there may be a second digit or a comma; after two digits, only a comma. The value must be one of three words. A field restricted to a fixed list like this is called an **enum**. After the closing brace the only legal token is the end-of-text token, so nothing can be added.

The same machine is the validator used above: feed a finished output through it, and the output is valid if every token was legal and the machine ended in "done". A set of rules of this kind, saying which strings are well-formed, is called a **grammar**.

## Constrained decoding: mask, then sample

Now put the machine inside the generation loop. At each step, ask the model for its logits as usual. Set the logit of every illegal token to minus infinity. Then sample exactly as before.

```python
        logits = np.where(LEGAL[state], logits, -np.inf)      # the whole technique is this line
        token = draw(softmax(logits), rng)                    # then sample as usual
        tokens.append(token)
        state = MACHINE[state][VOCAB[token]]
```

A logit of minus infinity becomes a probability of exactly zero after the softmax, and the softmax spreads the remaining probability over the legal tokens in the proportions the model gave them. `LEGAL[state]` is a list of true and false values, one per vocabulary token. Temperature, top-k and top-p from lesson 41 still apply, to what is left. The model itself is untouched: no retraining, no change to its weights.

```text
3. Constrained decoding: valid 2000 of 2000 (100.0%), 10.7 tokens each, no retries
   {"camp":3,"weather":"clear"}
   {"camp":26,"weather":"clear"}
   {"camp":16,"weather":"clear"}
```

Every output is valid, and not by luck: an invalid one cannot be produced, because every step chose among legal tokens only. That is what "valid by construction" means.

## Reading the mask

The mask removes probability, and how much it removes is worth measuring. It shows where the model and the grammar disagree.

```text
   Probability the model gave to tokens the mask removed, by state:
   state          legal tokens   average removed   largest removed
   start                     1             11.2%             11.2%
   key 1                     1              0.1%              0.1%
   colon 1                   1              0.1%              0.1%
   first digit               9              0.0%              0.0%
   after digit              11              3.2%             14.5%
   comma                     1              8.1%             95.8%
   key 2                     1              0.8%              1.0%
   colon 2                   1              0.1%              0.1%
   value                     3             29.2%             29.2%
   close                     1              0.3%              0.5%
   end                       1             11.9%             55.5%
```

In most states the mask removes almost nothing: the model already wanted the legal token, and the constraint only trims the tail. Three states are different. At the start, 11% of the model's probability was on the chatty opening. At the value, 29% was on "windy". At the end, the model sometimes put more than half its probability on an exclamation mark. And in the "comma" state one step lost 95.8%: the model had been steered into a two-digit number it had never seen, had no idea what came next, and the grammar chose for it.

This column is a useful monitor in a real system. A mask that regularly removes most of the probability means the model is being forced to write something it would not have written. Each of the three costs below starts there.

## Cost one: the mask changes what comes out

Throwing away invalid outputs and masking invalid tokens both give 100% valid records. They do not give the same records:

```text
4. Weather value in valid records:           clear    snow   storm
   free sampling, invalid ones thrown away    51.7%   37.2%   11.2%
   constrained decoding                       45.1%   33.8%   21.1%
```

Among the model's own valid outputs, storms are 11%. Under the mask they are 21%. The reason is that the mask works one step at a time and cannot see ahead. When the model writes "storm", half the time it means to follow with "!", which is invalid. Free sampling loses those attempts. The mask lets "storm" through at the model's full rate and then, at the last step, forbids the "!" and forces the record to end. So the mask does not produce "the model's distribution, restricted to valid outputs". It produces something else, tilted towards beginnings that the model would often have finished badly. Published work has pointed out this distortion and proposed corrections. For most uses it is tolerable, but it means a constrained model is not simply the old model with the errors removed.

## Cost two: valid is not true

The grammar checks form. It knows nothing about the world.

```text
5. Valid is not true: 7 of 2000 constrained records name a camp above 30,
   although no entry the model learned from has a camp number above 30.
```

Those seven records pass every check. The larger case is quieter. At the value step, 29% of the model's probability was on "windy". The mask made it write "clear", "snow" or "storm" instead, in the proportions it happened to give them. The record is valid, and it reports weather the model did not believe in. Without the constraint, that entry would have failed validation and somebody would have noticed. With it, the failure is silent.

Two defences. Design the schema so the model has an honest way out: add `"other"` to the enum, or allow a null value, so that being unsure does not require inventing something. And keep validating what a grammar cannot express: does this camp exist, is this date in the future, does the total equal the sum of the parts.

## Cost three: forced too early

Generation runs left to right, and a model works things out by writing them down: each token it produces becomes context for the next. A schema that demands the answer as the first field leaves no room for that. Published studies have reported lower accuracy on reasoning tasks when a strict format is imposed on the whole response, more so the stricter the format; the size of the effect varies with the model and the setup.

The mechanism suggests the cure. Let the model think first, then constrain: either two steps (a free-text answer, then a second, constrained call that only extracts the fields from it), or a schema whose first field is free text for the reasoning and whose later fields hold the answer. Field order matters, because each field is written with only the earlier ones in view.

## Tokens are not characters, and real grammars

Our toy made one thing far too easy: each token was exactly one piece of the grammar. Real tokens are fragments of text from a vocabulary of many thousands (lesson 59), and their boundaries ignore the grammar. One token may be `",` and cross from a value into the gap between fields; a word in an enum may be split across three tokens.

So a real implementation defines the grammar over characters and asks, for each vocabulary token, whether feeding its characters through the machine one at a time stays legal. Doing that for every token at every step would be slow, so published methods work out in advance, for each state, which tokens are allowed. Exercise 4 builds the character-level check.

Real formats also nest: an object inside a list inside an object. A plain state machine cannot count how many brackets are open, so the machine is given a stack to remember them. A schema is translated into such a grammar automatically. Many model services and libraries offer this as a feature: you supply a schema and the output is constrained to match. They differ in which schema features they support, so check before relying on one.

## Common mistakes, and how to know it works

*   **Treating valid as correct.** Constrained decoding removes parse errors. It does not remove wrong answers, and it hides some.
*   **Cutting the output off.** If generation stops at a length limit, the record is incomplete and invalid whatever the grammar guaranteed. Allow enough tokens, and still parse defensively.
*   **A grammar with a loop the model likes.** If the grammar allows unlimited whitespace or an unbounded list, a model can stay in that loop until the length limit.
*   **No way to decline.** An enum without "other" forces a guess.
*   **Dropping validation.** The grammar and the code that reads the output can disagree, and business rules live outside the grammar.

You know it is working when the parse failure rate is zero, when the probability removed by the mask is small at most steps, and when accuracy on a labelled set, measured with and without the constraint (lesson 44), has not fallen.

When not to use it: when a person will read the answer; when the task needs open reasoning and the format can be applied afterwards; and when the model already complies and a rare retry is cheaper than the engineering.

Our toy differs from production in scale and generality: thousands of tokens instead of 24, grammars compiled from schemas, and a model whose free output is already nearly always valid, so that the mask removes little. The single line that masks the logits is the same.

## Where this leads

Our explorer now hands in reports the quartermaster can read every time, and knows that a tidy form can still carry a wrong entry. With fast generation, a lighter model and dependable output, one question about deployment is left: what happens when thousands of people ask at once. Lesson 82 is about serving a model: latency, throughput, cost and reliability.

---

*"A form guarantees that every box is filled, and promises nothing about what was written in it."*

**End of Lesson 81**

---
